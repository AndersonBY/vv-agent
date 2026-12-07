import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import test from "node:test";
import {GatewayClient, GatewayDisconnectedError, GatewayProtocolError, gatewayVersion} from "../dist/index.js";
import {decodeFrame} from "../dist/protocol.js";

const frame = (kind, fields) => ({schemaVersion: gatewayVersion, kind, ...fields});
const rpc = (message) => frame("rpc", {message: {jsonrpc: "2.0", ...message}});
const cursor = (seq, offset) => ({threadId: "thread", seq, offset, recordDigest: String(seq).repeat(64)});
const event = (seq, offset, type, fields = {}) => frame("event", {
  cursor: cursor(seq, offset),
  event: {
    version: "v6", event_id: `event-${seq}-${offset}`, type, run_id: "turn", trace_id: "turn",
    session_id: "thread", created_at: 1, ...fields,
  },
});
const encoder = new TextEncoder();
const deferred = () => Promise.withResolvers();
const origins = ["https://gateway-a.invalid", "https://gateway-b.invalid"];

function fakeGateways(kind, receive) {
  const connections = [];
  const credentials = [];
  function connect(origin) {
    const index = connections.length;
    const connection = {id: `connection-${index}`, origin};
    connections.push(connection);
    return connection;
  }
  function incoming(connection, text) {
    const value = JSON.parse(text);
    if (value.kind === "rpc" && value.message.method === "initialize") {
      connection.emit(rpc({id: value.message.id, result: {protocolVersion: "v5"}}));
    } else if (value.kind !== "rpc" || value.message.method !== "initialized") {
      receive(connection, value);
    }
  }
  if (kind === "websocket") {
    return {
      connections, credentials,
      transport: {kind, open(url, signal) {
        credentials.push(url.host);
        const connection = connect(url.host);
        const socket = Object.assign(new EventTarget(), {
          readyState: 1, bufferedAmount: 0,
          send: (text) => incoming(connection, text),
          close: () => connection.disconnect(),
        });
        connection.emit = (value) => socket.dispatchEvent(new MessageEvent("message", {data: JSON.stringify(value)}));
        connection.disconnect = () => {
          if (socket.readyState === 3) return;
          socket.readyState = 3;
          socket.dispatchEvent(new Event("close"));
        };
        assert.equal(url.protocol, "wss:");
        assert.equal(url.pathname, "/gateway/v1/ws");
        assert.equal(url.search, "");
        assert.equal(signal.aborted, false);
        setImmediate(() => connection.emit(frame("ready", {connectionId: connection.id})));
        return socket;
      }},
    };
  }
  return {
    connections, credentials,
    transport: {kind, headers(url) {
      credentials.push(url.host);
      return {authorization: `Fixture ${url.host}`};
    }, async fetch(url, init) {
      assert.equal(init.redirect, "error");
      assert.equal(init.headers.get("authorization"), `Fixture ${url.host}`);
      if (init.method === "POST") {
        const match = /^\/gateway\/v1\/connections\/([^/]+)\/messages$/.exec(url.pathname);
        assert.ok(match);
        const connection = connections.find(({id}) => id === match[1]);
        assert.equal(connection.origin, url.host);
        incoming(connection, init.body);
        return new Response(null, {status: 202});
      }
      assert.equal(url.pathname, "/gateway/v1/events");
      const connection = connect(url.host);
      const body = new ReadableStream({start(controller) {
        connection.emit = (value) => {
          const bytes = encoder.encode(`id: not-a-cursor\r\ndata: ${JSON.stringify(value)}\r\n\r\n`);
          controller.enqueue(bytes.slice(0, bytes.length - 3));
          controller.enqueue(bytes.slice(bytes.length - 3));
        };
        let ended = false;
        connection.disconnect = () => {
          if (ended) return;
          ended = true;
          controller.close();
        };
        init.signal.addEventListener("abort", connection.disconnect, {once: true});
        connection.emit(frame("ready", {connectionId: connection.id}));
      }});
      return new Response(body, {headers: {"content-type": "text/event-stream; charset=utf-8"}});
    }},
  };
}

const version = {clientInfo: {name: "gateway test"}};
const retry = {attempts: 4, initialDelayMs: 1, maxDelayMs: 8};
const sendSubscribed = (connection, request, throughCursor) => connection.emit(frame("subscribed", {
  requestId: request.requestId, threadId: request.threadId, throughCursor,
}));
const sendDelta = (connection, writerEpoch, startOffset, nextOffset, delta) => connection.emit(frame("delta", {
  threadId: "thread", turnId: "turn", callId: "call/1", writerEpoch, lane: "assistant", startOffset, nextOffset, delta,
}));

test("generated validators consume the canonical gateway fixtures", async () => {
  const vectors = JSON.parse(await readFile(new URL("../src/generated/vectors.json", import.meta.url)));
  for (const valid of vectors.valid_frames) assert.deepEqual(decodeFrame(JSON.stringify(valid)), valid);
  for (const {reason, frame: invalid} of vectors.invalid_frames) {
    assert.throws(() => decodeFrame(JSON.stringify(invalid)), GatewayProtocolError, reason);
  }
});

for (const kind of ["websocket", "sse"]) {
  test(`${kind} reconnects across nodes with applied cursor and never resends the RPC`, {timeout: 5000}, async (t) => {
    const firstCaughtUp = deferred();
    const firstPreviewGap = deferred();
    const allApplied = deferred();
    const terminal = event(3, 3, "run_completed", {status: "completed", final_output: "durable 🍊"});
    const one = event(1, 1, "run_started");
    const two = event(3, 2, "model_call_completed", {call_id: "call/1"});
    const live = [];
    const applied = [];
    const seen = [];
    let writes = 0;
    const gateway = fakeGateways(kind, (connection, value) => {
      if (value.kind === "rpc") {
        assert.equal(value.message.method, "turn/start");
        writes += 1;
        connection.disconnect();
        return;
      }
      seen.push(value);
      if (connection.id === "connection-0") {
        sendSubscribed(connection, value, cursor(2, 0));
        connection.emit(one);
        connection.emit(one);
        connection.emit(frame("checkpoint", {cursor: cursor(2, 0)}));
        sendDelta(connection, 1, 0, 4, "🍊");
        sendDelta(connection, 1, 0, 4, "🍊");
        sendDelta(connection, 1, 5, 6, "a");
      } else {
        sendSubscribed(connection, value, cursor(2, 0));
        sendDelta(connection, 2, 0, 3, "新");
        sendDelta(connection, 1, 6, 7, "z");
        connection.emit(frame("checkpoint", {cursor: cursor(3, 1)}));
        connection.emit(two);
        sendDelta(connection, 2, 3, 4, "x");
        connection.emit(terminal);
        sendDelta(connection, 3, 0, 1, "y");
        connection.emit(frame("checkpoint", {cursor: cursor(4, 0)}));
      }
    });
    const client = new GatewayClient({origins, transport: gateway.transport, initialize: version, retry});
    t.after(() => client.close());
    client.subscribe("thread", {
      apply(progress) {
        applied.push(progress);
        if (progress.cursor.seq === 4) allApplied.resolve();
      },
      onCaughtUp: (value) => firstCaughtUp.resolve(value),
      onLive(value) {
        live.push(value);
        if (value.status === "preview" && value.incomplete) firstPreviewGap.resolve();
      },
    });
    client.start();
    assert.deepEqual(await firstCaughtUp.promise, cursor(2, 0));
    await firstPreviewGap.promise;
    await assert.rejects(client.request({
      method: "turn/start", params: {threadId: "thread", expectedTurnId: null, inputId: "write", input: []},
    }), GatewayDisconnectedError);
    await allApplied.promise;
    assert.deepEqual(gateway.connections.map(({origin}) => origin), ["gateway-a.invalid", "gateway-b.invalid"]);
    assert.ok(gateway.credentials.includes("gateway-a.invalid") && gateway.credentials.includes("gateway-b.invalid"));
    assert.equal(writes, 1);
    assert.equal("afterCursor" in seen[0], false);
    assert.deepEqual(seen[1].afterCursor, cursor(2, 0));
    assert.deepEqual(applied.map(({cursor, event}) => [cursor.seq, cursor.offset, event?.event_id]), [
      [1, 1, "event-1-1"], [2, 0, undefined], [3, 1, undefined], [3, 2, "event-3-2"], [3, 3, "event-3-3"], [4, 0, undefined],
    ]);
    assert.equal(applied[4].event.final_output, "durable 🍊");
    assert.deepEqual(live.filter(({status}) => status === "preview").map(({writerEpoch, text, incomplete}) => [
      writerEpoch, text, incomplete,
    ]), [[1, "🍊", false], [1, "🍊a", true], [2, "新", false]]);
    assert.equal(live.at(-1).status, "cleared");
  });
}

test("an unaccounted durable offset stops before apply", {timeout: 5000}, async (t) => {
  const failed = deferred();
  const applied = [];
  const gateway = fakeGateways("sse", (connection, value) => {
    sendSubscribed(connection, value, cursor(1, 2));
    connection.emit(event(1, 2, "run_started"));
  });
  const client = new GatewayClient({
    origins, transport: gateway.transport, initialize: version, retry, onError: (error) => failed.resolve(error),
  });
  t.after(() => client.close());
  client.subscribe("thread", {apply: (progress) => applied.push(progress)});
  client.start();
  assert.ok(await failed.promise instanceof GatewayProtocolError);
  assert.deepEqual(applied, []);
  assert.equal(gateway.connections.length, 1);
});

test("closing an SSE client cancels an idle response even when fetch does not forward abort", {timeout: 5000}, async (t) => {
  const connected = deferred();
  const cancelled = deferred();
  let stream;
  const emit = (value) => stream.enqueue(encoder.encode(`data: ${JSON.stringify(value)}\n\n`));
  const body = new ReadableStream({
    start(controller) {
      stream = controller;
      emit(frame("ready", {connectionId: "fixed"}));
    },
    cancel(reason) {
      cancelled.resolve(reason);
    },
  });
  const client = new GatewayClient({
    origins,
    transport: {kind: "sse", async fetch(_url, init) {
      if (init.method === "GET") return new Response(body, {headers: {"content-type": "text/event-stream"}});
      const {message} = JSON.parse(init.body);
      if (message.method === "initialize") emit(rpc({id: message.id, result: {protocolVersion: "v5"}}));
      return new Response(null, {status: 202});
    }},
    initialize: version,
    onConnected: () => connected.resolve(),
  });
  t.after(() => client.close());
  client.start();
  await connected.promise;
  client.close();
  assert.ok(await cancelled.promise instanceof GatewayDisconnectedError);
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(body.locked, false);
});
