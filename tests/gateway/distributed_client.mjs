import assert from "node:assert/strict";
import {createRequire} from "node:module";
import {pathToFileURL} from "node:url";

const [entry, kind, originA, originB, threadId] = process.argv.slice(2);
const {GatewayClient} = await import(pathToFileURL(entry));
let dispatcher;
if (kind === "sse") {
  const {Agent} = createRequire(entry)("undici");
  dispatcher = new Agent();
}
const headers = {authorization: "Bearer member"};
const origins = [originA, originB];
const sseRequestSignals = new Map();
const send = (step, payload) => console.log(JSON.stringify({step, payload}));
const deadline = setTimeout(() => {
  console.error("Timed out waiting for distributed gateway completion");
  process.exit(1);
}, 85000);

function isCutPoint(frame) {
  return frame.kind === "event" && frame.event.type === "diagnostic" && frame.event.code === "cycle_llm_response";
}

function sseFault() {
  return {
    kind,
    headers: () => ({...headers, connection: "close"}),
    async fetch(url, init) {
      if (init.method !== "GET") return fetch(url, {...init, dispatcher});
      const abort = new AbortController();
      const signal = AbortSignal.any([init.signal, abort.signal]);
      sseRequestSignals.set(url.origin, signal);
      const response = await fetch(url, {...init, signal, dispatcher});
      if (url.origin !== originA || !response.ok) return response;
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      const encoder = new TextEncoder();
      let pending = "";
      let released = false;
      const releaseReader = () => {
        if (released) return;
        released = true;
        reader.releaseLock();
      };
      const body = new ReadableStream({
        async pull(controller) {
          if (released) {
            controller.close();
            return;
          }
          while (!pending.includes("\n\n")) {
            let chunk;
            try {
              chunk = await reader.read();
            } catch (error) {
              releaseReader();
              throw error;
            }
            if (chunk.done) {
              releaseReader();
              controller.close();
              return;
            }
            pending += decoder.decode(chunk.value, {stream: true});
          }
          const end = pending.indexOf("\n\n") + 2;
          const packet = pending.slice(0, end);
          pending = pending.slice(end);
          controller.enqueue(encoder.encode(packet));
          if (packet.startsWith("data: ") && isCutPoint(JSON.parse(packet.slice(6)))) {
            abort.abort();
            releaseReader();
          }
        },
        async cancel() {
          if (released) return;
          try {
            await reader.cancel();
          } finally {
            releaseReader();
          }
        },
      }, {highWaterMark: 0});
      return new Response(body, {status: response.status, headers: response.headers});
    },
  };
}

function websocketFault() {
  return {
    kind,
    open(url) {
      const socket = new WebSocket(url, {headers});
      if (url.host !== new URL(originA).host) return socket;
      const receiver = new EventTarget();
      for (const type of ["error", "close"]) {
        socket.addEventListener(type, () => receiver.dispatchEvent(new Event(type)));
      }
      let cut = false;
      socket.addEventListener("message", (event) => {
        if (cut) return;
        cut = isCutPoint(JSON.parse(event.data));
        receiver.dispatchEvent(new MessageEvent("message", {data: event.data}));
      });
      disconnect = () => {
        receiver.dispatchEvent(new Event("error"));
        socket.close();
      };
      return {
        get readyState() { return socket.readyState; },
        get bufferedAmount() { return socket.bufferedAmount; },
        send: socket.send.bind(socket),
        close: socket.close.bind(socket),
        addEventListener: receiver.addEventListener.bind(receiver),
        removeEventListener: receiver.removeEventListener.bind(receiver),
      };
    },
  };
}

let disconnect;
let origin;
let started = false;
let cut;
let resumed = false;
const applied = [];
const previews = new Map();
let repairedPreview;
let complete;
const finished = new Promise((resolve, reject) => { complete = {resolve, reject}; });

const client = new GatewayClient({
  origins,
  transport: kind === "sse" ? sseFault() : websocketFault(),
  initialize: {clientInfo: {name: "distributed-w5"}},
  retry: {initialDelayMs: 20},
  onConnected(next) {
    origin = next;
    send("connected", next);
    if (next !== originA) return;
    void (async () => {
      const result = await client.request({method: "thread/start", params: {inputId: threadId}});
      assert.equal(result.accepted, true);
      client.subscribe(threadId, {
        onCaughtUp() {
          if (started) return;
          started = true;
          void client.request({
            method: "turn/start",
            params: {threadId, inputId: "prompt", expectedTurnId: null, input: [{type: "text", text: "hello"}]},
          }).then((reply) => {
            assert.equal(reply.accepted, true);
            send("accepted", reply.turnId);
          }).catch(complete.reject);
        },
        apply({cursor, event}) {
          if (!event) return;
          applied.push({cursor, event});
          if (!cut && event.type === "diagnostic" && event.code === "cycle_llm_response") {
            assert.equal(origin, originA);
            cut = cursor;
            send("cut", cut);
            // Let the client retain the applied cursor before tearing down its socket.
            if (disconnect) queueMicrotask(disconnect);
          } else if (cut && !resumed) {
            assert.equal(origin, originB);
            assert.equal(event.type, "model_call_completed");
            assert.equal(cursor.seq, cut.seq);
            assert.equal(cursor.recordDigest, cut.recordDigest);
            assert.equal(cursor.offset, cut.offset + 1);
            resumed = true;
            send("resumed", cursor);
          }
          if (event.type === "run_completed") complete.resolve();
        },
        onLive(update) {
          const target = origin === originA ? "初" : "🌊";
          if (update.status === "final" && origin === originB && update.text === "接手🌊完成") {
            repairedPreview = update;
          }
          if (update.status !== "preview" || update.text !== target || previews.has(origin)) return;
          assert.equal(update.incomplete, origin === originB);
          previews.set(origin, update);
          send(origin === originA ? "preview-a" : "preview-b", update);
        },
      });
    })().catch(complete.reject);
  },
  onError(error, subscription) {
    if (subscription || !cut || origin === originB) complete.reject(error);
  },
});

try {
  client.start();
  await finished;
  assert.equal(resumed, true);
  assert.deepEqual([...previews.keys()], origins);
  assert.equal(repairedPreview?.callId, previews.get(originB).callId);
  assert.equal(repairedPreview.incomplete, false);
  client.close();
  if (kind === "sse") {
    assert.deepEqual([...sseRequestSignals.keys()], origins);
    assert.ok([...sseRequestSignals.values()].every((signal) => signal.aborted));
    setTimeout(() => {
      console.error("SSE resources still active after close:", process.getActiveResourcesInfo().sort());
    }, 3000).unref();
  }
  send("finished", applied);
} finally {
  client.close();
  clearTimeout(deadline);
  // Wait for cancellation of live requests and close the fixture's idle sockets before natural exit.
  await dispatcher?.close();
}
