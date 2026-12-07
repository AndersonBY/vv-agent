import assert from "node:assert/strict";
import test from "node:test";
import {openTransport} from "../dist/transport.js";

const limit = 4 * 1024 * 1024;
const encoder = new TextEncoder();
const base = new URL("https://gateway.invalid");

function frameWithBytes(size) {
  const empty = JSON.stringify({
    schemaVersion: "vv-agent.gateway.v1",
    kind: "rpc",
    message: {jsonrpc: "2.0", id: "test", result: ""},
  });
  const available = size - empty.length;
  const text = empty.replace('""', `"${"🌊".repeat(Math.floor(available / 4))}${"x".repeat(available % 4)}"`);
  assert.equal(encoder.encode(text).byteLength, size);
  return text;
}

async function sseTransport(chunks, onCancel) {
  const body = new ReadableStream({
    pull(controller) {
      const chunk = chunks.shift();
      if (chunk) controller.enqueue(chunk);
      else if (!onCancel) controller.close();
    },
    cancel: onCancel,
  });
  return openTransport({
    kind: "sse",
    fetch: async () => new Response(body, {headers: {"content-type": "text/event-stream"}}),
  }, base, new AbortController().signal);
}

test("WebSocket accepts a 4 MiB UTF-8 frame and rejects one extra byte", {timeout: 5000}, async () => {
  const abort = new AbortController();
  const socket = Object.assign(new EventTarget(), {closed: false, close() { this.closed = true; }});
  const transport = await openTransport({kind: "websocket", open: () => socket}, base, abort.signal);
  const frames = transport.frames[Symbol.asyncIterator]();
  const message = (data) => socket.dispatchEvent(new MessageEvent("message", {data}));
  const atLimit = frameWithBytes(limit);
  message(atLimit);
  assert.equal((await frames.next()).value, atLimit);
  message(frameWithBytes(limit + 1));
  await assert.rejects(frames.next(), /WebSocket frame exceeds the byte limit/);
  assert.equal(socket.closed, true);
});

test("SSE accepts a 4 MiB UTF-8 frame split inside Unicode and CRLF", {timeout: 5000}, async () => {
  const atLimit = frameWithBytes(limit);
  const packet = encoder.encode(`data: ${atLimit}\r\n\r\ndata: {}\n\n`);
  const insideUnicode = packet.indexOf(240) + 1;
  const beforeLf = packet.indexOf(13) + 1;
  const transport = await sseTransport([
    packet.subarray(0, 4),
    packet.subarray(4, insideUnicode),
    packet.subarray(insideUnicode, beforeLf),
    packet.subarray(beforeLf, beforeLf + 1),
    packet.subarray(beforeLf + 1),
  ]);
  const frames = transport.frames[Symbol.asyncIterator]();
  assert.equal((await frames.next()).value, atLimit);
  assert.equal((await frames.next()).value, "{}");
  assert.equal((await frames.next()).done, true);
});

test("SSE rejects excess bytes before a line ends and bounds multiline frames", {timeout: 5000}, async () => {
  const data = encoder.encode(`data: ${frameWithBytes(limit + 1)}`);
  let cancelled = false;
  const oversized = await sseTransport([data.subarray(0, 431), data.subarray(431)], () => { cancelled = true; });
  await assert.rejects(oversized.frames[Symbol.asyncIterator]().next(), /SSE line exceeds the byte limit/);
  assert.equal(cancelled, true);

  const atLimit = frameWithBytes(limit);
  const multiline = await sseTransport([
    encoder.encode(`data: ${atLimit.slice(0, 1)}\ndata: ${atLimit.slice(1)}\n\n`),
  ]);
  await assert.rejects(multiline.frames[Symbol.asyncIterator]().next(), /SSE frame exceeds the byte limit/);
});
