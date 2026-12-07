export type TransportOptions =
  | {
    kind: "websocket";
    open?: (url: URL, signal: AbortSignal) => WebSocket | Promise<WebSocket>;
  }
  | {
    kind: "sse";
    fetch?: typeof fetch;
    headers?: (url: URL, signal: AbortSignal) => HeadersInit | Promise<HeadersInit>;
    credentials?: RequestCredentials;
  };

export interface Transport {
  frames: AsyncIterable<string>;
  send(frame: string, connectionId: string): Promise<void>;
}

export class GatewayAuthenticationError extends Error {}

// The gateway's default tenant output budget includes the encoded JSON frame.
const maxReceivedFrameBytes = 4 * 1024 * 1024;
const maxQueuedBytes = 2 * maxReceivedFrameBytes;
const maxQueuedFrames = 32;
const maxPendingSendBytes = 1024 * 1024;
const sseDataPrefixBytes = 6;
const utf8BomBytes = 3;
const encoder = new TextEncoder();

function websocketFrames(socket: WebSocket, signal: AbortSignal): ReadableStream<{text: string; charge: number}> {
  return new ReadableStream({
    start(controller) {
      let done = false;
      const cleanup = () => {
        signal.removeEventListener("abort", abort);
        socket.removeEventListener("message", message);
        socket.removeEventListener("close", close);
        socket.removeEventListener("error", error);
      };
      const fail = (reason: unknown) => {
        if (done) return;
        done = true;
        cleanup();
        controller.error(reason);
        socket.close();
      };
      const abort = () => fail(signal.reason);
      const message = (event: MessageEvent) => {
        if (typeof event.data !== "string" || event.data.length > maxReceivedFrameBytes) {
          fail(new Error("Invalid WebSocket frame or frame exceeds the byte limit"));
          return;
        }
        const bytes = encoder.encode(event.data).byteLength;
        if (bytes > maxReceivedFrameBytes) {
          fail(new Error("WebSocket frame exceeds the byte limit"));
          return;
        }
        // Each entry has a minimum charge so the byte budget also bounds the message count.
        const charge = Math.max(bytes, maxQueuedBytes / maxQueuedFrames);
        if (charge > (controller.desiredSize ?? 0)) {
          fail(new Error("Exhausted WebSocket receive buffer"));
          return;
        }
        controller.enqueue({text: event.data, charge});
      };
      const close = (event: CloseEvent) => {
        if ([1008, 4401, 4403].includes(event.code)) {
          fail(new GatewayAuthenticationError("WebSocket access refused"));
          return;
        }
        done = true;
        cleanup();
        controller.close();
      };
      const error = () => fail(new Error("Gateway WebSocket closed"));
      socket.addEventListener("message", message);
      socket.addEventListener("close", close);
      socket.addEventListener("error", error);
      signal.addEventListener("abort", abort, {once: true});
      if (signal.aborted) abort();
    },
    cancel() {
      socket.close();
    },
  }, {highWaterMark: maxQueuedBytes, size: ({charge}) => charge});
}

async function* readFrames(stream: ReadableStream<{text: string}>): AsyncGenerator<string> {
  const reader = stream.getReader();
  try {
    while (true) {
      const result = await reader.read();
      if (result.done) return;
      yield result.value.text;
    }
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

async function* sseFrames(body: ReadableStream<Uint8Array>, signal: AbortSignal): AsyncGenerator<string> {
  const decoder = new TextDecoder("utf-8", {fatal: true, ignoreBOM: true});
  const reader = body.getReader();
  let cancellation: Promise<void> | undefined;
  const cancel = () => (cancellation ??= reader.cancel(signal.reason).catch(() => {}));
  let line = new Uint8Array(4096);
  let lineBytes = 0;
  let firstLine = true;
  let skipLf = false;
  let parts: string[] = [];
  let size = 0;
  signal.addEventListener("abort", cancel, {once: true});
  try {
    while (true) {
      signal.throwIfAborted();
      const next = await reader.read();
      if (next.done) return;
      const chunk = next.value;
      let start = 0;
      while (start < chunk.length) {
        if (skipLf && chunk[start] === 10) start++;
        skipLf = false;
        let end = start;
        while (end < chunk.length && chunk[end] !== 10 && chunk[end] !== 13) end++;
        const requiredBytes = lineBytes + end - start;
        const lineByte = (index: number) => index < lineBytes ? line[index] : chunk[start + index - lineBytes];
        const hasBom = firstLine && requiredBytes >= utf8BomBytes &&
          lineByte(0) === 239 && lineByte(1) === 187 && lineByte(2) === 191;
        const beginning = hasBom ? utf8BomBytes : 0;
        const lineLimit = maxReceivedFrameBytes + sseDataPrefixBytes + beginning;
        if (requiredBytes > lineLimit) throw new Error("Gateway SSE line exceeds the byte limit");
        if (requiredBytes > line.length) {
          const grown = new Uint8Array(Math.min(lineLimit, Math.max(line.length * 2, requiredBytes)));
          grown.set(line.subarray(0, lineBytes));
          line = grown;
        }
        line.set(chunk.subarray(start, end), lineBytes);
        lineBytes = requiredBytes;
        if (end === chunk.length) break;
        skipLf = chunk[end] === 13;
        start = end + 1;
        const text = decoder.decode(line.subarray(beginning, lineBytes));
        const textBytes = lineBytes - beginning;
        firstLine = false;
        lineBytes = 0;
        if (!text) {
          if (parts.length) yield parts.join("\n");
          parts = [];
          size = 0;
        } else if (text === "data" || text.startsWith("data:")) {
          const prefixBytes = text === "data" ? 4 : text[5] === " " ? sseDataPrefixBytes : 5;
          size += textBytes - prefixBytes + Number(parts.length > 0);
          if (size > maxReceivedFrameBytes) throw new Error("Gateway SSE frame exceeds the byte limit");
          parts.push(text.slice(prefixBytes));
        }
      }
    }
  } finally {
    signal.removeEventListener("abort", cancel);
    await cancel();
    reader.releaseLock();
  }
}

export function gatewayOrigin(endpoint: string): URL {
  const url = new URL(endpoint);
  const loopback = ["localhost", "127.0.0.1", "[::1]"].includes(url.hostname);
  if ((url.protocol !== "https:" && !(loopback && url.protocol === "http:")) ||
    url.username || url.password || url.search || url.hash || url.pathname !== "/") {
    throw new TypeError("Expected an HTTPS gateway origin or loopback HTTP origin");
  }
  return url;
}

export async function openTransport(
  options: TransportOptions,
  base: URL,
  signal: AbortSignal,
): Promise<Transport> {
  if (options.kind === "websocket") {
    const url = new URL("/gateway/v1/ws", base);
    url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
    const socket = await (options.open?.(url, signal) ?? new WebSocket(url));
    const frames = readFrames(websocketFrames(socket, signal));
    return {
      frames,
      async send(frame) {
        signal.throwIfAborted();
        if (socket.readyState !== 1 || socket.bufferedAmount > maxPendingSendBytes) {
          throw new Error("Gateway WebSocket cannot accept the frame");
        }
        socket.send(frame);
      },
    };
  }

  const fetcher = options.fetch ?? globalThis.fetch;
  const request = async (url: URL, method: "GET" | "POST", frame?: string) => {
    const headers = new Headers(await options.headers?.(new URL(url), signal));
    signal.throwIfAborted();
    headers.set("accept", method === "GET" ? "text/event-stream" : "application/json");
    if (method === "POST") headers.set("content-type", "application/json");
    const result = await fetcher(url, {
      method, headers, body: frame, signal, redirect: "error", credentials: options.credentials ?? "same-origin",
    });
    if (signal.aborted) {
      await result.body?.cancel(signal.reason).catch(() => {});
      signal.throwIfAborted();
    }
    if (result.status === 401 || result.status === 403) {
      await result.body?.cancel().catch(() => {});
      throw new GatewayAuthenticationError("Gateway HTTP access refused");
    }
    return result;
  };
  const response = await request(new URL("/gateway/v1/events", base), "GET");
  if (response.status !== 200 || !response.body ||
    response.headers.get("content-type")?.split(";")[0]?.trim() !== "text/event-stream") {
    await response.body?.cancel();
    throw new Error("Gateway did not open an SSE stream");
  }
  return {
    frames: sseFrames(response.body, signal),
    async send(frame, id) {
      const url = new URL(`/gateway/v1/connections/${encodeURIComponent(id)}/messages`, base);
      const result = await request(url, "POST", frame);
      await result.body?.cancel();
      if (result.status !== 202) throw new Error(`Gateway POST rejected delivery (${result.status})`);
    },
  };
}
