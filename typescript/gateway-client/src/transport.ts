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

const maxFrameLength = 1_048_576;

function websocketFrames(socket: WebSocket, signal: AbortSignal): ReadableStream<string> {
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
        if (typeof event.data !== "string" || event.data.length > maxFrameLength ||
          (controller.desiredSize ?? 0) <= 0) {
          fail(new Error("Invalid frame or exhausted WebSocket receive buffer"));
          return;
        }
        controller.enqueue(event.data);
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
  }, {highWaterMark: 32});
}

async function* readFrames(stream: ReadableStream<string>): AsyncGenerator<string> {
  const reader = stream.getReader();
  try {
    while (true) {
      const result = await reader.read();
      if (result.done) return;
      yield result.value;
    }
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

async function* sseFrames(body: ReadableStream<Uint8Array>, signal: AbortSignal): AsyncGenerator<string> {
  const decoder = new TextDecoder("utf-8", {fatal: true});
  const reader = body.getReader();
  let cancellation: Promise<void> | undefined;
  const cancel = () => (cancellation ??= reader.cancel(signal.reason).catch(() => {}));
  let pending = "";
  let data: string[] = [];
  let size = 0;
  signal.addEventListener("abort", cancel, {once: true});
  try {
    while (true) {
      signal.throwIfAborted();
      const next = await reader.read();
      if (next.done) return;
      pending += decoder.decode(next.value, {stream: true});
      let separator: number;
      while ((separator = pending.search(/[\r\n]/)) >= 0) {
        const ending = pending[separator];
        if (ending === "\r" && separator === pending.length - 1) break;
        const line = pending.slice(0, separator);
        pending = pending.slice(separator + (ending === "\r" && pending[separator + 1] === "\n" ? 2 : 1));
        if (!line) {
          if (data.length) yield data.join("\n");
          data = [];
          size = 0;
        } else if (line === "data" || line.startsWith("data:")) {
          const value = line.slice(5).replace(/^ /, "");
          size += value.length + 1;
          if (size > maxFrameLength) throw new Error("Gateway SSE event exceeds the frame limit");
          data.push(value);
        }
      }
      if (pending.length > maxFrameLength) throw new Error("Gateway SSE line exceeds the frame limit");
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
        if (socket.readyState !== 1 || socket.bufferedAmount > maxFrameLength) {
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
