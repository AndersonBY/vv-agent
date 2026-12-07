import type {
  ClientRequest, EventCursor, InitializeParams, JsonObject, JsonRpcMessage,
  JsonRpcSuccess, RequestId,
} from "./generated/app-server.js";
import {gatewayVersion} from "./generated/gateway.js";
import type {GatewayFrame, Subscribe, Unsubscribe} from "./generated/gateway.js";
import {LiveOutput} from "./live.js";
import type {LiveUpdate} from "./live.js";
import {decodeFrame, GatewayProtocolError, isObject, rpcFrame} from "./protocol.js";
import {gatewayOrigin, GatewayAuthenticationError, openTransport} from "./transport.js";
import type {Transport, TransportOptions} from "./transport.js";

export * from "./generated/app-server.js";
export {gatewayVersion, GatewayProtocolError, GatewayAuthenticationError};
export type {GatewayFrame, LiveUpdate, TransportOptions};

type Call<T = Extract<ClientRequest, {id: RequestId}>> =
  T extends ClientRequest ? Omit<T, "id" | "jsonrpc"> : never;
type RpcResult = JsonRpcSuccess["result"];
type RpcReply = Extract<JsonRpcMessage, {result: unknown} | {error: unknown}>;

export interface DurableProgress {
  readonly cursor: Readonly<EventCursor>;
  readonly event?: Readonly<JsonObject>;
}

export interface SubscriptionOptions {
  afterCursor?: EventCursor;
  apply: (progress: DurableProgress) => void | Promise<void>;
  onCaughtUp?: (cursor: Readonly<EventCursor>) => void;
  onLive?: (update: LiveUpdate) => void;
}

export interface GatewayOptions {
  origins: readonly string[];
  transport: TransportOptions;
  initialize: InitializeParams;
  retry?: {attempts?: number; initialDelayMs?: number; maxDelayMs?: number};
  requestTimeoutMs?: number;
  onConnected?: (origin: string) => void;
  onError?: (error: unknown, threadId?: string) => void;
  onRpc?: (message: JsonRpcMessage, reply: (response: RpcReply) => Promise<void>) => void;
}

export class GatewayDisconnectedError extends Error {}

export class GatewayRpcError extends Error {
  constructor(readonly cause: Extract<RpcReply, {error: unknown}>["error"]) {
    super(cause.message, {cause});
  }
}

interface Subscription {
  options: SubscriptionOptions;
  cursor?: Readonly<EventCursor>;
  through?: Readonly<EventCursor>;
  requestId?: string;
  subscribed: boolean;
  acknowledgement?: ReturnType<typeof setTimeout>;
  events: Set<string>;
  live: LiveOutput;
}

interface Connection {
  controller: AbortController;
  transport: Transport;
  id?: string;
  initialized: boolean;
  writes: Promise<void>;
  unsubscribes: Map<string, {requestId: string; timer: ReturnType<typeof setTimeout>}>;
  pending: Map<string, (message?: RpcReply) => void>;
}

function compare(left: Readonly<EventCursor>, right: Readonly<EventCursor>): number {
  if (left.threadId !== right.threadId || (left.seq === right.seq && left.recordDigest !== right.recordDigest)) {
    throw new GatewayProtocolError("Gateway cursor identity changed");
  }
  return left.seq - right.seq || left.offset - right.offset;
}

function delay(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    const done = () => {
      clearTimeout(timer);
      signal.removeEventListener("abort", done);
      resolve();
    };
    const timer = setTimeout(done, ms);
    signal.addEventListener("abort", done, {once: true});
    if (signal.aborted) done();
  });
}

export class GatewayClient {
  readonly #origins: URL[];
  readonly #subscriptions = new Map<string, Subscription>();
  readonly #lifetime = new AbortController();
  readonly #retry: {attempts: number; initialDelayMs: number; maxDelayMs: number};
  readonly #timeout: number;
  #connection?: Connection;
  #started = false;
  #nextId = 0;

  constructor(private readonly options: GatewayOptions) {
    if (!options.origins.length) throw new TypeError("Supply at least one gateway origin");
    this.#origins = options.origins.map(gatewayOrigin);
    this.#retry = {attempts: 8, initialDelayMs: 250, maxDelayMs: 8000, ...options.retry};
    this.#timeout = options.requestTimeoutMs ?? 10000;
    if (![...Object.values(this.#retry), this.#timeout].every((n) => Number.isSafeInteger(n) && n > 0) ||
      this.#retry.initialDelayMs > this.#retry.maxDelayMs) throw new TypeError("Invalid gateway retry or timeout");
  }

  start(): void {
    if (this.#started || this.#lifetime.signal.aborted) return;
    this.#started = true;
    void this.#run();
  }

  close(): void {
    this.#lifetime.abort(new GatewayDisconnectedError("Gateway client closed"));
  }

  request(call: Call): Promise<RpcResult> {
    const connection = this.#connection;
    if (!connection?.initialized || connection.controller.signal.aborted) {
      return Promise.reject(new GatewayDisconnectedError("Gateway is disconnected"));
    }
    if (call.method === "initialize") return Promise.reject(new TypeError("Gateway owns the initialize handshake"));
    return this.#request(connection, call);
  }

  subscribe(threadId: string, options: SubscriptionOptions): void {
    if (this.#lifetime.signal.aborted) throw new GatewayDisconnectedError("Gateway client closed");
    if (!threadId || this.#subscriptions.has(threadId) || this.#connection?.unsubscribes.has(threadId)) {
      throw new TypeError("Thread already has a subscription transition or its ID is invalid");
    }
    if (this.#subscriptions.size >= 64) throw new RangeError("Gateway client subscription limit reached");
    const cursor = options.afterCursor === undefined ? undefined : Object.freeze({...options.afterCursor});
    decodeFrame(JSON.stringify({schemaVersion: gatewayVersion, kind: "subscribe", requestId: "check", threadId, afterCursor: cursor}));
    if (cursor && cursor.threadId !== threadId) throw new TypeError("Cursor belongs to a different thread");
    const subscription = {
      options, cursor, subscribed: false, events: new Set<string>(), live: new LiveOutput(options.onLive ?? (() => {})),
    };
    this.#subscriptions.set(threadId, subscription);
    if (this.#connection?.initialized) this.#subscribe(this.#connection, threadId, subscription);
  }

  unsubscribe(threadId: string): void {
    const subscription = this.#subscriptions.get(threadId);
    this.#subscriptions.delete(threadId);
    clearTimeout(subscription?.acknowledgement);
    subscription?.live.disconnect();
    const connection = this.#connection;
    if (!subscription?.requestId || !connection?.initialized) return;
    const requestId = String(++this.#nextId);
    connection.unsubscribes.set(threadId, {requestId, timer: this.#controlDeadline(connection)});
    const frame: Unsubscribe = {schemaVersion: gatewayVersion, kind: "unsubscribe", requestId, threadId};
    void this.#send(connection, JSON.stringify(frame)).catch(() => {});
  }

  #subscribe(connection: Connection, threadId: string, subscription: Subscription): void {
    const requestId = String(++this.#nextId);
    subscription.requestId = requestId;
    subscription.through = undefined;
    subscription.subscribed = false;
    subscription.acknowledgement = this.#controlDeadline(connection);
    const frame: Subscribe = {
      schemaVersion: gatewayVersion, kind: "subscribe", requestId, threadId, afterCursor: subscription.cursor,
    };
    void this.#send(connection, JSON.stringify(frame)).catch(() => {});
  }

  #controlDeadline(connection: Connection): ReturnType<typeof setTimeout> {
    return setTimeout(
      () => connection.controller.abort(new GatewayDisconnectedError("Gateway subscription acknowledgement timed out")),
      this.#timeout,
    );
  }

  #send(connection: Connection, text: string): Promise<void> {
    const write = connection.writes.then(() => {
      connection.controller.signal.throwIfAborted();
      if (!connection.id) throw new GatewayProtocolError("Missing gateway connection ID");
      return connection.transport.send(text, connection.id);
    });
    connection.writes = write.catch((error) => connection.controller.abort(error));
    return write;
  }

  async #request(connection: Connection, call: Call): Promise<RpcResult> {
    if (connection.pending.size >= 64) throw new Error("Gateway RPC pending limit reached");
    const id = String(++this.#nextId);
    const frame = rpcFrame({...call, jsonrpc: "2.0", id} as ClientRequest);
    let timer: ReturnType<typeof setTimeout>;
    let settle: (message?: RpcReply) => void;
    const reply = new Promise<RpcResult>((resolve, reject) => {
      settle = (message) => {
        if (!message) reject(new GatewayDisconnectedError("Gateway connection lost while awaiting an RPC response"));
        else if ("error" in message) reject(new GatewayRpcError(message.error));
        else resolve(message.result);
      };
      timer = setTimeout(() => {
        connection.controller.abort(new GatewayDisconnectedError("Gateway RPC response timed out"));
      }, this.#timeout);
      connection.pending.set(id, settle);
    });
    void this.#send(connection, frame).catch(() => settle());
    try {
      return await reply;
    } finally {
      clearTimeout(timer!);
      connection.pending.delete(id);
    }
  }

  async #run(): Promise<void> {
    let failures = 0;
    let nextOrigin = 0;
    const lifetime = this.#lifetime.signal;
    while (!lifetime.aborted) {
      const origin = this.#origins[nextOrigin++ % this.#origins.length];
      const started = Date.now();
      try {
        await this.#connect(origin, lifetime);
      } catch (error) {
        if (lifetime.aborted) return;
        this.options.onError?.(error);
        if (error instanceof GatewayAuthenticationError || error instanceof GatewayProtocolError) {
          this.close();
          return;
        }
      }
      if (Date.now() - started >= 30000) failures = 0;
      if (++failures >= this.#retry.attempts) {
        this.close();
        return;
      }
      await delay(Math.min(this.#retry.maxDelayMs, this.#retry.initialDelayMs * 2 ** (failures - 1)), lifetime);
    }
  }

  async #connect(origin: URL, lifetime: AbortSignal): Promise<void> {
    const controller = new AbortController();
    const signal = controller.signal;
    const close = () => controller.abort(lifetime.reason);
    lifetime.addEventListener("abort", close, {once: true});
    if (lifetime.aborted) close();
    const readyDeadline = setTimeout(() => controller.abort(new GatewayDisconnectedError("Gateway handshake timed out")), this.#timeout);
    try {
      const transport = await openTransport(this.options.transport, origin, signal);
      const connection: Connection = {
        controller, transport, initialized: false, writes: Promise.resolve(), unsubscribes: new Map(), pending: new Map(),
      };
      this.#connection = connection;
      const iterator = transport.frames[Symbol.asyncIterator]();
      const disconnected = () => {
        for (const resolve of connection.pending.values()) resolve();
      };
      signal.addEventListener("abort", disconnected, {once: true});
      try {
        const first = await iterator.next();
        signal.throwIfAborted();
        if (first.done) throw new GatewayDisconnectedError("Gateway closed before ready");
        const frame = decodeFrame(first.value);
        if (frame.kind !== "ready") throw new GatewayProtocolError("Gateway ready frame must be first");
        connection.id = frame.connectionId;
        const reading = (async () => {
          while (true) {
            const next = await iterator.next();
            if (next.done) throw new GatewayDisconnectedError("Gateway stream closed");
            signal.throwIfAborted();
            await this.#receive(connection, decodeFrame(next.value));
          }
        })();
        // Preserve a single reader while initialize waits for its RPC response.
        await Promise.race([reading, this.#initialize(connection)]);
        clearTimeout(readyDeadline);
        for (const [threadId, subscription] of this.#subscriptions) this.#subscribe(connection, threadId, subscription);
        this.options.onConnected?.(origin.origin);
        await reading;
      } finally {
        controller.abort();
        disconnected();
        for (const {timer} of connection.unsubscribes.values()) clearTimeout(timer);
        await iterator.return?.().catch(() => {});
      }
    } catch (error) {
      if (signal.reason instanceof GatewayAuthenticationError) throw signal.reason;
      throw error;
    } finally {
      clearTimeout(readyDeadline);
      lifetime.removeEventListener("abort", close);
      controller.abort();
      this.#connection = undefined;
      for (const subscription of this.#subscriptions.values()) {
        clearTimeout(subscription.acknowledgement);
        subscription.subscribed = false;
        subscription.live.disconnect();
      }
    }
  }

  async #initialize(connection: Connection): Promise<void> {
    const result = await this.#request(connection, {method: "initialize", params: this.options.initialize});
    if (!isObject(result) || result.protocolVersion !== "v5") {
      throw new GatewayProtocolError("App Server protocol version mismatch");
    }
    await this.#send(connection, rpcFrame({jsonrpc: "2.0", method: "initialized"}));
    connection.initialized = true;
  }

  async #receive(connection: Connection, frame: GatewayFrame): Promise<void> {
    if (frame.kind === "rpc") {
      const message = frame.message;
      if ("id" in message && !("method" in message)) {
        const pending = typeof message.id === "string" ? connection.pending.get(message.id) : undefined;
        if (pending) pending(message);
        return;
      }
      this.options.onRpc?.(message, async (response) => {
        if (!("id" in message) || message.id !== response.id) throw new TypeError("RPC response does not match the server request");
        await this.#send(connection, rpcFrame(response));
      });
      return;
    }
    if (frame.kind === "error") {
      for (const {requestId} of connection.unsubscribes.values()) {
        if (requestId === frame.requestId) {
          connection.controller.abort(new Error(`Gateway unsubscribe failed: ${frame.code}`));
          return;
        }
      }
      for (const [threadId, subscription] of this.#subscriptions) {
        if (subscription.requestId === frame.requestId) {
          clearTimeout(subscription.acknowledgement);
          if (frame.code === "connection_unavailable") {
            connection.controller.abort(new GatewayDisconnectedError("Gateway owner unavailable"));
            return;
          }
          this.#subscriptions.delete(threadId);
          subscription.live.disconnect();
          this.options.onError?.(new Error(`Gateway subscription failed: ${frame.code}`), threadId);
          return;
        }
      }
      return;
    }
    if (frame.kind === "unsubscribed") {
      const unsubscribe = connection.unsubscribes.get(frame.threadId);
      if (unsubscribe?.requestId === frame.requestId) {
        clearTimeout(unsubscribe.timer);
        connection.unsubscribes.delete(frame.threadId);
      }
      return;
    }
    if (frame.kind === "ready" || frame.kind === "subscribe" || frame.kind === "unsubscribe") {
      throw new GatewayProtocolError("Unexpected gateway server frame");
    }
    const threadId = frame.kind === "event" || frame.kind === "checkpoint" ? frame.cursor.threadId : frame.threadId;
    const subscription = this.#subscriptions.get(threadId);
    if (!subscription) return;
    if (frame.kind === "subscribed") {
      if (subscription.requestId !== frame.requestId) return;
      if (subscription.subscribed || frame.throughCursor.threadId !== threadId ||
        (subscription.cursor && compare(subscription.cursor, frame.throughCursor) > 0)) {
        throw new GatewayProtocolError("Unexpected gateway replay boundary");
      }
      subscription.subscribed = true;
      clearTimeout(subscription.acknowledgement);
      subscription.through = Object.freeze({...frame.throughCursor});
      this.#caughtUp(subscription);
    } else if (subscription.subscribed) {
      if (frame.kind === "delta") {
        if (!subscription.through) subscription.live.delta(frame);
      } else {
        await this.#apply(subscription, frame);
      }
    }
  }

  async #apply(subscription: Subscription, frame: Extract<GatewayFrame, {kind: "event" | "checkpoint"}>): Promise<void> {
    const cursor = Object.freeze({...frame.cursor});
    const previous = subscription.cursor;
    if (previous && compare(previous, cursor) >= 0) return;
    if (subscription.through && compare(cursor, subscription.through) > 0) {
      throw new GatewayProtocolError("Gateway tail overtook the replay boundary");
    }
    if (frame.kind === "event") {
      const expectedOffset = previous?.seq === cursor.seq ? previous.offset + 1 : 1;
      if (cursor.offset !== expectedOffset) throw new GatewayProtocolError("Gateway skipped an event offset");
      const eventId = String(frame.event.event_id);
      if (subscription.events.has(eventId)) throw new GatewayProtocolError("Duplicate event ID at a new cursor");
      await subscription.options.apply({cursor, event: frame.event});
      subscription.cursor = cursor;
      subscription.events.add(eventId);
      if (subscription.events.size > 1024) subscription.events.delete(subscription.events.values().next().value!);
      subscription.live.durable(frame.event, cursor.seq);
    } else {
      await subscription.options.apply({cursor});
      subscription.cursor = cursor;
    }
    this.#caughtUp(subscription);
  }

  #caughtUp(subscription: Subscription): void {
    if (!subscription.through || !subscription.cursor || compare(subscription.cursor, subscription.through) !== 0) return;
    subscription.through = undefined;
    subscription.options.onCaughtUp?.(subscription.cursor);
  }
}
