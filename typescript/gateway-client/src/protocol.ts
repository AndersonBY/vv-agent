import type {JsonObject, JsonRpcMessage} from "./generated/app-server.js";
import {gatewayVersion} from "./generated/gateway.js";
import type {Delta, GatewayFrame} from "./generated/gateway.js";
import {validateOuter, validateRpc} from "./validators.js";

export class GatewayProtocolError extends Error {}

export function isObject(value: unknown): value is JsonObject {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

const encoder = new TextEncoder();
const loneSurrogate = /[\uD800-\uDFFF]/u;

function validDelta(frame: Delta): boolean {
  return !loneSurrogate.test(frame.delta) &&
    frame.nextOffset === frame.startOffset + encoder.encode(frame.delta).byteLength;
}

export function decodeFrame(text: string): GatewayFrame {
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch {
    throw new GatewayProtocolError("Invalid gateway JSON");
  }
  if (!validateOuter(value)) throw new GatewayProtocolError("Invalid gateway frame shape");
  const frame = value as GatewayFrame;
  if (frame.kind === "rpc" && !validateRpc(frame.message)) throw new GatewayProtocolError("Invalid App Server RPC");
  if (frame.kind === "delta" && !validDelta(frame)) throw new GatewayProtocolError("Invalid gateway UTF-8 offsets");
  if (frame.kind === "event" && (
    frame.event.version !== "v6" || typeof frame.event.type !== "string" || !frame.event.type ||
    typeof frame.event.event_id !== "string" || !frame.event.event_id ||
    typeof frame.event.run_id !== "string" || !frame.event.run_id ||
    frame.event.session_id !== frame.cursor.threadId || frame.cursor.offset === 0
  )) throw new GatewayProtocolError("Invalid gateway RunEvent identity");
  return frame;
}

export function rpcFrame(message: JsonRpcMessage): string {
  if (!validateRpc(message)) throw new GatewayProtocolError("Invalid outgoing App Server RPC");
  return JSON.stringify({schemaVersion: gatewayVersion, kind: "rpc", message});
}
