import type {JsonObject} from "./generated/app-server.js";
import type {Delta} from "./generated/gateway.js";
import {isObject} from "./protocol.js";

export interface LiveUpdate {
  readonly turnId: string;
  readonly callId: string;
  readonly status: "preview" | "final" | "cleared";
  readonly text: string;
  readonly incomplete: boolean;
  readonly writerEpoch?: number;
}

interface Preview {
  text: string;
  nextOffset: number;
  incomplete: boolean;
}

const maxPreviewBytes = 1_048_576;

export class LiveOutput {
  #turn?: string;
  #ended = false;
  #epoch = 0;
  readonly #previews = new Map<string, Preview>();
  readonly #finished = new Set<string>();
  #answer?: {seq: number; turn: string; text: string};

  constructor(private readonly notify: (update: LiveUpdate) => void) {}

  disconnect(): void {
    for (const call of this.#previews.keys()) this.#emit(call, "cleared", "", true);
    this.#previews.clear();
  }

  delta(frame: Delta): void {
    if ((this.#turn && this.#turn !== frame.turnId) || this.#ended || frame.writerEpoch < this.#epoch ||
      this.#finished.has(frame.callId)) return;
    this.#turn ??= frame.turnId;
    if (frame.writerEpoch > this.#epoch) {
      this.disconnect();
      this.#epoch = frame.writerEpoch;
    }
    let preview = this.#previews.get(frame.callId);
    if (!preview) {
      if (this.#previews.size >= 8) return;
      preview = {text: "", nextOffset: 0, incomplete: false};
      this.#previews.set(frame.callId, preview);
    }
    if (frame.startOffset < preview.nextOffset) return;
    if (frame.startOffset !== preview.nextOffset || frame.nextOffset > maxPreviewBytes) preview.incomplete = true;
    if (frame.nextOffset <= maxPreviewBytes) preview.text += frame.delta;
    preview.nextOffset = frame.nextOffset;
    this.#emit(frame.callId, "preview", preview.text, preview.incomplete);
  }

  durable(event: JsonObject, seq: number): void {
    const turn = event.run_id as string;
    if (event.type === "run_started") {
      if (this.#turn !== turn) this.#resetTurn(turn);
      return;
    }
    if (event.type === "model_call_started") {
      if (this.#turn !== turn) this.#resetTurn(turn);
      return;
    }
    if (event.type === "diagnostic" && event.code === "cycle_llm_response" &&
      isObject(event.details) && typeof event.details.assistant_message === "string") {
      this.#answer = {seq, turn, text: event.details.assistant_message};
      return;
    }
    if (event.type === "model_call_completed" || event.type === "model_call_failed") {
      if (!this.#turn) this.#turn = turn;
      if (this.#turn !== turn || typeof event.call_id !== "string") return;
      this.#previews.delete(event.call_id);
      this.#finished.add(event.call_id);
      const answer = this.#answer?.seq === seq && this.#answer.turn === turn ? this.#answer.text : undefined;
      if (event.type === "model_call_completed" && answer !== undefined) {
        this.#emit(event.call_id, "final", answer, false);
      } else {
        this.#emit(event.call_id, "cleared", "", false);
      }
      this.#answer = undefined;
      return;
    }
    if (event.type === "run_completed" || event.type === "run_failed" || event.type === "run_cancelled") {
      if (this.#turn !== turn) this.#resetTurn(turn);
      this.#ended = true;
      this.disconnect();
    }
  }

  #emit(callId: string, status: LiveUpdate["status"], text: string, incomplete: boolean): void {
    if (this.#turn) this.notify({turnId: this.#turn, callId, status, text, incomplete, writerEpoch: this.#epoch || undefined});
  }

  #resetTurn(turn: string): void {
    this.disconnect();
    this.#turn = turn;
    this.#ended = false;
    this.#answer = undefined;
    this.#finished.clear();
  }
}
