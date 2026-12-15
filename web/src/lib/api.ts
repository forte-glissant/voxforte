/** Typed client for the VoxForte HTTP API. Errors are always turned into friendly messages. */

export type ModeId = "chat" | "rag" | "speech";

export interface Health {
  status: "ok" | "degraded" | "unavailable";
  database: boolean;
  index: { ready: boolean; documents: number | null; chunks: number | null };
  modes: Record<ModeId, boolean>;
}

export interface Citation {
  n: number;
  filename: string;
  page: number | null;
  chunk_id?: number | string;
  snippet: string;
  score?: number | null;
}

export interface ChunkHit {
  n?: number;
  chunk_id: number | string;
  filename: string;
  page: number | null;
  vector_score?: number | null;
  text_score?: number | null;
  rrf?: number | null;
  content: string;
}

export interface Timings {
  [stage: string]: number;
}

export interface Pipeline {
  kind: ModeId;
  chunks: ChunkHit[];
  rawLlm?: unknown;
  transcript?: string;
  replyText?: string;
  timings: Timings;
  model?: string;
  language?: string;
}

export interface Answer {
  text: string;
  abstained: boolean;
  citations: Citation[];
  pipeline: Pipeline;
}

export class ApiError extends Error {
  code: string;
  retry: boolean;
  constructor(message: string, code = "error", retry = true) {
    super(message);
    this.code = code;
    this.retry = retry;
  }
}

const GENERIC = "Something went wrong on our side. Please try again in a moment.";

const FRIENDLY: Record<string, string> = {
  empty_input: "Please type a question first.",
  too_long: "That message is too long. Please shorten it and try again.",
  rate_limited: "You are sending requests too quickly. Please wait a few seconds and try again.",
  timeout: "The assistant took too long to answer. Please try again.",
  unavailable: "The assistant is temporarily unavailable. Please try again shortly.",
  mode_unavailable: "This mode is not available right now.",
  index_not_ready: "The manuals are still being indexed. Please try again in a few minutes.",
  upstream_error: "The language model could not be reached. Please try again.",
  audio_too_long: "That recording is longer than 30 seconds. Please record a shorter clip.",
  audio_too_large: "That recording is too large. Please record a shorter clip.",
  audio_too_short: "That recording is too short. Please hold on a little longer.",
  empty_audio: "No audio was captured. Please check your microphone and try again.",
  unsupported_audio: "That audio format is not supported. Please use a recording or another audio file.",
};

function friendly(code: string | undefined, message?: string): string {
  if (code && FRIENDLY[code]) return FRIENDLY[code];
  // Backend messages are already written for people; never show anything that looks like a trace.
  if (message && message.length < 240 && !/\bat\s+\S+:\d+|panicked|stack/i.test(message)) return message;
  return GENERIC;
}

async function failFrom(res: Response): Promise<ApiError> {
  let code = "error";
  let message: string | undefined;
  try {
    const body = await res.json();
    code = body.code ?? body.error ?? code;
    message = body.message;
  } catch {
    /* non-JSON error body */
  }
  if (res.status === 429) code = "rate_limited";
  return new ApiError(friendly(code, message), code, res.status >= 429 || res.status === 503);
}

function network(): ApiError {
  return new ApiError("Cannot reach the server. Check your connection and try again.", "network");
}

export async function fetchHealth(signal?: AbortSignal): Promise<Health | null> {
  try {
    const res = await fetch("/health", { signal });
    return (await res.json()) as Health;
  } catch {
    return null;
  }
}

export async function fetchModeReasons(): Promise<Partial<Record<ModeId, string>>> {
  try {
    const res = await fetch("/api/modes");
    const body = await res.json();
    const out: Partial<Record<ModeId, string>> = {};
    for (const m of ["chat", "rag", "speech"] as ModeId[]) {
      if (body[m] && body[m].available === false) out[m] = String(body[m].reason ?? "Unavailable");
    }
    return out;
  } catch {
    return {};
  }
}

function toCitations(raw: unknown): Citation[] {
  if (!Array.isArray(raw)) return [];
  return raw.map((c: Record<string, unknown>, i) => ({
    n: Number(c.n ?? i + 1),
    filename: String(c.filename ?? c.file_name ?? "document"),
    page: c.page == null ? null : Number(c.page),
    chunk_id: c.chunk_id as number | string | undefined,
    snippet: String(c.snippet ?? ""),
    score: (c.score as number | undefined) ?? null,
  }));
}

/** Attach a relevance score to each citation from the retrieved chunks, when they line up. */
function scoreCitations(cites: Citation[], chunks: ChunkHit[]): Citation[] {
  return cites.map((c) => {
    const hit = chunks.find((h) => String(h.chunk_id) === String(c.chunk_id));
    return hit ? { ...c, score: hit.vector_score ?? c.score ?? null } : c;
  });
}

function toChunks(raw: unknown): ChunkHit[] {
  if (!Array.isArray(raw)) return [];
  return raw.map((h: Record<string, unknown>, i) => ({
    n: Number(h.n ?? i + 1),
    chunk_id: (h.chunk_id as number | string) ?? i,
    filename: String(h.filename ?? h.file_name ?? "document"),
    page: h.page == null ? null : Number(h.page),
    vector_score: (h.vector_score ?? h.similarity ?? null) as number | null,
    text_score: (h.text_score ?? null) as number | null,
    rrf: (h.rrf ?? h.score ?? null) as number | null,
    content: String(h.content ?? ""),
  }));
}

function numericRecord(raw: unknown): Timings {
  const out: Timings = {};
  if (raw && typeof raw === "object") {
    for (const [k, v] of Object.entries(raw as Record<string, unknown>)) {
      if (typeof v === "number") out[k.replace(/_ms$/, "")] = v;
    }
  }
  return out;
}

// ---------- RAG ----------

export async function askRag(question: string, signal?: AbortSignal): Promise<Answer> {
  let res: Response;
  try {
    res = await fetch("/api/rag", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
      signal,
    });
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e;
    throw network();
  }
  if (!res.ok) throw await failFrom(res);
  const b = await res.json();
  const chunks = toChunks(b.intermediate?.chunks);
  return {
    text: String(b.answer ?? ""),
    abstained: Boolean(b.abstained),
    citations: scoreCitations(toCitations(b.citations), chunks),
    pipeline: {
      kind: "rag",
      chunks,
      timings: numericRecord(b.intermediate?.timings_ms),
      model: b.intermediate?.model,
      rawLlm: b.intermediate?.usage ? { model: b.intermediate.model, usage: b.intermediate.usage } : undefined,
    },
  };
}

// ---------- Chat (SSE) ----------

export interface SseEvent {
  event: string;
  data: unknown;
}

/** Parse a text/event-stream body into events. Exposed for tests. */
export function parseSse(buffer: string): { events: SseEvent[]; rest: string } {
  const events: SseEvent[] = [];
  const parts = buffer.split(/\r?\n\r?\n/);
  const rest = parts.pop() ?? "";
  for (const block of parts) {
    let event = "message";
    const data: string[] = [];
    for (const line of block.split(/\r?\n/)) {
      if (line.startsWith("event:")) event = line.slice(6).trim();
      else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
    }
    if (!data.length) continue;
    try {
      events.push({ event, data: JSON.parse(data.join("\n")) });
    } catch {
      events.push({ event, data: data.join("\n") });
    }
  }
  return { events, rest };
}

export interface ChatHandlers {
  onState?: (state: string) => void;
  onDelta?: (text: string) => void;
}

function chatAnswer(d: Record<string, unknown>): Answer {
  const inter = (d.intermediate ?? {}) as Record<string, unknown>;
  const chunks = toChunks(inter.chunks);
  const raw = inter.raw_response ?? d.raw_llm;
  return {
    text: String(d.text ?? ""),
    abstained: Boolean(d.abstained),
    citations: scoreCitations(toCitations(d.citations), chunks),
    pipeline: {
      kind: "chat",
      chunks,
      rawLlm: raw,
      timings: numericRecord(inter.timings_ms ?? d.timings),
      language: d.lang as string | undefined,
      model: (raw as { model?: string } | undefined)?.model,
    },
  };
}

export async function sendChat(
  sessionId: string,
  message: string,
  handlers: ChatHandlers,
  signal?: AbortSignal,
): Promise<Answer> {
  let res: Response;
  try {
    res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify({ session_id: sessionId, message }),
      signal,
    });
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e;
    throw network();
  }
  if (!res.ok) throw await failFrom(res);
  if (!res.body) throw new ApiError(GENERIC);

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  let done: Answer | null = null;
  try {
    for (;;) {
      const { value, done: finished } = await reader.read();
      if (finished) break;
      buf += decoder.decode(value, { stream: true });
      const parsed = parseSse(buf);
      buf = parsed.rest;
      for (const ev of parsed.events) {
        const d = (ev.data ?? {}) as Record<string, unknown>;
        if (ev.event === "state") handlers.onState?.(String(d.state ?? ""));
        else if (ev.event === "delta") handlers.onDelta?.(String(d.text ?? ""));
        else if (ev.event === "done") done = chatAnswer(d);
        else if (ev.event === "error") {
          const code = String(d.code ?? "error");
          throw new ApiError(friendly(code, d.message as string | undefined), code, d.retry !== false);
        }
      }
    }
  } catch (e) {
    if (e instanceof ApiError || (e as Error).name === "AbortError") throw e;
    throw network();
  }
  if (!done) throw new ApiError("The answer was interrupted. Please try again.", "interrupted");
  return done;
}

export async function resetChat(sessionId: string): Promise<void> {
  try {
    await fetch("/api/chat/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId }),
    });
  } catch {
    /* a failed reset must never block the local reset */
  }
}

// ---------- Speech ----------

export interface SpeechResult {
  status: "ok" | "retry";
  transcript: string;
  replyText: string;
  audioBase64: string | null;
  message?: string;
  reason?: string;
  answer: Answer;
}

export async function sendSpeech(sessionId: string, wav: Blob, signal?: AbortSignal): Promise<SpeechResult> {
  const form = new FormData();
  form.append("audio", wav, "recording.wav");
  let res: Response;
  try {
    res = await fetch(`/api/speech?session_id=${encodeURIComponent(sessionId)}`, {
      method: "POST",
      body: form,
      signal,
    });
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e;
    throw network();
  }
  if (!res.ok) throw await failFrom(res);
  const b = await res.json();
  const inter = (b.intermediate ?? {}) as Record<string, unknown>;
  const chunks = toChunks(inter.chunks);
  const transcript = String(b.transcript ?? inter.transcript ?? "");
  const replyText = String(b.reply_text ?? b.message ?? "");
  return {
    status: b.status === "retry" ? "retry" : "ok",
    transcript,
    replyText,
    audioBase64: b.audio_base64 ?? null,
    message: b.message,
    reason: b.reason,
    answer: {
      text: replyText,
      abstained: Boolean(b.abstained),
      citations: scoreCitations(toCitations(b.citations ?? inter.citations), chunks),
      pipeline: {
        kind: "speech",
        chunks,
        transcript,
        replyText,
        rawLlm: { tool_calls: inter.tool_calls, no_speech_prob: inter.no_speech_prob, avg_logprob: inter.avg_logprob },
        timings: numericRecord(b.timings_ms),
        language: (b.language ?? inter.language) as string | undefined,
      },
    },
  };
}
