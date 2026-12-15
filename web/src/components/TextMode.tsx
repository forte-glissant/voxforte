import { useCallback, useRef } from "react";
import { askRag, sendChat, ApiError, type Answer } from "@/lib/api";
import { Composer } from "@/components/Composer";
import { EmptyState } from "@/components/EmptyState";
import { MessageList, type Turn } from "@/components/Messages";
import { SourcesPanel } from "@/components/Sources";

interface Props {
  mode: "chat" | "rag";
  turns: Turn[];
  setTurns: (f: (t: Turn[]) => Turn[]) => void;
  sessionId: string;
  busy: boolean;
  setBusy: (b: boolean) => void;
  latest: Answer | undefined;
}

const COPY = {
  chat: {
    title: "Ask About Your Device Manuals",
    body: "Chat remembers the conversation and searches the manuals when it needs to.",
    placeholder: "Ask a question about a device…",
  },
  rag: {
    title: "Ask The Manuals Directly",
    body: "RAG answers a single question from the manuals only, with every source cited.",
    placeholder: "Ask a question the manuals can answer…",
  },
};
const SUGGESTIONS = ["How do I reset a device to its factory settings?", "Which DMX modes does the fixture support?", "What does the status LED pattern mean?"];

let seq = 0;
const uid = () => `t${Date.now().toString(36)}${seq++}`;

export function TextMode({ mode, turns, setTurns, sessionId, busy, setBusy, latest }: Props) {
  const abort = useRef<AbortController | null>(null);

  const send = useCallback(
    async (text: string) => {
      const id = uid();
      const userId = uid();
      setTurns((t) => [...t, { id: userId, role: "user", text }, { id, role: "assistant", text: "", streaming: true }]);
      setBusy(true);
      abort.current = new AbortController();
      const patch = (p: Partial<Turn>) => setTurns((t) => t.map((x) => (x.id === id ? { ...x, ...p } : x)));
      try {
        let answer: Answer;
        if (mode === "chat") {
          let acc = "";
          answer = await sendChat(sessionId, text, { onDelta: (d) => patch({ text: (acc += d) }) }, abort.current.signal);
        } else {
          answer = await askRag(text, abort.current.signal);
        }
        patch({ text: answer.text, streaming: false, answer });
      } catch (e) {
        if ((e as Error).name === "AbortError") return patch({ streaming: false });
        const msg = e instanceof ApiError ? e.message : "Something went wrong. Please try again.";
        const retry = e instanceof ApiError && !e.retry ? undefined : () => {
          setTurns((t) => t.filter((x) => x.id !== id && x.id !== userId));
          void send(text);
        };
        patch({ error: msg, streaming: false, text: "", retry });
      } finally {
        setBusy(false);
      }
    },
    [mode, sessionId, setTurns, setBusy],
  );

  const c = COPY[mode];
  return (
    <div className="grid min-h-0 flex-1 gap-4 lg:grid-cols-[minmax(0,1fr)_340px]">
      <section className="flex min-h-0 flex-col" aria-label={mode === "chat" ? "Chat" : "RAG"}>
        <MessageList
          turns={turns}
          empty={<EmptyState title={c.title} body={c.body} suggestions={SUGGESTIONS} onPick={(q) => !busy && void send(q)} />}
        />
        <Composer onSend={(t) => void send(t)} busy={busy} placeholder={c.placeholder} />
      </section>
      <div className="hidden min-h-0 lg:flex lg:flex-col">
        <SourcesPanel citations={latest?.citations ?? []} abstained={latest?.abstained ?? false} />
      </div>
    </div>
  );
}
