import { useEffect, useRef } from "react";
import { TriangleAlert } from "lucide-react";
import type { Answer } from "@/lib/api";
import { cn } from "@/lib/utils";
import { Markdown } from "@/components/Markdown";
import { PipelineDetails } from "@/components/PipelineDetails";
import { InlineSources } from "@/components/Sources";
import { Button } from "@/components/ui/button";

export interface Turn {
  id: string;
  role: "user" | "assistant";
  text: string;
  streaming?: boolean;
  answer?: Answer;
  error?: string;
  retry?: () => void;
  note?: string;
}

function Bubble({ turn }: { turn: Turn }) {
  const user = turn.role === "user";
  return (
    <li className={cn("anim-rise flex flex-col", user ? "items-end" : "items-start")}>
      <div
        className={cn(
          "max-w-[min(100%,42rem)] rounded-xl px-4 py-2.5 text-sm leading-relaxed break-words",
          user ? "whitespace-pre-wrap bg-action text-on-action" : "border border-border bg-surface text-foreground shadow-e1",
          turn.error && "border-danger/30 bg-danger-subtle",
        )}
      >
        {turn.error ? (
          <div className="flex items-start gap-2 text-danger" role="alert">
            <TriangleAlert className="mt-0.5 size-4 shrink-0" aria-hidden />
            <div>
              <p>{turn.error}</p>
              {turn.retry && (
                <Button size="sm" variant="secondary" className="mt-2" onClick={turn.retry}>
                  Try Again
                </Button>
              )}
            </div>
          </div>
        ) : (
          <>
            {turn.text ? (
              user ? turn.text : <Markdown text={turn.text} />
            ) : turn.streaming ? (
              <span className="text-muted">Thinking…</span>
            ) : null}
            {turn.streaming && turn.text && <span aria-hidden className="ml-0.5 inline-block h-4 w-px translate-y-0.5 bg-foreground [animation:caret_1s_steps(1)_infinite] motion-reduce:hidden" />}
          </>
        )}
      </div>
      {turn.note && <p className="mt-1 max-w-[42rem] text-xs text-muted">{turn.note}</p>}
      {turn.answer && !turn.streaming && (
        <div className="w-full max-w-[min(100%,42rem)]">
          <InlineSources citations={turn.answer.citations} />
          <PipelineDetails pipeline={turn.answer.pipeline} />
        </div>
      )}
    </li>
  );
}

export function MessageList({ turns, empty }: { turns: Turn[]; empty: React.ReactNode }) {
  const end = useRef<HTMLDivElement>(null);
  useEffect(() => {
    end.current?.scrollIntoView({ block: "end" });
  }, [turns]);
  return (
    <div className="min-h-0 flex-1 overflow-auto overscroll-contain px-1 py-4" role="log" aria-label="Conversation" aria-live="off">
      {turns.length === 0 ? (
        empty
      ) : (
        <ul className="mx-auto flex max-w-3xl flex-col gap-4">
          {turns.map((t) => (
            <Bubble key={t.id} turn={t} />
          ))}
        </ul>
      )}
      <div ref={end} />
    </div>
  );
}
