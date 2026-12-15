import { useState } from "react";
import { Dialog } from "radix-ui";
import { FileText, X } from "lucide-react";
import type { Citation } from "@/lib/api";
import { formatScore } from "@/lib/utils";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";

export function CitationCard({ c, onOpen }: { c: Citation; onOpen: (c: Citation) => void }) {
  return (
    <button
      type="button"
      onClick={() => onOpen(c)}
      className="press group flex w-full min-h-11 items-start gap-3 rounded-lg border border-border bg-surface p-3 text-left shadow-e1 hover:border-border-strong hover:bg-sunken"
    >
      <span className="grid size-8 shrink-0 place-items-center rounded-md bg-action-subtle text-action">
        <FileText className="size-4" aria-hidden />
      </span>
      <span className="min-w-0 flex-1">
        <span className="flex items-center gap-2">
          <span className="truncate text-sm font-medium text-foreground">{c.filename}</span>
          <Badge tone="info" className="ml-auto shrink-0">
            [{c.n}]
          </Badge>
        </span>
        <span className="mt-0.5 flex items-center gap-2 text-xs text-muted">
          {c.page != null && <span>Page {c.page}</span>}
          {c.score != null && <span className="tabular">Score {formatScore(c.score)}</span>}
        </span>
        <span className="mt-1.5 line-clamp-2 text-xs text-muted">{c.snippet}</span>
      </span>
    </button>
  );
}

export function SnippetDialog({ citation, onClose }: { citation: Citation | null; onClose: () => void }) {
  return (
    <Dialog.Root open={citation !== null} onOpenChange={(o) => !o && onClose()}>
      <Dialog.Portal>
        <Dialog.Overlay className="dlg-overlay fixed inset-0 z-40 bg-foreground/45" />
        <Dialog.Content className="dlg-content fixed top-1/2 left-1/2 z-50 w-[min(36rem,calc(100vw-2rem))] -translate-x-1/2 -translate-y-1/2 rounded-xl bg-surface p-5 shadow-e2 overscroll-contain">
          {citation && (
            <>
              <div className="flex items-start justify-between gap-3">
                <div className="min-w-0">
                  <Dialog.Title className="truncate text-base font-semibold">{citation.filename}</Dialog.Title>
                  <Dialog.Description className="mt-0.5 flex gap-2 text-xs text-muted">
                    {citation.page != null && <span>Page {citation.page}</span>}
                    {citation.score != null && <span className="tabular">Score {formatScore(citation.score)}</span>}
                    <span>Source [{citation.n}]</span>
                  </Dialog.Description>
                </div>
                <Dialog.Close asChild>
                  <Button variant="ghost" size="icon" aria-label="Close Excerpt" className="-mt-2 -mr-2">
                    <X aria-hidden />
                  </Button>
                </Dialog.Close>
              </div>
              <p className="mt-4 max-h-[50vh] overflow-auto rounded-md bg-sunken p-3 text-sm leading-relaxed whitespace-pre-wrap">
                {citation.snippet}
              </p>
            </>
          )}
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}

/** Sources shown beside the conversation on large screens (and inline under answers on small ones). */
export function SourcesPanel({ citations, abstained }: { citations: Citation[]; abstained: boolean }) {
  const [open, setOpen] = useState<Citation | null>(null);
  return (
    <aside aria-label="Sources" className="flex min-h-0 flex-col rounded-xl border border-border bg-surface p-4 shadow-e1">
      <h2 className="text-sm font-semibold">Sources</h2>
      {citations.length === 0 ? (
        <p className="mt-2 text-sm text-muted">
          {abstained
            ? "No manual passage supported the last answer, so nothing is cited."
            : "Document cards appear here when an answer uses the manuals. Select one to read the excerpt."}
        </p>
      ) : (
        <ul className="mt-3 min-h-0 space-y-2 overflow-auto overscroll-contain">
          {citations.map((c) => (
            <li key={`${c.n}-${c.chunk_id}`} className="anim-fade">
              <CitationCard c={c} onOpen={setOpen} />
            </li>
          ))}
        </ul>
      )}
      <SnippetDialog citation={open} onClose={() => setOpen(null)} />
    </aside>
  );
}

export function InlineSources({ citations }: { citations: Citation[] }) {
  const [open, setOpen] = useState<Citation | null>(null);
  if (!citations.length) return null;
  return (
    <ul className="mt-3 space-y-2 lg:hidden" aria-label="Sources">
      {citations.map((c) => (
        <li key={`${c.n}-${c.chunk_id}`}>
          <CitationCard c={c} onOpen={setOpen} />
        </li>
      ))}
      <SnippetDialog citation={open} onClose={() => setOpen(null)} />
    </ul>
  );
}
