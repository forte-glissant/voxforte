import { Accordion } from "radix-ui";
import { ChevronDown } from "lucide-react";
import type { Pipeline } from "@/lib/api";
import { formatMs, formatScore } from "@/lib/utils";
import { Badge } from "@/components/ui/badge";

function Block({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="space-y-1.5">
      <h4 className="text-xs font-semibold text-foreground">{title}</h4>
      {children}
    </section>
  );
}

const pre = "max-h-64 overflow-auto rounded-md bg-sunken p-3 font-mono text-xs leading-relaxed whitespace-pre-wrap break-words text-foreground";

export function PipelineDetails({ pipeline }: { pipeline: Pipeline }) {
  const timings = Object.entries(pipeline.timings);
  return (
    <Accordion.Root type="single" collapsible className="mt-3 rounded-md border border-border bg-surface">
      <Accordion.Item value="pipeline">
        <Accordion.Header>
          <Accordion.Trigger className="press group flex min-h-11 w-full items-center justify-between gap-2 rounded-md px-3 text-left text-xs font-medium text-muted hover:text-foreground">
            Pipeline Details
            <ChevronDown className="size-4 transition-transform duration-200 group-data-[state=open]:rotate-180" aria-hidden />
          </Accordion.Trigger>
        </Accordion.Header>
        <Accordion.Content className="acc-content space-y-4 border-t border-border p-3">
          {pipeline.kind === "speech" && (
            <>
              <Block title="Transcript">
                <p className={pre}>{pipeline.transcript || "No speech was recognised."}</p>
              </Block>
              <Block title="Reply Text">
                <p className={pre}>{pipeline.replyText || "–"}</p>
              </Block>
            </>
          )}

          {pipeline.chunks.length > 0 && (
            <Block title={`Retrieved Chunks (${pipeline.chunks.length})`}>
              <ol className="space-y-2">
                {pipeline.chunks.map((c, i) => (
                  <li key={`${c.chunk_id}-${i}`} className="rounded-md border border-border p-2.5">
                    <div className="flex flex-wrap items-center gap-1.5 text-xs">
                      <span className="font-medium text-foreground">
                        [{c.n ?? i + 1}] {c.filename}
                      </span>
                      {c.page != null && <span className="text-muted">p. {c.page}</span>}
                      <Badge tone="info">Vector {formatScore(c.vector_score)}</Badge>
                      {c.text_score != null && <Badge>Text {formatScore(c.text_score)}</Badge>}
                      {c.rrf != null && <Badge>RRF {c.rrf.toFixed(3)}</Badge>}
                    </div>
                    <p className="mt-1.5 line-clamp-4 text-xs text-muted">{c.content}</p>
                  </li>
                ))}
              </ol>
            </Block>
          )}

          {pipeline.kind === "chat" && pipeline.rawLlm != null && (
            <Block title="Raw LLM Response">
              <pre className={pre}>{JSON.stringify(pipeline.rawLlm, null, 2)}</pre>
            </Block>
          )}
          {pipeline.kind === "rag" && pipeline.model && (
            <Block title="Model">
              <p className="text-xs text-muted">{pipeline.model}</p>
            </Block>
          )}

          {timings.length > 0 && (
            <Block title="Timings">
              <dl className="grid grid-cols-[repeat(auto-fill,minmax(7.5rem,1fr))] gap-2">
                {timings.map(([k, v]) => (
                  <div key={k} className="rounded-md bg-sunken px-2.5 py-1.5">
                    <dt className="text-xs text-muted capitalize">{k.replace(/_/g, " ")}</dt>
                    <dd className="text-sm font-medium tabular">{formatMs(v)}</dd>
                  </div>
                ))}
              </dl>
            </Block>
          )}
        </Accordion.Content>
      </Accordion.Item>
    </Accordion.Root>
  );
}
