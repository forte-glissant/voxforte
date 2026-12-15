import { Button } from "@/components/ui/button";

export function EmptyState({ title, body, suggestions, onPick }: { title: string; body: string; suggestions: string[]; onPick: (q: string) => void }) {
  return (
    <div className="mx-auto flex h-full max-w-xl flex-col items-center justify-center gap-4 px-4 py-10 text-center">
      <h2 className="text-xl font-semibold">{title}</h2>
      <p className="text-sm text-muted">{body}</p>
      <ul className="flex w-full flex-col gap-2">
        {suggestions.map((s) => (
          <li key={s}>
            <Button className="h-auto min-h-11 w-full justify-start py-2 text-left whitespace-normal" onClick={() => onPick(s)}>
              {s}
            </Button>
          </li>
        ))}
      </ul>
    </div>
  );
}
