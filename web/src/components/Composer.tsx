import { useRef, useState } from "react";
import { SendHorizontal } from "lucide-react";
import { Button } from "@/components/ui/button";

const MAX = 4000;

export function Composer({ onSend, busy, placeholder }: { onSend: (text: string) => void; busy: boolean; placeholder: string }) {
  const [text, setText] = useState("");
  const [hint, setHint] = useState<string | null>(null);
  const ref = useRef<HTMLTextAreaElement>(null);

  const submit = () => {
    const t = text.trim();
    if (!t) return setHint("Type a question first.");
    if (t.length > MAX) return setHint(`Please keep it under ${MAX.toLocaleString("en-US")} characters.`);
    setHint(null);
    setText("");
    onSend(t);
    ref.current?.focus();
  };

  return (
    <form
      className="pad-safe mx-auto w-full max-w-3xl pt-2"
      onSubmit={(e) => {
        e.preventDefault();
        if (!busy) submit();
      }}
    >
      <div className="flex items-end gap-2 rounded-xl border border-border-strong bg-surface p-2 shadow-e1 focus-within:border-action focus-within:ring-4 focus-within:ring-[var(--ring)]">
        <label htmlFor="composer" className="sr-only">
          Your Message
        </label>
        <textarea
          id="composer"
          ref={ref}
          value={text}
          rows={1}
          placeholder={placeholder}
          onChange={(e) => {
            setText(e.target.value);
            if (hint) setHint(null);
          }}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault();
              if (!busy) submit();
            }
          }}
          aria-invalid={hint ? true : undefined}
          aria-describedby={hint ? "composer-hint" : undefined}
          className="max-h-40 min-h-9 flex-1 resize-none bg-transparent px-2 py-1.5 text-sm outline-none placeholder:text-subtle [field-sizing:content]"
        />
        <Button type="submit" variant="primary" size="icon" disabled={busy} aria-label="Send Message" className="size-10">
          <SendHorizontal aria-hidden />
        </Button>
      </div>
      <p id="composer-hint" role={hint ? "alert" : undefined} className="mt-1 min-h-4 px-1 text-xs text-danger">
        {hint}
      </p>
    </form>
  );
}
