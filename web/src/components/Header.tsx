import { AlertDialog, Tabs } from "radix-ui";
import { MessageSquare, BookOpen, AudioLines, RotateCcw } from "lucide-react";
import type { ModeId, Health } from "@/lib/api";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

const MODES: { id: ModeId; label: string; Icon: typeof MessageSquare }[] = [
  { id: "chat", label: "Chat", Icon: MessageSquare },
  { id: "rag", label: "RAG", Icon: BookOpen },
  { id: "speech", label: "Speech", Icon: AudioLines },
];

interface Props {
  mode: ModeId;
  onMode: (m: ModeId) => void;
  health: Health | null;
  checked: boolean;
  onReset: () => void;
  canReset: boolean;
}

export function Header({ mode, onMode, health, checked, onReset, canReset }: Props) {
  const available = (m: ModeId) => (health ? health.modes[m] : false);
  return (
    <header className="sticky top-0 z-30 border-b border-border bg-surface/95 backdrop-blur-sm">
      <div className="mx-auto flex h-16 max-w-[1280px] items-center gap-3 px-4">
        <a href="/" className="flex items-center gap-2 rounded-md" aria-label="VoxForte home">
          <img src="/finns.png" alt="" width={28} height={28} className="size-7" />
          <span className="hidden text-base font-semibold tracking-tight sm:inline">VoxForte</span>
        </a>

        <Tabs.Root value={mode} onValueChange={(v) => onMode(v as ModeId)} className="mx-auto min-w-0">
          <Tabs.List aria-label="Mode" className="flex gap-1 rounded-lg bg-sunken p-1">
            {MODES.map(({ id, label, Icon }) => {
              const off = checked && !available(id);
              return (
                <Tabs.Trigger
                  key={id}
                  value={id}
                  disabled={off}
                  className={cn(
                    "press flex h-9 min-w-11 items-center gap-1.5 rounded-md px-2.5 text-sm sm:px-3 font-medium text-muted hover:text-foreground",
                    "data-[state=active]:bg-surface data-[state=active]:text-foreground data-[state=active]:shadow-e1",
                    "disabled:cursor-not-allowed disabled:text-subtle disabled:hover:text-subtle",
                  )}
                >
                  <Icon className="size-4" aria-hidden />
                  <span>{label}</span>
                  {off && <span className="text-[11px] font-normal">Unavailable</span>}
                </Tabs.Trigger>
              );
            })}
          </Tabs.List>
        </Tabs.Root>

        <AlertDialog.Root>
          <AlertDialog.Trigger asChild>
            <Button variant="ghost" disabled={!canReset} aria-label="Reset Conversation">
              <RotateCcw aria-hidden />
              <span className="hidden sm:inline">Reset</span>
            </Button>
          </AlertDialog.Trigger>
          <AlertDialog.Portal>
            <AlertDialog.Overlay className="dlg-overlay fixed inset-0 z-40 bg-foreground/45" />
            <AlertDialog.Content className="dlg-content fixed top-1/2 left-1/2 z-50 w-[min(26rem,calc(100vw-2rem))] -translate-x-1/2 -translate-y-1/2 rounded-xl bg-surface p-5 shadow-e2">
              <AlertDialog.Title className="text-base font-semibold">Reset This Conversation?</AlertDialog.Title>
              <AlertDialog.Description className="mt-1.5 text-sm text-muted">
                The messages and the assistant's memory of this session will be cleared. This cannot be undone.
              </AlertDialog.Description>
              <div className="mt-5 flex justify-end gap-2">
                <AlertDialog.Cancel asChild>
                  <Button>Keep Conversation</Button>
                </AlertDialog.Cancel>
                <AlertDialog.Action asChild>
                  <Button variant="primary" onClick={onReset}>
                    Reset Conversation
                  </Button>
                </AlertDialog.Action>
              </div>
            </AlertDialog.Content>
          </AlertDialog.Portal>
        </AlertDialog.Root>
      </div>
    </header>
  );
}
