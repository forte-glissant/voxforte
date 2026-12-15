import { cn } from "@/lib/utils";

const tones = {
  neutral: "bg-sunken text-muted",
  info: "bg-action-subtle text-action-hover",
  success: "bg-success-subtle text-success",
  warning: "bg-warning-subtle text-warning",
  danger: "bg-danger-subtle text-danger",
} as const;

export function Badge({ tone = "neutral", className, ...p }: React.HTMLAttributes<HTMLSpanElement> & { tone?: keyof typeof tones }) {
  return <span className={cn("inline-flex h-5 items-center gap-1 rounded-full px-2 text-xs font-medium tabular", tones[tone], className)} {...p} />;
}
