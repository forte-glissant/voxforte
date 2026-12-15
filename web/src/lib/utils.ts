import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export function formatMs(ms: number | undefined | null): string {
  if (ms == null || Number.isNaN(ms)) return "–";
  return ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${Math.round(ms)} ms`;
}

export function formatScore(score: number | undefined | null): string {
  return score == null || Number.isNaN(score) ? "–" : score.toFixed(2);
}

export function newSessionId(): string {
  const bytes = crypto.getRandomValues(new Uint8Array(12));
  return "s_" + Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}
