import { useEffect, useMemo, useRef } from "react";
import { Orb as OrbUi, defineOrbTheme, type OrbAdapter, type OrbSignal, type OrbSignalListener } from "orb-ui";
import { AudioLines, Loader2, Mic, Volume2, TriangleAlert } from "lucide-react";
import { hasWebGL, useReducedMotion } from "@/hooks/useEnvironment";
import { cn } from "@/lib/utils";

export type VoiceState = "idle" | "listening" | "thinking" | "speaking" | "error";

const LABEL: Record<VoiceState, string> = {
  idle: "Ready. Tap to start recording.",
  listening: "Listening. Tap to stop.",
  thinking: "Thinking",
  speaking: "Speaking. Tap to stop.",
  error: "Something went wrong",
};
// Orb colours come from the Glissant blue scale (one hue); state is also carried by motion and text.
const THEME = defineOrbTheme({
  name: "circle",
  preset: "calm",
  appearance: {
    colors: { idle: "#7AB4FD", connecting: "#5596FC", listening: "#2563EB", thinking: "#1951FC", speaking: "#0B2CB1", error: "#B42318" },
    listeningGlow: 0.35,
    speakingGlow: 0.35,
  },
});
const ICON = { idle: Mic, listening: AudioLines, thinking: Loader2, speaking: Volume2, error: TriangleAlert } as const;

interface Props {
  state: VoiceState;
  inputLevel: { current: number };
  outputLevel: { current: number };
  onToggle: () => void;
  disabled?: boolean;
  size?: number;
}

/**
 * Voice orb. Uses orb-ui (MIT) driven by our own adapter so the mic and reply-audio levels move it.
 * Without WebGL, or under prefers-reduced-motion, it falls back to an icon plus the state in words.
 * The state is also announced through an aria-live region either way.
 */
export function VoiceOrb({ state, inputLevel, outputLevel, onToggle, disabled, size = 168 }: Props) {
  const reduced = useReducedMotion();
  const animated = !reduced && hasWebGL();
  const listeners = useRef(new Set<OrbSignalListener>());
  const stateRef = useRef(state);
  const toggleRef = useRef(onToggle);
  stateRef.current = state;
  toggleRef.current = onToggle;

  const adapter = useMemo<OrbAdapter>(
    () => ({
      subscribe(l) {
        listeners.current.add(l);
        return () => void listeners.current.delete(l);
      },
      start: () => toggleRef.current(),
      stop: () => toggleRef.current(),
    }),
    [],
  );

  useEffect(() => {
    if (!animated) return;
    let raf = 0;
    const emit = () => {
      const s: OrbSignal = {
        state: stateRef.current === "error" ? "idle" : stateRef.current,
        inputVolume: inputLevel.current,
        outputVolume: outputLevel.current,
      };
      listeners.current.forEach((l) => l(s));
      raf = requestAnimationFrame(emit);
    };
    raf = requestAnimationFrame(emit);
    return () => cancelAnimationFrame(raf);
  }, [animated, inputLevel, outputLevel]);

  const Icon = ICON[state];
  return (
    <div className="flex flex-col items-center gap-3">
      {animated ? (
        <div style={{ width: size, height: size }} className={cn(disabled && "pointer-events-none opacity-50")}>
          <OrbUi adapter={adapter} theme={THEME} size={size} aria-label={LABEL[state]} />
        </div>
      ) : (
        <button
          type="button"
          onClick={onToggle}
          disabled={disabled}
          aria-label={LABEL[state]}
          className={cn(
            "press grid size-28 place-items-center rounded-full border border-border-strong bg-surface text-action shadow-e1 hover:bg-action-subtle disabled:opacity-50",
            state === "error" && "text-danger",
          )}
        >
          <Icon className={cn("size-9", state === "thinking" && !reduced && "animate-spin")} aria-hidden />
        </button>
      )}
      <p className="text-sm font-medium text-foreground" data-testid="orb-state">
        {state === "idle" && "Ready"}
        {state === "listening" && "Listening"}
        {state === "thinking" && "Thinking"}
        {state === "speaking" && "Speaking"}
        {state === "error" && "Needs Attention"}
      </p>
      <p role="status" aria-live="polite" className="sr-only">
        {LABEL[state]}
      </p>
    </div>
  );
}
