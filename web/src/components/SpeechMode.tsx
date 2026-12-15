import { useCallback, useRef, useState } from "react";
import { Square, Upload, Volume2 } from "lucide-react";
import { sendSpeech, ApiError, type Answer } from "@/lib/api";
import { AudioConvertError, toWav16kMono } from "@/lib/wav";
import { useRecorder, usePlayer } from "@/hooks/useVoice";
import { VoiceOrb, type VoiceState } from "@/components/Orb";
import { MessageList, type Turn } from "@/components/Messages";
import { SourcesPanel } from "@/components/Sources";
import { Button } from "@/components/ui/button";

interface Props {
  turns: Turn[];
  setTurns: (f: (t: Turn[]) => Turn[]) => void;
  sessionId: string;
  busy: boolean;
  setBusy: (b: boolean) => void;
  latest: Answer | undefined;
}

let seq = 0;
const uid = () => `s${Date.now().toString(36)}${seq++}`;

export function SpeechMode({ turns, setTurns, sessionId, busy, setBusy, latest }: Props) {
  const rec = useRecorder();
  const player = usePlayer();
  const [state, setState] = useState<VoiceState>("idle");
  const [error, setError] = useState<string | null>(null);
  const [lastAudio, setLastAudio] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const abort = useRef<AbortController | null>(null);

  const submit = useCallback(
    async (wav: Blob) => {
      setState("thinking");
      setBusy(true);
      abort.current = new AbortController();
      try {
        const r = await sendSpeech(sessionId, wav, abort.current.signal);
        if (r.status === "retry") {
          setTurns((t) => [
            ...t,
            { id: uid(), role: "assistant", text: r.message ?? "I could not hear that clearly. Please try again.", note: r.transcript ? undefined : undefined, answer: r.answer },
          ]);
          setState("idle");
          return;
        }
        const reply: Turn = { id: uid(), role: "assistant", text: r.replyText, answer: r.answer };
        setTurns((t) => [...t, { id: uid(), role: "user", text: r.transcript || "(no transcript)" }, reply]);
        if (r.audioBase64) {
          setLastAudio(r.audioBase64);
          setState("speaking");
          await player.play(r.audioBase64).catch(() => setError("The reply could not be played. Use Play Reply to try again."));
        }
        setState("idle");
      } catch (e) {
        if ((e as Error).name === "AbortError") return setState("idle");
        setError(e instanceof ApiError ? e.message : "Something went wrong. Please try again.");
        setState("error");
      } finally {
        setBusy(false);
      }
    },
    [sessionId, setBusy, setTurns, player],
  );

  const toggle = useCallback(async () => {
    setError(null);
    if (state === "speaking") {
      player.stop();
      return setState("idle");
    }
    if (state === "thinking") {
      abort.current?.abort();
      return;
    }
    if (state === "listening") {
      try {
        const r = await rec.stop();
        if (!r) {
          setError("No audio was captured. Please try again.");
          return setState("error");
        }
        await submit(r.blob);
      } catch (e) {
        setError(e instanceof AudioConvertError ? e.message : "We could not process that recording. Please try again.");
        setState("error");
      }
      return;
    }
    try {
      await rec.start();
      setState("listening");
    } catch (e) {
      setError(e instanceof Error ? e.message : "We could not start recording.");
      setState("error");
    }
  }, [state, rec, player, submit]);

  const upload = async (file: File | undefined) => {
    if (!file) return;
    setError(null);
    try {
      const { blob } = await toWav16kMono(await file.arrayBuffer());
      await submit(blob);
    } catch (e) {
      setError(e instanceof AudioConvertError ? e.message : "We could not read that audio file.");
      setState("error");
    }
    if (fileRef.current) fileRef.current.value = "";
  };

  const secs = Math.floor(rec.elapsed);
  return (
    <div className="grid min-h-0 flex-1 gap-4 lg:grid-cols-[minmax(0,1fr)_340px]">
      <section className="flex min-h-0 flex-col" aria-label="Speech">
        <div className="flex flex-col items-center gap-3 border-b border-border pt-4 pb-5">
          <VoiceOrb state={state} inputLevel={rec.level} outputLevel={player.level} onToggle={() => void toggle()} />
          <p className="min-h-5 text-xs text-muted tabular" aria-hidden={state !== "listening"}>
            {state === "listening" ? `Recording ${String(Math.floor(secs / 60)).padStart(1, "0")}:${String(secs % 60).padStart(2, "0")} of 0:30` : "Tap the orb to start, tap again to send."}
          </p>
          {error && (
            <p role="alert" className="max-w-md rounded-md bg-danger-subtle px-3 py-2 text-center text-sm text-danger">
              {error}
            </p>
          )}
          <div className="flex flex-wrap justify-center gap-2">
            {state === "listening" && (
              <Button variant="primary" onClick={() => void toggle()}>
                <Square aria-hidden /> Stop And Send
              </Button>
            )}
            <input ref={fileRef} type="file" accept="audio/*" className="sr-only" tabIndex={-1} aria-hidden onChange={(e) => void upload(e.target.files?.[0])} />
            <Button disabled={busy || state === "listening"} onClick={() => fileRef.current?.click()}>
              <Upload aria-hidden /> Upload Audio File
            </Button>
            {lastAudio && state === "idle" && (
              <Button
                onClick={() => {
                  setState("speaking");
                  void player.play(lastAudio).finally(() => setState("idle"));
                }}
              >
                <Volume2 aria-hidden /> Play Reply
              </Button>
            )}
          </div>
        </div>
        <MessageList
          turns={turns}
          empty={
            <p className="mx-auto mt-10 max-w-md px-4 text-center text-sm text-muted">
              Ask a question out loud. The transcript, the reply and every pipeline stage appear here. Recordings are limited to 30 seconds.
            </p>
          }
        />
      </section>
      <div className="hidden min-h-0 lg:flex lg:flex-col">
        <SourcesPanel citations={latest?.citations ?? []} abstained={latest?.abstained ?? false} />
      </div>
    </div>
  );
}
