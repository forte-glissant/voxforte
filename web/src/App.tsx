import { useCallback, useEffect, useMemo, useState } from "react";
import { fetchHealth, fetchModeReasons, resetChat, type Health, type ModeId } from "@/lib/api";
import { newSessionId } from "@/lib/utils";
import { Header } from "@/components/Header";
import type { Turn } from "@/components/Messages";
import { SpeechMode } from "@/components/SpeechMode";
import { TextMode } from "@/components/TextMode";

type Turns = Record<ModeId, Turn[]>;
const EMPTY: Turns = { chat: [], rag: [], speech: [] };
const modeFromHash = (): ModeId => {
  const h = window.location.hash.slice(1);
  return h === "rag" || h === "speech" ? h : "chat";
};

export default function App() {
  const [mode, setMode] = useState<ModeId>(modeFromHash);
  const [health, setHealth] = useState<Health | null>(null);
  const [checked, setChecked] = useState(false);
  const [reasons, setReasons] = useState<Partial<Record<ModeId, string>>>({});
  const [turns, setAll] = useState<Turns>(EMPTY);
  const [sessionId, setSessionId] = useState(newSessionId);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    const ctl = new AbortController();
    const poll = async () => {
      const h = await fetchHealth(ctl.signal);
      setHealth(h);
      setChecked(true);
      if (h && Object.values(h.modes).some((v) => !v)) setReasons(await fetchModeReasons());
    };
    void poll();
    const t = setInterval(() => void poll(), 30000);
    return () => {
      ctl.abort();
      clearInterval(t);
    };
  }, []);

  useEffect(() => {
    history.replaceState(null, "", `#${mode}`);
  }, [mode]);

  // If the active mode becomes unavailable, move to the first available one.
  useEffect(() => {
    if (health && !health.modes[mode]) {
      const next = (["chat", "rag", "speech"] as ModeId[]).find((m) => health.modes[m]);
      if (next) setMode(next);
    }
  }, [health, mode]);

  const setTurnsFor = useCallback(
    (m: ModeId) => (f: (t: Turn[]) => Turn[]) => setAll((all) => ({ ...all, [m]: f(all[m]) })),
    [],
  );
  const setChat = useMemo(() => setTurnsFor("chat"), [setTurnsFor]);
  const setRag = useMemo(() => setTurnsFor("rag"), [setTurnsFor]);
  const setSpeech = useMemo(() => setTurnsFor("speech"), [setTurnsFor]);

  const reset = useCallback(() => {
    void resetChat(sessionId);
    setSessionId(newSessionId());
    setAll(EMPTY);
  }, [sessionId]);

  const latest = (m: ModeId) => [...turns[m]].reverse().find((t) => t.answer)?.answer;
  const down = checked && health === null;
  const unavailableReason = checked && health && !health.modes[mode] ? reasons[mode] : undefined;

  return (
    <div className="flex h-dvh flex-col">
      <Header
        mode={mode}
        onMode={setMode}
        health={health}
        checked={checked}
        onReset={reset}
        canReset={!busy && (turns.chat.length + turns.rag.length + turns.speech.length > 0)}
      />
      {(down || unavailableReason || (health && !health.database)) && (
        <div role="status" className="border-b border-border bg-warning-subtle px-4 py-2 text-center text-sm text-warning">
          {down
            ? "Cannot reach the VoxForte server. Retrying automatically."
            : unavailableReason
              ? `This mode is unavailable. ${unavailableReason}`
              : "The database is not reachable, so some modes are unavailable."}
        </div>
      )}
      <main className="mx-auto flex min-h-0 w-full max-w-[1280px] flex-1 flex-col px-4 pt-2" id="main">
        {mode === "chat" && <TextMode mode="chat" turns={turns.chat} setTurns={setChat} sessionId={sessionId} busy={busy} setBusy={setBusy} latest={latest("chat")} />}
        {mode === "rag" && <TextMode mode="rag" turns={turns.rag} setTurns={setRag} sessionId={sessionId} busy={busy} setBusy={setBusy} latest={latest("rag")} />}
        {mode === "speech" && <SpeechMode turns={turns.speech} setTurns={setSpeech} sessionId={sessionId} busy={busy} setBusy={setBusy} latest={latest("speech")} />}
      </main>
    </div>
  );
}
