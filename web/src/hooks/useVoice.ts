import { useCallback, useEffect, useRef, useState } from "react";
import { toWav16kMono, AudioConvertError, MAX_SECONDS } from "@/lib/wav";

type Level = () => number;

function rms(analyser: AnalyserNode, buf: Uint8Array<ArrayBuffer>): number {
  analyser.getByteTimeDomainData(buf);
  let sum = 0;
  for (let i = 0; i < buf.length; i++) {
    const v = (buf[i] - 128) / 128;
    sum += v * v;
  }
  return Math.min(1, Math.sqrt(sum / buf.length) * 3.2);
}

export interface Recording {
  blob: Blob;
  seconds: number;
}

/** Tap-to-record microphone capture with a live input level; output is a 16 kHz mono WAV. */
export function useRecorder() {
  const [recording, setRecording] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const level = useRef(0);
  const stopRef = useRef<(() => Promise<Recording | null>) | null>(null);
  const cancelRef = useRef<(() => void) | null>(null);

  const cleanup = useRef<() => void>(() => {});

  const start = useCallback(async (): Promise<void> => {
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
      throw new AudioConvertError("This browser cannot record audio. Use Upload Audio File instead.");
    }
    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
    } catch (e) {
      const name = (e as DOMException).name;
      throw new AudioConvertError(
        name === "NotAllowedError" || name === "SecurityError"
          ? "Microphone access was blocked. Allow it in your browser settings, or use Upload Audio File."
          : "No microphone was found. Connect one, or use Upload Audio File.",
      );
    }
    const ctx = new AudioContext();
    const src = ctx.createMediaStreamSource(stream);
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 512;
    src.connect(analyser);
    const buf = new Uint8Array(analyser.fftSize) as Uint8Array<ArrayBuffer>;
    const chunks: Blob[] = [];
    const rec = new MediaRecorder(stream);
    rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    const startedAt = performance.now();
    let raf = 0;
    const tick = () => {
      level.current = rms(analyser, buf);
      const secs = (performance.now() - startedAt) / 1000;
      setElapsed(secs);
      if (secs >= MAX_SECONDS) void stopRef.current?.();
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);

    const release = () => {
      cancelAnimationFrame(raf);
      stream.getTracks().forEach((t) => t.stop());
      void ctx.close();
      level.current = 0;
      setRecording(false);
      setElapsed(0);
    };
    cleanup.current = release;

    const finished = new Promise<Blob | null>((resolve) => {
      rec.onstop = () => resolve(chunks.length ? new Blob(chunks, { type: rec.mimeType }) : null);
    });
    stopRef.current = async () => {
      stopRef.current = null;
      if (rec.state !== "inactive") rec.stop();
      const raw = await finished;
      release();
      if (!raw) return null;
      const { blob, seconds } = await toWav16kMono(await raw.arrayBuffer());
      return { blob, seconds };
    };
    cancelRef.current = () => {
      stopRef.current = null;
      rec.onstop = null;
      if (rec.state !== "inactive") rec.stop();
      release();
    };
    rec.start();
    setRecording(true);
  }, []);

  const stop = useCallback(() => stopRef.current?.() ?? Promise.resolve(null), []);
  const cancel = useCallback(() => cancelRef.current?.(), []);
  useEffect(() => () => cleanup.current(), []);
  return { recording, elapsed, level: level as { current: number }, start, stop, cancel };
}

/** Plays a base64 WAV through an analyser so the orb can react to the reply audio. */
export function usePlayer() {
  const level = useRef(0);
  const [playing, setPlaying] = useState(false);
  const stopRef = useRef<(() => void) | null>(null);

  const stop = useCallback(() => stopRef.current?.(), []);

  const play = useCallback(async (base64: string): Promise<void> => {
    stopRef.current?.();
    const bytes = Uint8Array.from(atob(base64), (c) => c.charCodeAt(0));
    const ctx = new AudioContext();
    const buffer = await ctx.decodeAudioData(bytes.buffer);
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 512;
    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(analyser);
    analyser.connect(ctx.destination);
    const buf = new Uint8Array(analyser.fftSize) as Uint8Array<ArrayBuffer>;
    let raf = 0;
    await new Promise<void>((resolve) => {
      const end = () => {
        cancelAnimationFrame(raf);
        level.current = 0;
        setPlaying(false);
        stopRef.current = null;
        void ctx.close();
        resolve();
      };
      stopRef.current = () => {
        source.onended = null;
        try {
          source.stop();
        } catch {
          /* already stopped */
        }
        end();
      };
      source.onended = end;
      const tick = () => {
        level.current = rms(analyser, buf);
        raf = requestAnimationFrame(tick);
      };
      setPlaying(true);
      void ctx.resume().then(() => {
        source.start();
        raf = requestAnimationFrame(tick);
      });
    });
  }, []);

  useEffect(() => () => stopRef.current?.(), []);
  return { playing, level: level as { current: number }, play, stop };
}

export type { Level };
