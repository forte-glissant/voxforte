/** Browser-side conversion to WAV PCM 16-bit, 16 kHz, mono (the only format /api/speech accepts). */

export const TARGET_RATE = 16000;
export const MAX_SECONDS = 30;
export const MIN_SECONDS = 0.3;

export class AudioConvertError extends Error {}

/** Encode mono float samples as a 16-bit PCM WAV. */
export function encodeWav(samples: Float32Array, sampleRate = TARGET_RATE): Blob {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const write = (offset: number, text: string) => {
    for (let i = 0; i < text.length; i++) view.setUint8(offset + i, text.charCodeAt(i));
  };
  write(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  write(8, "WAVE");
  write(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  write(36, "data");
  view.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([buffer], { type: "audio/wav" });
}

/** Decode any browser-supported audio and resample/downmix it to 16 kHz mono with an OfflineAudioContext. */
export async function toWav16kMono(data: ArrayBuffer): Promise<{ blob: Blob; seconds: number }> {
  const Ctx: typeof AudioContext | undefined =
    window.AudioContext ?? (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
  if (!Ctx) throw new AudioConvertError("This browser cannot process audio. Please try a recent Chrome, Edge, Firefox or Safari.");

  const ctx = new Ctx();
  let decoded: AudioBuffer;
  try {
    decoded = await ctx.decodeAudioData(data.slice(0));
  } catch {
    throw new AudioConvertError("We could not read that audio. Please try another file or record again.");
  } finally {
    void ctx.close();
  }

  if (decoded.duration < MIN_SECONDS) throw new AudioConvertError("That recording is too short. Please speak a little longer.");
  if (decoded.duration > MAX_SECONDS) throw new AudioConvertError("That audio is longer than 30 seconds. Please use a shorter clip.");

  const frames = Math.max(1, Math.ceil(decoded.duration * TARGET_RATE));
  const offline = new OfflineAudioContext(1, frames, TARGET_RATE);
  const source = offline.createBufferSource();
  source.buffer = decoded;
  source.connect(offline.destination); // mono destination downmixes multi-channel input
  source.start();
  const rendered = await offline.startRendering();
  return { blob: encodeWav(rendered.getChannelData(0)), seconds: decoded.duration };
}
