import { describe, expect, it } from "vitest";
import { parseSse } from "./api";
import { encodeWav } from "./wav";

describe("parseSse", () => {
  it("parses complete events and keeps the partial tail", () => {
    const { events, rest } = parseSse('event: delta\ndata: {"text":"Hi"}\n\nevent: done\ndata: {"te');
    expect(events).toEqual([{ event: "delta", data: { text: "Hi" } }]);
    expect(rest).toBe('event: done\ndata: {"te');
  });
  it("ignores keep-alive comments", () => {
    expect(parseSse(": ping\n\n").events).toEqual([]);
  });
});

describe("encodeWav", () => {
  it("writes a 16 kHz mono PCM16 header", async () => {
    const blob = encodeWav(new Float32Array([0, 0.5, -0.5, 1]));
    const view = new DataView(await blob.arrayBuffer());
    expect(String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3))).toBe("RIFF");
    expect(view.getUint16(22, true)).toBe(1);
    expect(view.getUint32(24, true)).toBe(16000);
    expect(view.getUint16(34, true)).toBe(16);
    expect(view.getUint32(40, true)).toBe(8);
    expect(blob.size).toBe(44 + 8);
  });
});
