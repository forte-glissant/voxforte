import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";

const HEALTH = (modes: Record<string, boolean>) => ({
  status: "ok", database: true, index: { ready: true, documents: 10, chunks: 3651 }, modes,
});

function sse(events: [string, unknown][]): Response {
  const body = events.map(([e, d]) => `event: ${e}\ndata: ${JSON.stringify(d)}\n\n`).join("");
  return new Response(body, { status: 200, headers: { "content-type": "text/event-stream" } });
}

const json = (b: unknown, status = 200) => new Response(JSON.stringify(b), { status, headers: { "content-type": "application/json" } });

let routes: Record<string, (init?: RequestInit) => Response>;

beforeEach(() => {
  window.location.hash = "";
  routes = { "/health": () => json(HEALTH({ chat: true, rag: true, speech: true })), "/api/modes": () => json({}) };
  vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
    const h = routes[String(url).split("?")[0]];
    if (!h) throw new Error("unexpected fetch " + url);
    return h(init);
  }));
});
afterEach(() => vi.unstubAllGlobals());

describe("mode selector", () => {
  it("marks modes that /health reports as unavailable and disables them", async () => {
    routes["/health"] = () => json(HEALTH({ chat: true, rag: false, speech: true }));
    render(<App />);
    const rag = await screen.findByRole("tab", { name: /RAG/ });
    await waitFor(() => expect(rag).toBeDisabled());
    expect(rag).toHaveTextContent("Unavailable");
    expect(screen.getByRole("tab", { name: /Chat/ })).toBeEnabled();
  });

  it("shows a banner when the server cannot be reached", async () => {
    routes["/health"] = () => { throw new Error("down"); };
    render(<App />);
    expect(await screen.findByText(/Cannot reach the VoxForte server/)).toBeInTheDocument();
  });
});

describe("chat", () => {
  const done = {
    text: "Hold the reset button for 5 seconds [1].", abstained: false,
    citations: [{ n: 1, filename: "aleda-k5.pdf", page: 12, chunk_id: 7, snippet: "Press and hold RESET for five seconds." }],
    intermediate: {
      raw_response: { model: "claude-haiku-5-5", stop_reason: "end_turn" },
      chunks: [{ chunk_id: 7, file_name: "aleda-k5.pdf", page: 12, content: "Press and hold RESET", score: 0.03, similarity: 0.81, text_score: 0.4 }],
      timings_ms: { embed_ms: 120, search_ms: 15, llm_ms: 900, total_ms: 1040 },
    },
  };

  it("streams an answer, shows a source card with its score, and opens the excerpt", async () => {
    routes["/api/chat"] = () => sse([["state", { state: "thinking" }], ["delta", { text: "Hold the reset " }], ["delta", { text: "button for 5 seconds [1]." }], ["done", done]]);
    const user = userEvent.setup();
    render(<App />);
    await user.type(await screen.findByLabelText("Your Message"), "How do I reset it?{Enter}");
    expect(await screen.findByText(/Hold the reset button for 5 seconds/)).toBeInTheDocument();
    const cards = await screen.findAllByRole("button", { name: /aleda-k5\.pdf/ });
    expect(cards[0]).toHaveTextContent("Score 0.81");
    await user.click(cards[0]);
    expect(await screen.findByRole("dialog")).toHaveTextContent("Press and hold RESET for five seconds.");
  });

  it("offers Pipeline Details with the raw LLM response and timings", async () => {
    routes["/api/chat"] = () => sse([["done", done]]);
    const user = userEvent.setup();
    render(<App />);
    await user.type(await screen.findByLabelText("Your Message"), "reset?{Enter}");
    await user.click(await screen.findByRole("button", { name: "Pipeline Details" }));
    expect(await screen.findByText("Raw LLM Response")).toBeInTheDocument();
    expect(screen.getByText(/end_turn/)).toBeInTheDocument();
    expect(screen.getByText("1.04 s")).toBeInTheDocument();
  });

  it("shows a friendly message, never a stack trace, when the stream reports an error", async () => {
    routes["/api/chat"] = () => sse([["error", { message: "panicked at src/x.rs:10", code: "rate_limited", retry: true }]]);
    const user = userEvent.setup();
    render(<App />);
    await user.type(await screen.findByLabelText("Your Message"), "hello{Enter}");
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent(/too quickly/);
    expect(alert).not.toHaveTextContent(/panicked/);
    expect(screen.getByRole("button", { name: "Try Again" })).toBeInTheDocument();
  });

  it("rejects an empty message without calling the API", async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.click(await screen.findByRole("button", { name: "Send Message" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Type a question first.");
    expect(vi.mocked(fetch).mock.calls.some(([u]) => String(u).startsWith("/api/chat"))).toBe(false);
  });

  it("reset asks for confirmation, then clears the conversation and calls /api/chat/reset", async () => {
    routes["/api/chat"] = () => sse([["done", { ...done, text: "Done." }]]);
    routes["/api/chat/reset"] = () => json({ ok: true });
    const user = userEvent.setup();
    render(<App />);
    await user.type(await screen.findByLabelText("Your Message"), "hi{Enter}");
    await screen.findByText("Done.");
    await user.click(screen.getByRole("button", { name: "Reset Conversation" }));
    await user.click(await screen.findByRole("button", { name: "Reset Conversation", hidden: false }).then(() => screen.getAllByRole("button", { name: "Reset Conversation" }).at(-1)!));
    await waitFor(() => expect(screen.queryByText("Done.")).not.toBeInTheDocument());
    expect(vi.mocked(fetch).mock.calls.some(([u]) => String(u) === "/api/chat/reset")).toBe(true);
  });
});

describe("rag", () => {
  it("posts only the question and shows chunk scores in Pipeline Details", async () => {
    routes["/api/rag"] = (init) => {
      expect(JSON.parse(String(init?.body))).toEqual({ question: "What is DMX?" });
      return json({
        answer: "DMX is a lighting control protocol [1].", abstained: false,
        citations: [{ n: 1, filename: "k10.pdf", page: 3, chunk_id: 9, snippet: "DMX512 is..." }],
        intermediate: { chunks: [{ n: 1, chunk_id: 9, filename: "k10.pdf", page: 3, vector_score: 0.77, text_score: 0.2, rrf: 0.033, content: "DMX512 is..." }], timings_ms: { embed: 100, retrieval: 20, llm: 800, total: 920 }, model: "m" },
      });
    };
    const user = userEvent.setup();
    render(<App />);
    await user.click(await screen.findByRole("tab", { name: /RAG/ }));
    await user.type(screen.getByLabelText("Your Message"), "What is DMX?{Enter}");
    await user.click(await screen.findByRole("button", { name: "Pipeline Details" }));
    expect(await screen.findByText("Vector 0.77")).toBeInTheDocument();
  });
});

describe("speech", () => {
  it("announces the orb state through an aria-live region and keeps an upload fallback", async () => {
    window.location.hash = "#speech";
    render(<App />);
    expect(await screen.findByRole("button", { name: "Upload Audio File" })).toBeEnabled();
    const live = screen.getAllByRole("status").find((n) => n.getAttribute("aria-live") === "polite");
    expect(live).toHaveTextContent(/Ready/);
  });
});
