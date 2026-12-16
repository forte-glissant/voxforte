import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { Markdown } from "@/components/Markdown";

describe("Markdown", () => {
  it("renders bold text and lists instead of raw asterisks", () => {
    const { container } = render(<Markdown text={"1. Press **F**\n2. Confirm"} />);
    expect(container.querySelector("strong")?.textContent).toBe("F");
    expect(container.querySelectorAll("ol li")).toHaveLength(2);
    expect(container.textContent).not.toContain("**");
  });

  it("never renders links, images or raw HTML", () => {
    const { container } = render(<Markdown text={"[click](http://x.test) ![i](http://x.test/a.png) <img src=x>"} />);
    expect(container.querySelector("a, img")).toBeNull();
    expect(screen.getByText(/click/)).toBeInTheDocument();
  });
});
