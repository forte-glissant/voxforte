import "@testing-library/jest-dom/vitest";

Element.prototype.scrollIntoView = () => {};
window.matchMedia ??= ((q: string) => ({
  matches: false, media: q, addEventListener() {}, removeEventListener() {}, addListener() {}, removeListener() {}, onchange: null, dispatchEvent: () => false,
})) as unknown as typeof window.matchMedia;
