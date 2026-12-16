import ReactMarkdown from "react-markdown";

/**
 * Renders the model's answer. Only text formatting is allowed: no links, images or raw HTML, so text coming
 * from a manual or a prompt can never make the page load or open anything.
 */
const ALLOWED = ["p", "strong", "em", "ul", "ol", "li", "code", "pre", "br", "h1", "h2", "h3", "h4", "blockquote"];

export function Markdown({ text }: { text: string }) {
  return (
    <div className="space-y-2 [&_h1]:font-semibold [&_h2]:font-semibold [&_h3]:font-semibold [&_h4]:font-semibold [&_ol]:list-decimal [&_ol]:pl-5 [&_ul]:list-disc [&_ul]:pl-5 [&_li]:mt-1 [&_strong]:font-semibold [&_pre]:overflow-x-auto [&_pre]:whitespace-pre-wrap">
      <ReactMarkdown allowedElements={ALLOWED} unwrapDisallowed skipHtml>
        {text}
      </ReactMarkdown>
    </div>
  );
}
