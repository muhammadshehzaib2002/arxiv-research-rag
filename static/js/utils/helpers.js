import MarkdownIt from "../../vendor/markdown-it.mjs";
import katex from "../../vendor/katex.mjs";

/**
 * Utility helpers for formatting and UI alerts.
 */

/** Display only explicitly scored relevance; never infer confidence from distance. */
export function escapeHTML(value) {
    return String(value ?? "").replace(/[&<>"']/g, char => ({
        "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
    })[char]);
}

export function safeExternalUrl(value) {
    try {
        const url = new URL(String(value));
        return ["http:", "https:"].includes(url.protocol) ? url.href : "#";
    } catch {
        return "#";
    }
}

export function formatRelevanceScore(source) {
    const score = source.relevance_score;
    if (typeof score === "number" && Number.isFinite(score) && score >= 0 && score <= 1) {
        return `Relevance: ${score.toFixed(3)}`;
    }
    return source.is_live_mcp ? "Live source · unscored" : "Relevance not scored";
}

// Raw model HTML stays disabled. Links retain markdown-it's protocol validation.
const markdown = new MarkdownIt({ html: false, linkify: false, typographer: false });
markdown.renderer.rules.image = (tokens, index) => escapeHTML(tokens[index].content);
const defaultLink = markdown.renderer.rules.link_open || ((tokens, index, options, env, renderer) =>
    renderer.renderToken(tokens, index, options));
markdown.renderer.rules.link_open = (tokens, index, options, env, renderer) => {
    tokens[index].attrSet("target", "_blank");
    tokens[index].attrSet("rel", "noopener noreferrer");
    return defaultLink(tokens, index, options, env, renderer);
};

markdown.inline.ruler.before("link", "source_reference", (state, silent) => {
    const match = /^\[((?:Sources?\s+\d+|\d+|Knowledge Graph)(?:\s*,\s*(?:Sources?\s+\d+|\d+|Knowledge Graph))*)\]/i
        .exec(state.src.slice(state.pos));
    if (!match || ["(", "["].includes(state.src[state.pos + match[0].length])) return false;
    const references = match[1].split(/\s*,\s*/).map(value => /\d+/.exec(value)?.[0]);
    if (!references.some(Boolean) || references.some(value => value && (+value < 1 || +value > 99))) return false;
    if (!silent) {
        const token = state.push("source_reference", "", 0);
        token.meta = references;
    }
    state.pos += match[0].length;
    return true;
});
markdown.renderer.rules.source_reference = (tokens, index) => tokens[index].meta.map(value => value
    ? `<button type="button" class="citation-link" data-source-index="${+value}" aria-label="View source ${+value}">[${+value}]</button>`
    : '<span class="graph-reference">Knowledge graph</span>').join(" ");

// Omit decorative separators from answers; paragraph and heading spacing suffice.
markdown.renderer.rules.hr = () => "";
// Consume the model's standalone two-dash separator too, without rewriting prose or code.
markdown.block.ruler.before("hr", "short_separator", (state, line, end, silent) => {
    if (state.sCount[line] - state.blkIndent >= 4 ||
        state.src.slice(state.bMarks[line] + state.tShift[line], state.eMarks[line]).trim() !== "--") return false;
    if (silent) return true;
    state.push("hr", "hr", 0).markup = "--";
    state.line = line + 1;
    return true;
}, { alt: ["paragraph", "reference", "blockquote", "list"] });

function renderMath(content, displayMode) {
    return katex.renderToString(content, { displayMode, throwOnError: false, trust: false,
        strict: "ignore", maxExpand: 500, maxSize: 20 });
}
markdown.inline.ruler.before("escape", "inline_math", (state, silent) => {
    const rest = state.src.slice(state.pos);
    const opening = rest.startsWith("\\(") ? "\\(" : rest.startsWith("$") && !rest.startsWith("$$") ? "$" : null;
    if (!opening) return false;
    const closing = opening === "$" ? "$" : "\\)";
    const end = rest.indexOf(closing, opening.length);
    if (end < 0) return false;
    const content = rest.slice(opening.length, end);
    if (!content || /\n/.test(content) || (opening === "$" && (/^\s|\s$/.test(content) || /\d/.test(rest[end + 1] || "")))) return false;
    if (!silent) state.push("math_inline", "", 0).content = content;
    state.pos += end + closing.length;
    return true;
});
markdown.renderer.rules.math_inline = (tokens, index) => renderMath(tokens[index].content, false);
markdown.block.ruler.before("fence", "display_math", (state, line, end, silent) => {
    if (state.sCount[line] - state.blkIndent >= 4) return false;
    const first = state.src.slice(state.bMarks[line] + state.tShift[line], state.eMarks[line]).trim();
    const opening = first.startsWith("$$") ? "$$" : first.startsWith("\\[") ? "\\[" : null;
    if (!opening) return false;
    const closing = opening === "$$" ? "$$" : "\\]";
    const parts = [first.slice(opening.length)];
    let last = line;
    while (!parts.at(-1).trimEnd().endsWith(closing) && ++last < end) {
        parts.push(state.src.slice(state.bMarks[last], state.eMarks[last]));
    }
    if (last >= end) return false;
    if (silent) return true;
    state.push("math_block", "", 0).content = parts.join("\n").trimEnd().slice(0, -closing.length);
    state.line = last + 1;
    return true;
}, { alt: ["paragraph", "reference", "blockquote", "list"] });
markdown.renderer.rules.math_block = (tokens, index) => `<div class="math-block">${renderMath(tokens[index].content, true)}</div>\n`;

export function formatMarkdown(text) {
    return markdown.render(String(text ?? ""));
}

/**
 * Display a temporary toast notification in the application.
 * @param {string} message Text message to display.
 * @param {string} type Theme selector ('success', 'warning', 'error').
 */
export function showToast(message, type = "success") {
    const toast = document.createElement("div");
    toast.className = `toast ${type}`;
    toast.style.position = "absolute";
    toast.style.bottom = "20px";
    toast.style.left = "50%";
    toast.style.transform = "translateX(-50%)";
    toast.style.background = type === "error" ? "#ef4444" : "rgba(30,30,50,0.9)";
    toast.style.color = "#fff";
    toast.style.padding = "10px 20px";
    toast.style.borderRadius = "8px";
    toast.style.boxShadow = "0 4px 16px rgba(0,0,0,0.5)";
    toast.style.zIndex = "100";
    toast.style.fontSize = "13px";
    toast.style.backdropFilter = "blur(10px)";
    toast.style.border = "1px solid rgba(255,255,255,0.1)";
    toast.style.transition = "opacity 0.3s ease-out";
    
    toast.textContent = message;
    document.body.appendChild(toast);

    setTimeout(() => {
        toast.style.opacity = "0";
        setTimeout(() => toast.remove(), 300);
    }, 2500);
}
