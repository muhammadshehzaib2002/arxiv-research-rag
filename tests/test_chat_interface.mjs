import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { JSDOM } from "jsdom";
import { helpersUrl } from "./browser_modules.mjs";

const moduleUrl = text => `data:text/javascript;base64,${Buffer.from(text).toString("base64")}`;
const dom = new JSDOM(await readFile(new URL("../static/index.html", import.meta.url), "utf8"), {
    url: "http://localhost/", pretendToBeVisual: true,
});
for (const name of ["window", "document", "HTMLElement", "customElements", "CustomEvent"]) globalThis[name] = dom.window[name];
// jsdom has no layout engine; keep the scrolling call observable.
window.HTMLElement.prototype.scrollIntoView = function () { this.scrolledIntoView = true; };
const style = document.createElement("style");
style.textContent = await readFile(new URL("../static/style.css", import.meta.url), "utf8");
document.head.appendChild(style);
const apiUrl = moduleUrl(await readFile(new URL("../static/js/services/api.js", import.meta.url), "utf8"));
const requests = [];
const queryRequests = [];
let finishFirstAnswer;
const sources = [
    { index: 1, paper_id: "paper-a", title: "Paper A", authors: ["Alice", "Bob"], page_start: 3, relevance_score: 0.9 },
    { index: 2, paper_id: "paper-a", title: "Paper A", authors: ["Alice", "Bob"], page_start: 4, relevance_score: 0.8 },
    { index: 3, paper_id: "paper-b", title: "Paper B", relevance_score: 0.7 },
];
globalThis.fetch = async (url, options) => {
    requests.push(url);
    if (url === "/api/papers") return Response.json([{ paper_id: "paper-a", title: "Paper A" }]);
    if (url === "/api/stats") return Response.json({ papers: 2, chunks: 3 });
    if (url === "/api/auth/me") return Response.json({ user: null });
    assert.equal(url, "/api/query/stream", "The hidden evaluation view must not fetch protected endpoints.");
    const payload = JSON.parse(options.body);
    queryRequests.push(payload);
    const second = payload.query.includes("second");
    const answer = second ? "A different answer [Source 1]." :
        "### Key features\n\n1. **Retrieval** uses $k$ neighbors [Source 1, Source 2].\n2. Generation follows retrieval.\n\n--\n\n<script>attack()</script>";
    const encode = event => new TextEncoder().encode(JSON.stringify(event) + "\n");
    if (payload.query.includes("interrupted")) {
        return new Response(new ReadableStream({ start(controller) {
            controller.enqueue(encode({ type: "sources", sources }));
            controller.enqueue(encode({ type: "delta", text: "Unfinished answer" }));
            controller.enqueue(encode({ type: "error", message: "Provider disconnected" }));
            controller.close();
        } }));
    }
    if (queryRequests.length === 1) {
        return new Response(new ReadableStream({ start(controller) {
            const split = answer.indexOf("2. Generation");
            controller.enqueue(encode({ type: "sources", sources }));
            controller.enqueue(encode({ type: "delta", text: answer.slice(0, split) }));
            finishFirstAnswer = () => {
                controller.enqueue(encode({ type: "delta", text: answer.slice(split) }));
                controller.enqueue(encode({ type: "result", answer, sources }));
                controller.close();
            };
        } }));
    }
    return new Response(JSON.stringify({ type: "result", answer,
        sources: second ? [{ ...sources[2], index: 1, title: "Different paper" }] : sources }) + "\n");
};
const originalLog = console.log;
const originalError = console.error;
const expectedErrors = [];
console.log = () => {};
console.error = (...args) => expectedErrors.push(args);
try {
    const componentNames = ["RagSidebar", "RagChat", "RagSources", "RagEvaluation", "RagAuth"];
    for (const name of componentNames) {
        let source = await readFile(new URL(`../static/js/components/${name}.js`, import.meta.url), "utf8");
        source = source.replace(/"\.\.\/utils\/helpers\.js[^\"]*"/g, JSON.stringify(helpersUrl))
            .replace(/"\.\.\/services\/api\.js[^\"]*"/, JSON.stringify(apiUrl));
        await import(moduleUrl(source));
    }
    // Let jsdom finish its initial DOMContentLoaded before registering the app.
    await new Promise(resolve => setImmediate(resolve));
    let app = await readFile(new URL("../static/js/app.js", import.meta.url), "utf8");
    app = app.replace(/"\.\/services\/api\.js[^\"]*"/, JSON.stringify(apiUrl))
        .replace(/"\.\/utils\/helpers\.js[^\"]*"/, JSON.stringify(helpersUrl))
        .replace(/^import "\.\/components\/[^\"]+";\r?\n/gm, "");
    await import(moduleUrl(app));
    document.dispatchEvent(new window.Event("DOMContentLoaded"));
    await new Promise(resolve => setImmediate(resolve));
    assert.deepEqual([...requests].sort(), ["/api/auth/me", "/api/papers", "/api/stats"],
        "Startup checks the optional sign-in but fetches no protected endpoints.");
    const chat = document.querySelector("rag-chat");
    const panel = document.querySelector("rag-sources");
    const toggle = chat.querySelector("#toggle-sources-btn");
    const filters = document.querySelector("#toggle-filters-btn");
    const sidebar = document.querySelector("rag-sidebar");
    assert.equal(window.getComputedStyle(filters).display, "none",
        "The mobile menu button must not become a stretched desktop flex column.");
    assert.equal(window.getComputedStyle(sidebar.querySelector("#close-filters-btn")).display, "none",
        "The mobile close button must stay hidden in the desktop sidebar.");
    filters.click();
    assert.ok(sidebar.classList.contains("mobile-open"));
    sidebar.querySelector("#close-filters-btn").click();
    assert.ok(!sidebar.classList.contains("mobile-open"));
    assert.equal(filters.getAttribute("aria-expanded"), "false");
    filters.click();
    document.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
    assert.ok(!sidebar.classList.contains("mobile-open"));
    async function submit(query, whilePending = () => {}) {
        chat.querySelector("#chat-input").value = query;
        chat.querySelector("#chat-form").dispatchEvent(new window.Event("submit", { bubbles: true, cancelable: true }));
        await whilePending();
        for (let index = 0; index < 20 && chat.isBusy; index++) await new Promise(resolve => setImmediate(resolve));
        assert.equal(chat.isBusy, false);
    }
    await submit("Explain research", async () => {
        for (let index = 0; index < 20 && !chat.querySelector(".citation-link"); index++) {
            await new Promise(resolve => setImmediate(resolve));
        }
        assert.equal(chat.isBusy, true, "The answer must appear before generation finishes.");
        const partial = chat.querySelector(".message-wrapper.ai .message-bubble");
        assert.match(partial.textContent, /Retrieval/);
        assert.doesNotMatch(partial.textContent, /Generation follows retrieval/);
        assert.equal(partial.getAttribute("aria-busy"), "true");
        assert.equal(chat.querySelectorAll(".message-wrapper.ai").length, 1);
        partial.querySelector('[data-source-index="2"]').click();
        assert.equal(panel.querySelector(".source-card.highlighted h4").textContent, "Paper A");
        finishFirstAnswer();
    });
    const firstAnswer = chat.querySelector(".message-wrapper.ai .message-bubble");
    assert.equal(firstAnswer.querySelector("h3").textContent, "Key features");
    assert.equal(firstAnswer.querySelectorAll("ol > li").length, 2);
    assert.equal(firstAnswer.getAttribute("aria-busy"), "false");
    assert.equal(chat.querySelectorAll(".message-wrapper.ai").length, 1, "Finalization must update the existing bubble.");
    assert.ok(firstAnswer.querySelector(".katex"));
    assert.equal(firstAnswer.querySelector("hr"), null);
    assert.doesNotMatch(firstAnswer.textContent, /(?:^|\n)\s*--\s*(?:\n|$)/);
    assert.equal(firstAnswer.querySelector("script"), null);
    firstAnswer.querySelector('[data-source-index="2"]').click();
    assert.ok(panel.classList.contains("open"));
    assert.equal(panel.querySelectorAll(".source-card").length, 2);
    assert.equal(panel.querySelector(".source-card.highlighted h4").textContent, "Paper A");
    assert.equal(panel.querySelector(".source-card.highlighted").scrolledIntoView, true);
    assert.equal(toggle.getAttribute("aria-expanded"), "true");
    const close = panel.querySelector('[aria-label="Close sources"]');
    assert.match(close.textContent, /Close/);
    assert.ok(close.querySelector("svg"));
    close.click();
    assert.ok(!panel.classList.contains("open"));
    assert.equal(panel.inert, true);
    assert.equal(panel.getAttribute("aria-hidden"), "true");
    assert.equal(document.activeElement, toggle);
    toggle.click();
    assert.ok(panel.classList.contains("open"));
    document.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
    assert.ok(!panel.classList.contains("open"));
    assert.equal(toggle.getAttribute("aria-expanded"), "false");
    await submit("Explain a second topic");
    assert.equal(panel.querySelector(".source-card h4").textContent, "Different paper");
    firstAnswer.querySelector('[data-source-index="2"]').click();
    assert.equal(panel.querySelector(".source-card.highlighted h4").textContent, "Paper A",
        "Citations in older answers must open their own papers, not the latest answer's source 2.");
    await submit("Explain interrupted research");
    const incomplete = chat.querySelector(".stream-error");
    assert.match(incomplete.textContent, /incomplete/);
    assert.match(incomplete.parentElement.textContent, /Unfinished answer/);
    assert.equal(incomplete.parentElement.getAttribute("aria-busy"), "false");
    await submit("Continue the second topic");
    assert.ok(!queryRequests.at(-1).chat_history.some(turn => /interrupted|Unfinished/.test(turn.content)),
        "Incomplete answers must not enter conversation history.");
    assert.equal(expectedErrors.length, 1);
    assert.match(expectedErrors[0][1].message, /Provider disconnected/);
} finally {
    console.log = originalLog;
    console.error = originalError;
    dom.window.close();
}
console.log("Real DOM chat rendering, source grouping, per-answer citations, close/focus, and Escape checks passed.");
