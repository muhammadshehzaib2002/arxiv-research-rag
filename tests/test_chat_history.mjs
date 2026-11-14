import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { helpersUrl as helpers } from "./browser_modules.mjs";

const moduleUrl = text => `data:text/javascript;base64,${Buffer.from(text).toString("base64")}`;
const api = moduleUrl(await readFile(new URL("../static/js/services/api.js", import.meta.url), "utf8"));

globalThis.HTMLElement = class {
    listeners = new Map();
    addEventListener(name, listener) { this.listeners.set(name, listener); }
};
globalThis.window = {};
globalThis.customElements = { define() {} };
let chatSource = await readFile(new URL("../static/js/components/RagChat.js", import.meta.url), "utf8");
chatSource = chatSource.replace(/"\.\.\/utils\/helpers\.js[^\"]*"/, JSON.stringify(helpers));
const { default: RagChat } = await import(moduleUrl(chatSource));
const chat = new RagChat();
const input = { value: "", style: {} };
const sendButton = {};
const form = { setAttribute(name, value) { this[name] = value; } };
const researchToggle = { checked: false };
chat.querySelector = selector => ({ "#chat-input": input, "#send-btn": sendButton, "#chat-form": form,
    "#deep-research-toggle": researchToggle }[selector]);
const messages = [];
chat.appendMessage = (text, sender) => messages.push({ text, sender });
chat.appendLoadingBubble = () => "loading";
chat.removeBubble = chat.updateLoadingStatus = chat.updateSourceBadgeCount = () => {};
chat.finishThinking = chat.addThinkingStep = chat.updateAgentStep = () => {};
const sidebar = new HTMLElement();
sidebar.getFilters = () => ({ paperId: "paper-a", publishedAfter: "2025-01-01", minPages: 10 });
sidebar.setPapers = sidebar.setStats = () => {};
const sources = new HTMLElement();
sources.setSources = () => {};
let initialize;
globalThis.document = {
    addEventListener(name, listener) { if (name === "DOMContentLoaded") initialize = listener; },
    querySelector: selector => ({ "rag-chat": chat, "rag-sidebar": sidebar, "rag-sources": sources }[selector]),
};

const requests = [];
let nextAnswer = "Paper A uses retrieval augmentation.";
globalThis.fetch = async (url, options) => {
    if (url === "/api/papers") return Response.json([]);
    if (url === "/api/stats") return Response.json({ papers: 1, chunks: 1 });
    assert.equal(url, "/api/query/stream");
    requests.push(JSON.parse(options.body));
    const answer = await nextAnswer;
    if (answer instanceof Error) throw answer;
    return new Response(JSON.stringify({ type: "result", answer, sources: [] }) + "\n");
};
let appSource = await readFile(new URL("../static/js/app.js", import.meta.url), "utf8");
appSource = appSource.replace(/"\.\/services\/api\.js[^\"]*"/, JSON.stringify(api))
    .replace(/"\.\/utils\/helpers\.js[^\"]*"/, JSON.stringify(moduleUrl("export const showToast = () => {};")))
    .replace(/^import "\.\/components\/[^\"]+";\r?\n/gm, "");

const originalLog = console.log;
const originalError = console.error;
console.log = console.error = () => {};
try {
    await import(moduleUrl(appSource));
    initialize();
    const submit = query => chat.listeners.get("query-submit")({ detail: { query } });

    await submit("Explain Paper A");
    assert.deepEqual(requests[0].chat_history, []);
    assert.equal(requests[0].paper_id, "paper-a");
    assert.equal(requests[0].published_after, "2025-01-01");
    assert.equal(requests[0].min_pages, 10);

    nextAnswer = "Paper A requires a reliable retriever.";
    await submit("What are its limitations?");
    assert.deepEqual(requests[1].chat_history, [
        { role: "user", content: "Explain Paper A" },
        { role: "assistant", content: "Paper A uses retrieval augmentation." },
    ]);
    assert.equal(requests[1].query, "What are its limitations?");

    nextAnswer = new Error("Simulated network failure");
    await submit("This request fails");
    assert.equal(chat.isBusy, false);
    nextAnswer = "Another answer";
    await submit("Continue explaining Paper A");
    assert.equal(requests.at(-1).chat_history.length, 4);
    assert.ok(!requests.at(-1).chat_history.some(message => message.content.includes("fails") || message.content.includes("network failure")));
    assert.ok(messages.some(message => message.text.includes("Simulated network failure")));

    let finish;
    nextAnswer = new Promise(resolve => { finish = resolve; });
    const pending = submit("Explain its evaluation");
    assert.equal(chat.isBusy, true);
    assert.equal(input.disabled, true);
    assert.equal(sendButton.disabled, true);
    assert.equal(form["aria-busy"], "true");
    input.value = "Keep this draft";
    chat.handleQuerySubmit();
    assert.equal(input.value, "Keep this draft");
    const pendingCount = requests.length;
    await submit("An overlapping submission");
    assert.equal(requests.length, pendingCount);
    finish("Evaluation answer");
    await pending;
    assert.equal(chat.isBusy, false);
    assert.equal(input.disabled, false);
    assert.equal(sendButton.disabled, false);

    nextAnswer = "Large answer: " + "🔬".repeat(5000);
    for (let index = 0; index < 5; index++) await submit(`Follow-up ${index}`);
    const history = requests.at(-1).chat_history;
    assert.equal(history.length, 6);
    assert.equal(history[0].content, "Follow-up 1");
    assert.equal(history[4].content, "Follow-up 3");
    for (const [index, message] of history.entries()) {
        assert.equal(message.role, index % 2 ? "assistant" : "user");
        assert.ok(Array.from(message.content).length <= 2000);
        assert.ok(!/(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]|[\uD800-\uDBFF](?![\uDC00-\uDFFF])/.test(message.content));
    }
    assert.ok(Buffer.byteLength(JSON.stringify(requests.at(-1))) < 65536);
    // Later turns cannot mutate the history sent with earlier requests.
    assert.equal(requests[1].chat_history.length, 2);
} finally {
    console.log = originalLog;
    console.error = originalError;
}
console.log("Browser conversation history, failure recovery, bounds, and submission ordering: all checks passed.");
