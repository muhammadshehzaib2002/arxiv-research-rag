import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { JSDOM } from "jsdom";
import { helpersUrl } from "./browser_modules.mjs";

// Deep research mode: the switch routes to the research endpoint, shows the plan while
// agents work, streams the report, and renders the citation check as plain text.
const moduleUrl = text => `data:text/javascript;base64,${Buffer.from(text).toString("base64")}`;
const dom = new JSDOM(await readFile(new URL("../static/index.html", import.meta.url), "utf8"), {
    url: "http://localhost/", pretendToBeVisual: true,
});
for (const name of ["window", "document", "HTMLElement", "customElements", "CustomEvent"]) globalThis[name] = dom.window[name];
window.HTMLElement.prototype.scrollIntoView = function () {};
const apiUrl = moduleUrl(await readFile(new URL("../static/js/services/api.js", import.meta.url), "utf8"));

const sources = [{ index: 1, paper_id: "a", title: "Paper A", relevance_score: 0.9 },
    { index: 2, paper_id: "b", title: "Paper B", relevance_score: 0.8 }];
const report = "## Summary\nPaper A uses an LLM judge [Source 1].";
const posted = [];
let releaseReport;
const encode = event => new TextEncoder().encode(JSON.stringify(event) + "\n");
globalThis.fetch = async (url, options) => {
    if (url === "/api/papers") return Response.json([]);
    if (url === "/api/auth/me") return Response.json({ user: null });
    if (url === "/api/stats") return Response.json({ papers: 2, chunks: 3 });
    posted.push({ url, body: JSON.parse(options.body) });
    if (url === "/api/query/stream") {
        return new Response(JSON.stringify({ type: "result", answer: "Plain chat answer.", sources: [] }) + "\n");
    }
    assert.equal(url, "/api/research/stream");
    const verification = posted.length === 1
        ? { status: "needs_review", claims_checked: 2, cites_sources: true, invalid_citations: [9],
            unsupported: [{ claim: "<img src=x onerror=alert(1)> B is best", source_ids: [2], note: "Not stated" }],
            partly_supported: [] }
        : { status: "verified", claims_checked: 3, cites_sources: true, invalid_citations: [],
            unsupported: [], partly_supported: [] };
    return new Response(new ReadableStream({ start(controller) {
        controller.enqueue(encode({ type: "status", stage: "planning" }));
        controller.enqueue(encode({ type: "agent", agent: "planner", status: "running" }));
        controller.enqueue(encode({ type: "agent", agent: "planner", status: "done", duration_ms: 1200, sub_questions: 2 }));
        controller.enqueue(encode({ type: "plan", sub_questions: ["How are RAG systems evaluated?", "What limits them?"] }));
        controller.enqueue(encode({ type: "agent", agent: "retriever", status: "running", sub_question: 1 }));
        controller.enqueue(encode({ type: "agent", agent: "retriever", status: "done", sub_question: 1, duration_ms: 800 }));
        controller.enqueue(encode({ type: "agent", agent: "retriever", status: "running", sub_question: 2 }));
        controller.enqueue(encode({ type: "sources", sources }));
        releaseReport = () => {
            controller.enqueue(encode({ type: "delta", text: report }));
            controller.enqueue(encode({ type: "status", stage: "verifying" }));
            controller.enqueue(encode({ type: "result", answer: report, sources, plan: [], verification, trace: [] }));
            controller.close();
        };
    } }));
};

const originalLog = console.log;
console.log = () => {};
try {
    for (const name of ["RagSidebar", "RagChat", "RagSources", "RagEvaluation"]) {
        let source = await readFile(new URL(`../static/js/components/${name}.js`, import.meta.url), "utf8");
        source = source.replace(/"\.\.\/utils\/helpers\.js[^\"]*"/g, JSON.stringify(helpersUrl))
            .replace(/"\.\.\/services\/api\.js[^\"]*"/, JSON.stringify(apiUrl));
        await import(moduleUrl(source));
    }
    await new Promise(resolve => setImmediate(resolve));
    let app = await readFile(new URL("../static/js/app.js", import.meta.url), "utf8");
    app = app.replace(/"\.\/services\/api\.js[^\"]*"/, JSON.stringify(apiUrl))
        .replace(/"\.\/utils\/helpers\.js[^\"]*"/, JSON.stringify(helpersUrl))
        .replace(/^import "\.\/components\/[^\"]+";\r?\n/gm, "");
    await import(moduleUrl(app));
    document.dispatchEvent(new window.Event("DOMContentLoaded"));
    await new Promise(resolve => setImmediate(resolve));

    const chat = document.querySelector("rag-chat");
    const toggle = chat.querySelector("#deep-research-toggle");
    const tick = () => new Promise(resolve => setImmediate(resolve));
    async function submit(query) {
        chat.querySelector("#chat-input").value = query;
        chat.querySelector("#chat-form").dispatchEvent(new window.Event("submit", { bubbles: true, cancelable: true }));
        for (let i = 0; i < 20 && !releaseReport && posted.at(-1)?.url !== "/api/query/stream"; i++) await tick();
    }
    async function finish() {
        releaseReport?.();
        releaseReport = null;
        for (let i = 0; i < 30 && chat.isBusy; i++) await tick();
        assert.equal(chat.isBusy, false);
    }

    // Off by default: ordinary chat is unchanged.
    assert.equal(toggle.checked, false);
    await submit("What is RAG?");
    await finish();
    assert.equal(posted[0].url, "/api/query/stream");

    // On: research endpoint, plan shown while agents work, switch locked while busy.
    posted.length = 0;
    toggle.checked = true;
    await submit("Compare RAG evaluation methods");
    for (let i = 0; i < 20 && !chat.querySelector(".research-plan"); i++) await tick();
    assert.equal(posted[0].url, "/api/research/stream");
    assert.equal(posted[0].body.query, "Compare RAG evaluation methods");
    assert.equal(posted[0].body.num_results, undefined, "The research request has no num_results field.");
    const plan = [...chat.querySelectorAll(".research-plan li")].map(item => item.textContent);
    assert.deepEqual(plan, ["How are RAG systems evaluated?", "What limits them?"]);
    assert.match(chat.querySelector(".loading-status").textContent, /Searched 1 of 2/);
    assert.equal(toggle.disabled, true);

    // The thinking panel lists each agent step live, with the plan under the planner step.
    const thinking = chat.querySelector(".thinking-wrapper");
    assert.equal(thinking.querySelector(".thinking").open, true, "The panel is open while agents work.");
    const steps = [...thinking.querySelectorAll(".thinking-step")];
    assert.deepEqual(steps.map(step => step.querySelector(".step-text").textContent), [
        "Breaking the question into focused sub-questions",
        "Searching: How are RAG systems evaluated?",
        "Searching: What limits them?"]);
    assert.deepEqual(steps.map(step => step.classList.contains("done")), [true, true, false]);
    assert.ok(steps[0].querySelector(".research-plan"), "The plan sits under the planner step.");
    assert.equal(steps[1].querySelector(".step-meta").textContent, "0.8s");
    await finish();

    // Once the report arrives the panel folds into a summary and stays above the answer.
    assert.equal(thinking.querySelector(".thinking").open, false);
    assert.match(thinking.querySelector(".thinking-label").textContent, /^Thought for \d+s$/);
    assert.equal(thinking.querySelectorAll(".thinking-step.running").length, 0);
    assert.equal(thinking.nextElementSibling.classList.contains("ai"), true);

    const answers = chat.querySelectorAll(".message-wrapper.ai");
    const last = answers[answers.length - 1];
    assert.match(last.querySelector(".message-bubble").textContent, /LLM judge/);
    assert.ok(last.querySelector('[data-source-index="1"]'), "Report citations stay clickable.");
    const note = last.querySelector(".verification-note");
    assert.ok(note.classList.contains("needs-review"));
    assert.match(note.textContent, /Source 9, which is not one of the retrieved papers/);
    assert.match(note.textContent, /B is best/);
    assert.equal(note.querySelector("img"), null, "Model-written claims must never become HTML.");
    assert.equal(document.querySelectorAll(".verification-note").length, 1, "The pending note is replaced.");
    assert.equal(toggle.disabled, false);
    assert.equal(toggle.checked, true, "The mode stays on for follow-up questions.");

    // A follow-up sends the research turn as history, and a passing check reads as passed.
    await submit("And what about multilingual evaluation?");
    await finish();
    assert.deepEqual(posted.at(-1).body.chat_history.map(m => m.role), ["user", "assistant", "user", "assistant"]);
    const passed = [...chat.querySelectorAll(".verification-note")].at(-1);
    assert.ok(passed.classList.contains("verified"));
    assert.match(passed.textContent, /3 key claim\(s\)/);
} finally {
    console.log = originalLog;
}
console.log("research UI checks passed");
