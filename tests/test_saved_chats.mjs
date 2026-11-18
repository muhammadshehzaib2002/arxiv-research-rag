import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { JSDOM } from "jsdom";
import { helpersUrl } from "./browser_modules.mjs";

const moduleUrl = text => `data:text/javascript;base64,${Buffer.from(text).toString("base64")}`;
const dom = new JSDOM(await readFile(new URL("../static/index.html", import.meta.url), "utf8"), {
    url: "http://localhost/", pretendToBeVisual: true,
});
for (const name of ["window", "document", "HTMLElement", "customElements", "CustomEvent"]) globalThis[name] = dom.window[name];
window.HTMLElement.prototype.scrollIntoView = () => {};
// jsdom does not implement modal dialogs.
window.HTMLDialogElement.prototype.showModal = function () { this.open = true; };
window.HTMLDialogElement.prototype.close = function () {
    this.open = false;
    this.dispatchEvent(new window.Event("close"));
};
window.confirm = () => true;

const savedId = "a".repeat(32);
const newId = "b".repeat(32);
const user = { id: 1, email: "ada@example.com" };
const state = {
    user,
    conversations: [{ id: savedId, title: '<img src=x onerror="window.pwned=1">', created_at: 1, updated_at: 1 }],
};
const calls = [];
const queries = [];
const sources = [{ index: 1, paper_id: "p1", title: "Paper A", page_start: 2, relevance_score: 0.9, text: "long passage" }];
globalThis.fetch = async (url, options = {}) => {
    const method = options.method || "GET";
    const body = options.body ? JSON.parse(options.body) : undefined;
    calls.push({ method, url, body });
    if (url === "/api/papers") return Response.json([]);
    if (url === "/api/stats") return Response.json({ papers: 1, chunks: 1 });
    if (url === "/api/auth/me") return Response.json({ user: state.user });
    if (url === "/api/auth/logout") { state.user = null; return new Response(null, { status: 204 }); }
    if (url === "/api/auth/login") { state.user = user; return Response.json({ user }); }
    if (url === "/api/conversations" && method === "GET") return Response.json({ conversations: state.conversations });
    if (url === "/api/conversations" && method === "POST") {
        state.conversations.unshift({ id: newId, title: body.title, created_at: 2, updated_at: 2 });
        return Response.json({ id: newId, title: body.title }, { status: 201 });
    }
    if (url === `/api/conversations/${savedId}` && method === "GET") {
        return Response.json({ id: savedId, title: state.conversations.at(-1).title, messages: [
            { role: "user", content: "Saved question" },
            { role: "assistant", content: "Saved answer [Source 1].", sources: [{ index: 1, title: "Saved paper" }],
              verification: { status: "verified", claims_checked: 1 } },
        ] });
    }
    if (url.endsWith("/turns")) return Response.json({ saved: true }, { status: 201 });
    if (url === "/api/auth/export") return Response.json({ account: { email: state.user.email }, conversations: state.conversations });
    if (url === "/api/auth/delete-account") {
        if (body.password !== "long enough password") return Response.json({ detail: "Incorrect password." }, { status: 403 });
        state.user = null;
        return new Response(null, { status: 204 });
    }
    if (url === "/api/query/stream") {
        queries.push(body);
        return new Response(JSON.stringify({ type: "result", answer: `Answer ${queries.length} [Source 1].`, sources }) + "\n");
    }
    throw new Error(`Unexpected request: ${method} ${url}`);
};

const settle = async () => { for (let index = 0; index < 40; index++) await new Promise(resolve => setImmediate(resolve)); };
const apiUrl = moduleUrl(await readFile(new URL("../static/js/services/api.js", import.meta.url), "utf8"));
const originalLog = console.log;
const originalError = console.error;
console.log = () => {};
const errors = [];
console.error = (...args) => errors.push(args);
try {
    for (const name of ["RagSidebar", "RagChat", "RagSources", "RagEvaluation", "RagAuth"]) {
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
    await settle();

    const chat = document.querySelector("rag-chat");
    const sidebar = document.querySelector("rag-sidebar");
    const ask = async question => {
        chat.querySelector("#chat-input").value = question;
        chat.querySelector("#chat-form").dispatchEvent(new window.Event("submit", { bubbles: true, cancelable: true }));
        await settle();
        assert.equal(chat.isBusy, false);
    };
    const posts = path => calls.filter(call => call.method === "POST" && call.url.startsWith(path));

    // Signed in: saved chats are listed, and titles are text, never markup.
    assert.equal(sidebar.querySelector(".account-email").textContent, "ada@example.com");
    const recent = sidebar.querySelector(".recent-item .recent-open");
    assert.equal(recent.textContent, state.conversations[0].title);
    assert.equal(sidebar.querySelector("#recent-chats img"), null);
    assert.equal(window.pwned, undefined);

    // The first answer creates the chat, then saves the turn with trimmed sources.
    await ask("  What is   retrieval augmentation?  ");
    assert.deepEqual(posts("/api/conversations").map(call => call.url), ["/api/conversations", `/api/conversations/${newId}/turns`]);
    assert.equal(posts("/api/conversations")[0].body.title, "What is retrieval augmentation?");
    const turn = posts(`/api/conversations/${newId}/turns`)[0].body;
    assert.equal(turn.question, "What is   retrieval augmentation?");
    assert.equal(turn.answer, "Answer 1 [Source 1].");
    assert.deepEqual(turn.sources, [{ index: 1, paper_id: "p1", title: "Paper A", page_start: 2, relevance_score: 0.9 }]);
    assert.equal(turn.deep_research, false);
    assert.equal(window.location.hash, `#/chat/${newId}`);
    assert.equal(chat.querySelector(".chat-title-info h2").textContent, "What is retrieval augmentation?");
    assert.equal(sidebar.querySelector(".recent-item.active")?.dataset.id, newId);

    // Follow-ups go to the same chat.
    await ask("And its limits?");
    assert.equal(posts("/api/conversations").filter(call => call.url === "/api/conversations").length, 1);
    assert.equal(posts(`/api/conversations/${newId}/turns`).length, 2);

    // Reopening a saved chat shows it and continues from its history.
    sidebar.querySelector(`.recent-item[data-id="${savedId}"] .recent-open`).click();
    await settle();
    const bubbles = [...chat.querySelectorAll(".message-wrapper .message-bubble")].map(bubble => bubble.textContent.trim());
    assert.deepEqual(bubbles, ["Saved question", "Saved answer [1]."]);
    assert.ok(chat.querySelector(".verification-note.verified"));
    assert.equal(window.location.hash, `#/chat/${savedId}`);
    await ask("Tell me more");
    assert.deepEqual(queries.at(-1).chat_history, [
        { role: "user", content: "Saved question" },
        { role: "assistant", content: "Saved answer [Source 1]." },
    ]);
    assert.equal(posts(`/api/conversations/${savedId}/turns`).length, 1);

    // Signing out clears the screen; anonymous chats are not saved...
    sidebar.querySelector('[data-account-action="sign-out"]').click();
    await settle();
    assert.equal(chat.querySelectorAll(".message-wrapper").length, 0);
    assert.equal(window.location.hash, "");
    assert.ok(sidebar.querySelector('#recents-note [data-account-action="sign-in"]'));
    const savesBefore = posts("/api/conversations").length;
    await ask("Anonymous question");
    assert.equal(posts("/api/conversations").length, savesBefore, "Visitors without an account are not saved.");

    // ...until the visitor signs in, which saves the chat they were having.
    sidebar.querySelector('[data-account-action="sign-in"]').click();
    const dialog = document.querySelector("rag-auth dialog");
    assert.ok(dialog.open);
    dialog.querySelector("#auth-email").value = "ada@example.com";
    dialog.querySelector("#auth-password").value = "long enough password";
    dialog.querySelector("form").dispatchEvent(new window.Event("submit", { bubbles: true, cancelable: true }));
    await settle();
    assert.equal(dialog.open, false);
    assert.deepEqual(posts("/api/auth/login")[0].body, { email: "ada@example.com", password: "long enough password" });
    const created = posts("/api/conversations").slice(savesBefore);
    assert.equal(created[0].body.title, "Anonymous question");
    assert.equal(created[1].body.question, "Anonymous question");

    // New chat returns to the empty greeting.
    sidebar.querySelector("#new-chat-btn").click();
    await settle();
    assert.ok(chat.classList.contains("is-empty"));
    assert.equal(window.location.hash, "");

    // Account dialog: download your data, then delete the account with your password.
    const downloads = [];
    window.URL.createObjectURL = blob => { downloads.push(blob); return "blob:export"; };
    window.URL.revokeObjectURL = () => {};
    globalThis.URL.createObjectURL = window.URL.createObjectURL;
    globalThis.URL.revokeObjectURL = window.URL.revokeObjectURL;
    window.HTMLAnchorElement.prototype.click = function () { downloads.push(this.download); };
    sidebar.querySelector('[data-account-action="account"]').click();
    await settle();
    const account = document.querySelector("rag-auth .account-dialog");
    assert.ok(account.open);
    assert.equal(account.querySelector(".account-dialog-email").textContent, "ada@example.com");
    account.querySelector(".account-export").click();
    await settle();
    assert.equal(downloads.at(-1), "my-research-chats.json");
    const exported = JSON.parse(await downloads.find(item => typeof item !== "string").text());
    assert.equal(exported.account.email, "ada@example.com");

    const confirmDelete = async password => {
        account.querySelector("#account-password").value = password;
        account.querySelector("form").dispatchEvent(new window.Event("submit", { bubbles: true, cancelable: true }));
        await settle();
    };
    await confirmDelete("");
    assert.equal(account.querySelector(".form-error").textContent, "Enter your password to delete your account.");
    assert.equal(posts("/api/auth/delete-account").length, 0);
    await confirmDelete("wrong password");
    assert.equal(account.querySelector(".form-error").textContent, "Incorrect password.");
    assert.ok(account.open, "A wrong password keeps the dialog open.");
    await confirmDelete("long enough password");
    assert.equal(account.open, false);
    assert.ok(sidebar.querySelector('#account-area [data-account-action="sign-in"]'), "Deleting signs the visitor out.");
    assert.ok(chat.classList.contains("is-empty"));
    assert.deepEqual(errors, []);
    console.log = originalLog;
    console.log("# Saved chats: listing, saving, continuing, reopening, sign-out and sign-in saving all passed.");
} finally {
    console.log = originalLog;
    console.error = originalError;
}
