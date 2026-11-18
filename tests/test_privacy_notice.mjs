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
window.HTMLDialogElement.prototype.showModal = function () { this.open = true; };
window.HTMLDialogElement.prototype.close = function () {
    this.open = false;
    this.dispatchEvent(new window.Event("close"));
};

let privacy = {
    redaction: true,
    providers: [
        { name: "Google Gemini", purpose: "Writes answers." },
        { name: '<img src=x onerror="window.pwned=1">', purpose: "Configured names are text, never markup." },
    ],
    chat_retention_days: 180, session_days: 30, answer_cache_minutes: 60,
};
globalThis.fetch = async url => {
    if (url === "/api/papers") return Response.json([]);
    if (url === "/api/stats") return Response.json({ papers: 1, chunks: 1 });
    if (url === "/api/auth/me") return Response.json({ user: null });
    if (url === "/api/privacy") {
        return privacy ? Response.json(privacy) : Response.json({ detail: "down" }, { status: 500 });
    }
    throw new Error(`Unexpected request: ${url}`);
};

const settle = async () => { for (let index = 0; index < 40; index++) await new Promise(resolve => setImmediate(resolve)); };
const apiUrl = moduleUrl(await readFile(new URL("../static/js/services/api.js", import.meta.url), "utf8"));
const originalLog = console.log;
console.log = () => {};
try {
    for (const name of ["RagSidebar", "RagChat", "RagSources", "RagEvaluation", "RagAuth", "RagPrivacy"]) {
        let source = await readFile(new URL(`../static/js/components/${name}.js`, import.meta.url), "utf8");
        source = source.replace(/"\.\.\/utils\/helpers\.js[^\"]*"/g, JSON.stringify(helpersUrl))
            .replace(/"\.\.\/services\/api\.js[^\"]*"/, JSON.stringify(apiUrl));
        await import(moduleUrl(source));
    }
    let app = await readFile(new URL("../static/js/app.js", import.meta.url), "utf8");
    app = app.replace(/"\.\/services\/api\.js[^\"]*"/, JSON.stringify(apiUrl))
        .replace(/"\.\/utils\/helpers\.js[^\"]*"/, JSON.stringify(helpersUrl))
        .replace(/^import "\.\/components\/[^\"]+";\r?\n/gm, "");
    await import(moduleUrl(app));
    document.dispatchEvent(new window.Event("DOMContentLoaded"));
    await settle();

    // The notice is under the composer from the very first screen.
    const chat = document.querySelector("rag-chat");
    assert.ok(chat.classList.contains("is-empty"));
    const note = chat.querySelector(".privacy-note");
    assert.match(note.textContent, /Don't include personal details/);

    note.querySelector(".privacy-link").click();
    await settle();
    const dialog = document.querySelector("rag-privacy dialog");
    assert.ok(dialog.open);
    const text = dialog.textContent.replace(/\s+/g, " ");
    assert.match(text, /Google Gemini: Writes answers\./);
    assert.match(text, /masked before a question leaves this server/);
    assert.match(text, /no new message for 180 days are deleted automatically/);
    assert.match(text, /signed in for up to 30 days/);
    assert.match(text, /from a cache for up to 60 minutes/);
    assert.match(text, /download everything stored about you or delete your account/);
    assert.equal(dialog.querySelector("img"), null);
    assert.equal(window.pwned, undefined);

    // Settings change what it says; a failed load says so instead of showing stale details.
    dialog.querySelector(".auth-close").click();
    assert.equal(dialog.open, false);
    privacy = { ...privacy, redaction: false, chat_retention_days: 0, answer_cache_minutes: 1 };
    note.querySelector(".privacy-link").click();
    await settle();
    const changed = dialog.textContent.replace(/\s+/g, " ");
    assert.match(changed, /Chats are kept until you delete them/);
    assert.match(changed, /Questions are sent as typed/);
    assert.match(changed, /up to 1 minute\./);
    dialog.querySelector(".auth-close").click();
    privacy = null;
    note.querySelector(".privacy-link").click();
    await settle();
    assert.equal(dialog.querySelector(".privacy-status").textContent, "Could not load the privacy details. Please try again.");
    assert.ok(dialog.querySelector(".privacy-content").hidden);

    console.log = originalLog;
    console.log("# Privacy notice: shown under the composer, filled from /api/privacy, text-only, and fails visibly.");
} finally {
    console.log = originalLog;
}
