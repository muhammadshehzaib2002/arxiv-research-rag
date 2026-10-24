import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";

const moduleUrl = text => `data:text/javascript;base64,${Buffer.from(text).toString("base64")}`;
const source = await readFile(new URL("../static/js/services/api.js", import.meta.url), "utf8");
const appSource = await readFile(new URL("../static/js/app.js", import.meta.url), "utf8");
const evaluationSource = await readFile(new URL("../static/js/components/RagEvaluation.js", import.meta.url), "utf8");
const apiImport = text => text.match(/from "([^\"]*services\/api\.js[^\"]*)"/)[1];
assert.equal(new URL(apiImport(appSource), "https://example.com/static/js/app.js").href,
    new URL(apiImport(evaluationSource), "https://example.com/static/js/components/RagEvaluation.js").href,
    "Chat and evaluation must load the same API module to share login state.");

const dialogs = [];
globalThis.document = {
    body: { appendChild() {} },
    createElement(tag) {
        assert.equal(tag, "dialog");
        const form = {};
        const input = { value: "test-hosted-token" };
        const cancel = {};
        return {
            setAttribute() {},
            querySelector: selector => ({ form, input, "#cancel-auth": cancel }[selector]),
            remove() {},
            showModal() { dialogs.push(this); },
        };
    },
};
const originalLog = console.log;
console.log = () => {};
try {
    const publicApi = await import(moduleUrl(source + "\n// public research test"));
    globalThis.fetch = async (url, options) => {
        assert.equal(options.headers.has("Authorization"), false);
        if (url === "/api/query/stream") return new Response(JSON.stringify({
            type: "result", answer: "Public research answer", sources: [],
        }) + "\n");
        return Response.json(url === "/api/papers" ? [] : { papers: 2, chunks: 20 });
    };
    await Promise.all([publicApi.fetchPapers(), publicApi.fetchStats()]);
    assert.equal((await publicApi.queryRAG({ query: "Explain retrieval" })).answer, "Public research answer");
    assert.equal(dialogs.length, 0, "Public browsing and chat must not open an access dialog.");

    const unavailable = await import(moduleUrl(source + "\n// configuration test"));
    globalThis.fetch = async () => Response.json({ detail: "Hosted API access requires RAG_API_TOKEN." }, { status: 503 });
    for (const call of [unavailable.fetchPapers, unavailable.fetchStats, unavailable.fetchLatestEval,
        unavailable.fetchEvalHistory, unavailable.runEval, () => unavailable.queryRAG({ query: "hello" })]) {
        await assert.rejects(call, error => error.status === 503 &&
            /Set RAG_API_TOKEN on the server and restart/.test(error.message));
    }
    assert.equal(dialogs.length, 0, "A missing server token cannot be repaired by prompting the visitor.");

    globalThis.fetch = async () => new Response("<html>upstream unavailable</html>", { status: 502 });
    await assert.rejects(unavailable.fetchPapers, { message: "API request failed (502).", status: 502 });
    globalThis.fetch = async () => Response.json({ detail: "Research service is busy. Please try again shortly." }, { status: 503 });
    await assert.rejects(unavailable.fetchPapers, { message: "Research service is busy. Please try again shortly.", status: 503 });

    const api = await import(moduleUrl(source + "\n// concurrent login test"));
    let finishLateUnauthorized;
    const requests = [];
    globalThis.fetch = async (url, options) => {
        const authorization = options.headers.get("Authorization");
        requests.push({ url, authorization });
        if (!authorization) {
            if (url === "/api/eval/history") {
                return new Promise(resolve => { finishLateUnauthorized = () => resolve(Response.json(
                    { detail: "Authentication required." }, { status: 401 })); });
            }
            return Response.json({ detail: "Authentication required." }, { status: 401 });
        }
        assert.equal(authorization, "Bearer test-hosted-token");
        return Response.json(url === "/api/eval/latest" ? { status: "no_runs_yet" } : []);
    };
    const papers = api.fetchPapers();
    const latest = api.fetchLatestEval();
    const history = api.fetchEvalHistory();
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(dialogs.length, 1, "Concurrent startup requests should open only one login dialog.");
    dialogs[0].querySelector("form").onsubmit({ preventDefault() {} });
    await Promise.all([papers, latest]);
    finishLateUnauthorized();
    await history;
    assert.equal(dialogs.length, 1, "A delayed 401 must reuse the token already entered.");
    assert.equal(requests.length, 6);
    await api.fetchStats();
    assert.equal(requests.at(-1).authorization, "Bearer test-hosted-token");

    const rejected = await import(moduleUrl(source + "\n// invalid token test"));
    globalThis.fetch = async () => Response.json({ detail: "Authentication required." }, { status: 401 });
    const attempt = rejected.fetchPapers();
    const checkedAttempt = assert.rejects(attempt, { message: "Authentication required.", status: 401 });
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(dialogs.length, 2);
    dialogs[1].querySelector("form").onsubmit({ preventDefault() {} });
    await checkedAttempt;
    assert.equal(dialogs.length, 2, "A rejected token must fail without a retry loop.");

    const admin = await import(moduleUrl(source + "\n// administration prompt test"));
    const adminAttempt = admin.fetchLatestEval();
    const checkedAdminAttempt = assert.rejects(adminAttempt, { status: 401 });
    await new Promise(resolve => setImmediate(resolve));
    assert.match(dialogs[2].innerHTML, /Administrator access/);
    assert.equal(dialogs[2].className, "access-dialog");
    dialogs[2].querySelector("form").onsubmit({ preventDefault() {} });
    await checkedAdminAttempt;
} finally {
    console.log = originalLog;
}
console.log("Hosted setup errors, shared authentication, concurrent login, and rejected tokens: all checks passed.");
