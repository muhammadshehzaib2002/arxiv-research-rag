import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";

const source = await readFile(new URL("../static/js/services/api.js", import.meta.url), "utf8");
const api = await import(`data:text/javascript;base64,${Buffer.from(source).toString("base64")}`);
const encoder = new TextEncoder();
const line = event => JSON.stringify(event) + "\n";
let finish;
const received = [];
globalThis.fetch = async () => new Response(new ReadableStream({ start(controller) {
    const bytes = encoder.encode(line({ type: "status", stage: "writing_local_answer" }) +
        line({ type: "sources", sources: [{ index: 1, title: "Paper" }] }) +
        line({ type: "delta", text: "Research 🔬 " }));
    // Break JSON lines and a multibyte character at network packet boundaries.
    for (let index = 0; index < bytes.length; index++) controller.enqueue(bytes.slice(index, index + 1));
    finish = () => {
        controller.enqueue(encoder.encode(line({ type: "delta", text: "answer" }) +
            line({ type: "result", answer: "Research 🔬 answer", sources: [{ index: 1, title: "Paper" }] })));
        controller.close();
    };
} }));
let resolved = false;
const pending = api.queryRAG({ query: "Explain research" }, stage => received.push(stage),
    event => received.push(event)).then(result => { resolved = true; return result; });
for (let i = 0; i < 20 && received.length < 3; i++) await new Promise(resolve => setImmediate(resolve));
assert.equal(resolved, false);
assert.equal(received[0], "writing_local_answer");
assert.equal(received[1].sources[0].title, "Paper");
assert.equal(received[2].text, "Research 🔬 ");
finish();
assert.equal((await pending).answer, "Research 🔬 answer");
assert.equal(received[3].text, "answer");

let cancelled = false;
globalThis.fetch = async () => new Response(new ReadableStream({ start(controller) {
    controller.enqueue(encoder.encode(line({ type: "delta", text: "Partial" }) +
        line({ type: "error", message: "Stream interrupted" })));
}, cancel() { cancelled = true; } }));
await assert.rejects(api.queryRAG({ query: "Explain research" }), /Stream interrupted/);
assert.equal(cancelled, true, "An error must stop consuming the connection.");
globalThis.fetch = async () => new Response(line({ type: "delta", text: "Partial" }));
await assert.rejects(api.queryRAG({ query: "Explain research" }), /ended before an answer/);
console.log("Incremental answer delivery, split UTF-8/JSON decoding, interruptions, and reader cleanup passed.");
