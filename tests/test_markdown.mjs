import assert from "node:assert/strict";
import { helpersUrl } from "./browser_modules.mjs";

const { formatMarkdown } = await import(helpersUrl);
const answer = formatMarkdown(`## AR-RAG

An explanation with **strong evidence** and \`inline code\`.

---
### Key features
1. **Patch retrieval**

   Supporting paragraph with [Source 1, Source 3, Knowledge Graph].

2. **Dynamic generation**
   - Retrieve references
   - Generate patches using $k$-nearest neighbors.

--
> Evidence from the paper.

| Method | Result |
| --- | --- |
| AR-RAG | Improved |
`);
assert.match(answer, /<h2>AR-RAG<\/h2>/);
assert.match(answer, /<h3>Key features<\/h3>/);
assert.equal((answer.match(/<ol>/g) || []).length, 1);
assert.match(answer, /<ul>/);
assert.doesNotMatch(answer, /<hr>|<p>--<\/p>/);
assert.match(answer, /<table>/);
assert.match(answer, /<blockquote>/);
assert.match(answer, /data-source-index="1"/);
assert.match(answer, /data-source-index="3"/);
assert.match(answer, /class="graph-reference"/);
assert.match(answer, /class="katex"/);
assert.doesNotMatch(answer, /###|onclick=|\$k\$/);
assert.match(formatMarkdown("[1] [Source 2] [Sources 3, 4]"), /data-source-index="4"/);
assert.doesNotMatch(formatMarkdown("[2026]"), /citation-link/);
const code = formatMarkdown('```text\n### Heading\n--\n[Source 1]\n$k$\n<script>alert(1)</script>\n```');
assert.match(code, /<pre><code/);
assert.doesNotMatch(code, /<h3>|<hr>|citation-link|class="katex"|<script>/);
assert.match(code, /\[Source 1\]/);
assert.match(code, /\n--\n/);
assert.match(formatMarkdown("The cost is $5 and $10."), /\$5 and \$10/);
assert.match(formatMarkdown("Loss -- training"), /Loss -- training/);
assert.match(formatMarkdown("\\(k\\)-NN"), /class="katex"/);
assert.match(formatMarkdown("$$\nx^2 = 4\n$$"), /class="math-block"/);
assert.equal(formatMarkdown("Before\n\n--\nAfter"), "<p>Before</p>\n<p>After</p>\n");
assert.match(formatMarkdown("Before\n\n$$x=1$$\nAfter"), /math-block[\s\S]*<p>After<\/p>/);

const malicious = formatMarkdown(`<img src=x onerror="alert(1)"><script>alert(1)</script>

[bad](javascript:alert(1)) [encoded](javascript&#58;alert(1)) [data](data:text/html,attack)

![remote image](https://example.com/track.png)

$\\href{javascript:alert(1)}{click}$
`);
assert.doesNotMatch(malicious, /<script|<img|<iframe|<svg|href="javascript:|href="data:|onclick=/i);
assert.match(malicious, /&lt;img/);
const link = formatMarkdown("[Paper](https://arxiv.org/abs/1234.56789)");
assert.match(link, /rel="noopener noreferrer"/);
assert.match(link, /target="_blank"/);
console.log("Markdown structure, citations, equations, code preservation, and unsafe-content checks passed.");
