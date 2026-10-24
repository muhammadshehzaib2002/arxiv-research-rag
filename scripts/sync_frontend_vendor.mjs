import { copyFile, cp, mkdir, readFile, writeFile } from "node:fs/promises";

const root = new URL("../", import.meta.url);
const vendor = new URL("static/vendor/", root);
await mkdir(vendor, { recursive: true });
const files = [
    ["markdown-it/dist/browser/markdown-it.esm.min.mjs", "markdown-it.mjs"],
    ["markdown-it/LICENSE", "markdown-it.LICENSE"],
    ["katex/dist/katex.mjs", "katex.mjs"],
    ["katex/dist/katex.min.css", "katex.min.css"],
    ["katex/LICENSE", "katex.LICENSE"],
];
for (const [source, destination] of files) {
    const sourceUrl = new URL(`node_modules/${source}`, root);
    if (destination.endsWith(".mjs")) {
        const bundle = (await readFile(sourceUrl, "utf8")).replace(/^\/\/# sourceMappingURL=.*$/gm, "");
        await writeFile(new URL(destination, vendor), bundle.trimEnd() + "\n");
    } else {
        await copyFile(sourceUrl, new URL(destination, vendor));
    }
}
await cp(new URL("node_modules/katex/dist/fonts/", root), new URL("fonts/", vendor), { recursive: true });
const dependencies = JSON.parse(await readFile(new URL("package.json", root), "utf8")).dependencies;
await writeFile(new URL("README.md", vendor), `# Frontend rendering dependencies\n\nSelf-hosted browser assets, copied by \`npm run vendor:sync\`.\n\n- markdown-it ${dependencies["markdown-it"]} (MIT)\n- KaTeX ${dependencies.katex} (MIT)\n\nInstall the locked dependencies with \`npm ci --ignore-scripts\` before regenerating.\nLicense notices are included alongside the bundles.\n`);
console.log("Synchronized pinned Markdown and math assets.");
