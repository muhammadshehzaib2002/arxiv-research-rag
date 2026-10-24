import { readFile } from "node:fs/promises";

// Give browser-only vendor imports absolute URLs when testing via data modules.
const helpersFile = new URL("../static/js/utils/helpers.js", import.meta.url);
const source = (await readFile(helpersFile, "utf8")).replace(/from "(\.\.\/\.\.\/vendor\/[^\"]+)"/g,
    (_, path) => `from ${JSON.stringify(new URL(path, helpersFile).href)}`);
export const helpersUrl = `data:text/javascript;base64,${Buffer.from(source).toString("base64")}`;
