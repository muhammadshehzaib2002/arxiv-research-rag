import { formatRelevanceScore, escapeHTML, safeExternalUrl } from "../utils/helpers.js?v=20261025-reading";

/**
 * Web Component for slide-out Sources panel.
 */
class RagSources extends HTMLElement {
    connectedCallback() {
        this.render();
        this.setupListeners();
    }

    render() {
        this.innerHTML = `
            <div class="panel-header">
                <div><h3>Sources</h3><p id="sources-summary">Evidence behind the answer</p></div>
                <button id="close-sources-btn" class="btn source-close" aria-label="Close sources" title="Close sources">
                    <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="m6 6 12 12M6 18 18 6"/></svg>
                    <span>Close</span>
                </button>
            </div>
            <div class="panel-content" id="sources-container">
                <div class="empty-state">
                    <i data-lucide="library"></i>
                    <p>Sources retrieved for your last query will appear here.</p>
                </div>
            </div>
        `;

        this.setAttribute("role", "complementary");
        this.setAttribute("aria-label", "Research sources");
        this.toggle(false);

        if (window.lucide) {
            window.lucide.createIcons();
        }
    }

    setupListeners() {
        const closeBtn = this.querySelector("#close-sources-btn");
        closeBtn.addEventListener("click", () => {
            this.dispatchEvent(new CustomEvent("close-sources", {
                bubbles: true
            }));
        });
        this._handleEscape = event => {
            if (event.key === "Escape" && this.classList.contains("open")) closeBtn.click();
        };
        document.addEventListener("keydown", this._handleEscape);
    }

    disconnectedCallback() {
        document.removeEventListener("keydown", this._handleEscape);
    }

    /**
     * Populate and render sources metadata.
     * @param {Array} sources List of sources from the backend.
     */
    setSources(sources) {
        const container = this.querySelector("#sources-container");
        if (!container) return;
        this.sourceCards = new Map();
        const groups = new Map();
        for (const source of sources || []) {
            const url = safeExternalUrl(source.pdf_url);
            const key = source.paper_id ? `paper:${source.paper_id}` : url !== "#" ? `url:${url.split("#")[0]}` : `source:${source.index}`;
            if (!groups.has(key)) groups.set(key, []);
            groups.get(key).push(source);
        }
        const summary = this.querySelector("#sources-summary");
        if (summary) summary.textContent = groups.size ? `${groups.size} ${groups.size === 1 ? "paper" : "papers"} · ${sources.length} supporting ${sources.length === 1 ? "passage" : "passages"}` : "Evidence behind the answer";

        if (!sources || sources.length === 0) {
            container.innerHTML = `
                <div class="empty-state">
                    <i data-lucide="library"></i>
                    <p>No sources retrieved for this query.</p>
                </div>
            `;
            if (window.lucide) {
                window.lucide.createIcons();
            }
            return;
        }

        container.innerHTML = "";
        groups.forEach(passages => {
            const src = passages.reduce((best, source) =>
                (source.relevance_score ?? -1) > (best.relevance_score ?? -1) ? source : best);
            const card = document.createElement("div");
            card.className = "source-card";
            card.id = `source-card-${passages[0].index}`;
            for (const passage of passages) this.sourceCards.set(Number(passage.index), card);

            const relevanceLabel = formatRelevanceScore(src);
            const pages = [...new Set(passages.map(p => p.page_start).filter(Boolean))].sort((a, b) => a - b);
            const location = pages.length ? `${pages.length === 1 ? "Page" : "Pages"} ${pages.join(", ")}`
                : src.is_live_mcp ? "Live abstract" : "Page location unavailable";
            const authors = Array.isArray(src.authors) ? src.authors.join(", ") : src.authors || "Authors unavailable";
            const warnings = [...new Set(passages.map(p => p.extraction_warning).filter(Boolean))];

            card.innerHTML = `
                <span class="source-idx">${passages.length > 1 ? "Sources" : "Source"} ${passages.map(p => `[${escapeHTML(p.index)}]`).join(" ")}</span>
                <h4>${escapeHTML(src.title || "Untitled paper")}</h4>
                <div class="source-authors">${escapeHTML(authors)}</div>
                <div class="source-location">${escapeHTML(location)}</div>
                ${warnings.map(warning => `<div class="source-authors">${escapeHTML(warning)}</div>`).join("")}
                <div class="source-footer">
                    <div class="score-badge" title="Highest passage retrieval relevance; not answer confidence.">
                        ${relevanceLabel}
                    </div>
                    <a href="${escapeHTML(safeExternalUrl(src.pdf_url))}" target="_blank" rel="noopener noreferrer" class="pdf-link">
                        Open paper <span aria-hidden="true">↗</span>
                    </a>
                </div>
            `;
            container.appendChild(card);
        });

        if (window.lucide) {
            window.lucide.createIcons();
        }
    }

    /**
     * Open or close the sidebar.
     * @param {boolean} open True to open, false to close.
     */
    toggle(open) {
        if (open) {
            this.classList.add("open");
        } else {
            this.classList.remove("open");
        }
        this.inert = !open;
        this.setAttribute("aria-hidden", String(!open));
    }

    /**
     * Find and scroll to a specific source card, highlighting it temporarily.
     * @param {number} index Source index.
     * @param {Function} showToastCallback Callback to show feedback toast.
     */
    highlightSource(index, showToastCallback) {
        // First ensure panel is open
        this.toggle(true);

        // Clear previous highlights
        this.querySelectorAll(".source-card").forEach(c => c.classList.remove("highlighted"));

        // Find card
        const targetCard = this.sourceCards?.get(Number(index)) || this.querySelector(`#source-card-${index}`);
        if (targetCard) {
            targetCard.classList.add("highlighted");
            targetCard.scrollIntoView({ behavior: "smooth", block: "center" });

            // Flash effect
            setTimeout(() => {
                targetCard.classList.remove("highlighted");
            }, 3000);
        } else if (showToastCallback) {
            showToastCallback(`Source details [${index}] not found in this response.`, "warning");
        }
    }
}

customElements.define("rag-sources", RagSources);
export default RagSources;
