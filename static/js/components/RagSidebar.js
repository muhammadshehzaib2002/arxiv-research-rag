/**
 * Web Component for RAG Sidebar: Handles search filters and repository statistics.
 */
class RagSidebar extends HTMLElement {
    connectedCallback() {
        this.render();
        this.setupListeners();
    }

    render() {
        const icon = path => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${path}</svg>`;
        this.innerHTML = `
            <div class="sidebar-header">
                <div class="brand">
                    <span class="brand-name">arXiv RAG</span>
                    <span class="brand-tag">Research</span>
                </div>
                <button type="button" id="close-filters-btn" class="btn sidebar-mobile-close" aria-label="Close navigation and filters">
                    <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="m6 6 12 12M6 18 18 6"/></svg>
                </button>
            </div>

            <nav class="sidebar-nav" aria-label="Main">
                <button type="button" id="new-chat-btn" class="nav-btn new-chat">
                    <span class="new-chat-icon">${icon('<path d="M12 5v14M5 12h14"/>')}</span> New chat
                </button>
                <button type="button" id="nav-chat-btn" class="nav-btn active">
                    ${icon('<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>')} Chat
                </button>
                <button type="button" id="nav-eval-btn" class="nav-btn">
                    ${icon('<path d="m12 14 4-4"/><path d="M3.34 19a10 10 0 1 1 17.32 0"/>')} Evaluation
                </button>
            </nav>

            <div class="sidebar-content">
                <div class="sidebar-section-label">Search filters</div>
                <div class="filter-card">
                    <div class="control-group">
                        <label for="paper-select">Paper</label>
                        <select id="paper-select">
                            <option value="">All papers</option>
                        </select>
                    </div>

                    <div class="control-group">
                        <label for="published-after">Published on or after</label>
                        <input type="date" id="published-after" min="2010-01-01" max="2027-12-31">
                    </div>

                    <div class="control-group">
                        <div class="slider-label-row">
                            <label for="min-pages">Minimum pages</label>
                            <span id="min-pages-val">0</span>
                        </div>
                        <input type="range" id="min-pages" min="0" max="100" value="0">
                    </div>

                    <button type="button" id="clear-filters-btn" class="btn-reset">
                        ${icon('<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/>')} Reset filters
                    </button>
                </div>
            </div>

            <div class="sidebar-footer">
                <div class="stats-card">
                    <span class="stat-value" id="stats-paper-count">0 papers</span>
                    <span class="stat-sep" aria-hidden="true">·</span>
                    <span class="stat-value" id="stats-chunk-count">0 chunks</span>
                </div>
                <div class="footer-badge">
                    <span class="indicator green"></span>
                    <span id="backend-status">Connected to Gemini API</span>
                </div>
            </div>
        `;
    }

    setupListeners() {
        this.querySelector("#close-filters-btn").addEventListener("click", () => {
            this.dispatchEvent(new CustomEvent("close-filters", { bubbles: true }));
        });
        this.querySelector("#new-chat-btn").addEventListener("click", () => {
            this.dispatchEvent(new CustomEvent("new-chat", { bubbles: true }));
        });
        const select = this.querySelector("#paper-select");
        const dateInput = this.querySelector("#published-after");
        const slider = this.querySelector("#min-pages");
        const sliderVal = this.querySelector("#min-pages-val");
        const resetBtn = this.querySelector("#clear-filters-btn");
        
        const navChatBtn = this.querySelector("#nav-chat-btn");
        const navEvalBtn = this.querySelector("#nav-eval-btn");

        if (navChatBtn && navEvalBtn) {
            navChatBtn.addEventListener("click", () => {
                console.log("🧭 Sidebar: Navigated to 'Interactive Chat' view");
                navEvalBtn.classList.remove("active");
                navChatBtn.classList.add("active");
                this.dispatchEvent(new CustomEvent("nav-change", {
                    detail: { view: "chat" },
                    bubbles: true
                }));
            });

            navEvalBtn.addEventListener("click", () => {
                console.log("🧭 Sidebar: Navigated to 'RAG Triad Eval' dashboard view");
                navChatBtn.classList.remove("active");
                navEvalBtn.classList.add("active");
                this.dispatchEvent(new CustomEvent("nav-change", {
                    detail: { view: "evaluation" },
                    bubbles: true
                }));
            });
        }

        // Sync slider display value and dispatch event
        slider.addEventListener("input", (e) => {
            sliderVal.textContent = e.target.value;
            this.dispatchFilterChange();
        });

        select.addEventListener("change", () => this.dispatchFilterChange());
        dateInput.addEventListener("change", () => this.dispatchFilterChange());

        resetBtn.addEventListener("click", () => {
            select.value = "";
            dateInput.value = "";
            slider.value = 0;
            sliderVal.textContent = 0;
            
            this.dispatchEvent(new CustomEvent("filter-reset"));
            this.dispatchFilterChange();
        });
    }

    dispatchFilterChange() {
        this.dispatchEvent(new CustomEvent("filter-change", {
            detail: this.getFilters(),
            bubbles: true
        }));
    }

    /**
     * Retrieve the current state of search filters.
     * @returns {Object} Filters object
     */
    getFilters() {
        return {
            paperId: this.querySelector("#paper-select").value || null,
            publishedAfter: this.querySelector("#published-after").value || null,
            minPages: parseInt(this.querySelector("#min-pages").value) || null
        };
    }

    /**
     * Populate the dropdown select input with paper metadata.
     * @param {Array} papers List of papers.
     */
    setPapers(papers) {
        const select = this.querySelector("#paper-select");
        if (!select) return;
        
        select.innerHTML = '<option value="">All papers</option>';
        papers.forEach(paper => {
            const opt = document.createElement("option");
            opt.value = paper.paper_id;
            const truncatedTitle = paper.title.length > 55 ? paper.title.substring(0, 52) + "..." : paper.title;
            opt.textContent = truncatedTitle;
            select.appendChild(opt);
        });
    }

    /**
     * Set stats fields values.
     * @param {number} paperCount 
     * @param {number} chunkCount 
     */
    setStats(paperCount, chunkCount) {
        const statsPaperCount = this.querySelector("#stats-paper-count");
        const statsChunkCount = this.querySelector("#stats-chunk-count");
        if (statsPaperCount) statsPaperCount.textContent = `${paperCount} ${paperCount === 1 ? "paper" : "papers"}`;
        if (statsChunkCount) statsChunkCount.textContent = `${Number(chunkCount).toLocaleString()} chunks`;
    }
}

customElements.define("rag-sidebar", RagSidebar);
export default RagSidebar;
