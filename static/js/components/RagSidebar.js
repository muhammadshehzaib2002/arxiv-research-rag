const icon = path => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${path}</svg>`;
const ICONS = {
    plus: '<path d="M12 5v14M5 12h14"/>',
    chat: '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>',
    gauge: '<path d="m12 14 4-4"/><path d="M3.34 19a10 10 0 1 1 17.32 0"/>',
    reset: '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/>',
    chevron: '<path d="m9 18 6-6-6-6"/>',
    pencil: '<path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4Z"/>',
    trash: '<path d="M3 6h18M8 6V4h8v2M19 6l-1 14H6L5 6"/>',
    signOut: '<path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4M16 17l5-5-5-5M21 12H9"/>',
    settings: '<circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.8-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.8 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.8.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.8V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z"/>'
};

/**
 * Web Component for the sidebar: navigation, saved chats, search filters, account and corpus stats.
 * Chat titles are typed by users, so they are only ever inserted as text.
 */
class RagSidebar extends HTMLElement {
    connectedCallback() {
        this.user = null;
        this.conversations = [];
        this.activeConversation = null;
        this.render();
        this.setupListeners();
        this.renderAccount();
        this.renderConversations();
    }

    render() {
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
                    <span class="new-chat-icon">${icon(ICONS.plus)}</span> New chat
                </button>
                <button type="button" id="nav-chat-btn" class="nav-btn active">${icon(ICONS.chat)} Chat</button>
                <button type="button" id="nav-eval-btn" class="nav-btn">${icon(ICONS.gauge)} Evaluation</button>
            </nav>

            <div class="sidebar-content">
                <details class="sidebar-filters" id="sidebar-filters">
                    <summary class="sidebar-section-label">
                        <span>Search filters</span><span class="filters-active-dot" aria-hidden="true"></span>
                        <span class="summary-chevron">${icon(ICONS.chevron)}</span>
                    </summary>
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

                        <button type="button" id="clear-filters-btn" class="btn-reset">${icon(ICONS.reset)} Reset filters</button>
                    </div>
                </details>

                <section class="recents" aria-labelledby="recents-label">
                    <h2 class="sidebar-section-label" id="recents-label">Recents</h2>
                    <ul class="recent-list" id="recent-chats"></ul>
                    <div class="recents-note" id="recents-note"></div>
                </section>
            </div>

            <div class="sidebar-footer">
                <div class="corpus-line">
                    <span class="indicator green"></span>
                    <span id="backend-status">Connected to Gemini API</span>
                </div>
                <div class="stats-card">
                    <span class="stat-value" id="stats-paper-count">0 papers</span>
                    <span class="stat-sep" aria-hidden="true">·</span>
                    <span class="stat-value" id="stats-chunk-count">0 chunks</span>
                </div>
                <div class="account" id="account-area"></div>
            </div>
        `;
    }

    emit(name, detail = {}) {
        this.dispatchEvent(new CustomEvent(name, { detail, bubbles: true }));
    }

    setupListeners() {
        this.querySelector("#close-filters-btn").addEventListener("click", () => this.emit("close-filters"));
        this.querySelector("#new-chat-btn").addEventListener("click", () => this.emit("new-chat"));
        const select = this.querySelector("#paper-select");
        const dateInput = this.querySelector("#published-after");
        const slider = this.querySelector("#min-pages");
        const sliderVal = this.querySelector("#min-pages-val");
        const resetBtn = this.querySelector("#clear-filters-btn");
        const navChatBtn = this.querySelector("#nav-chat-btn");
        const navEvalBtn = this.querySelector("#nav-eval-btn");

        navChatBtn.addEventListener("click", () => {
            navEvalBtn.classList.remove("active");
            navChatBtn.classList.add("active");
            this.emit("nav-change", { view: "chat" });
        });
        navEvalBtn.addEventListener("click", () => {
            navChatBtn.classList.remove("active");
            navEvalBtn.classList.add("active");
            this.emit("nav-change", { view: "evaluation" });
        });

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

        // Saved chats: open, rename and delete by event delegation.
        this.querySelector("#recent-chats").addEventListener("click", event => {
            const item = event.target.closest(".recent-item");
            if (!item || item.classList.contains("editing")) return;
            const action = event.target.closest("[data-action]")?.dataset.action;
            if (action === "rename") this.startRename(item);
            else if (action === "delete") this.emit("delete-conversation", { id: item.dataset.id, title: item.title });
            else if (event.target.closest(".recent-open")) this.emit("open-conversation", { id: item.dataset.id });
        });
        this.addEventListener("click", event => {
            const action = event.target.closest("[data-account-action]")?.dataset.accountAction;
            if (action) this.emit(action);
        });
    }

    dispatchFilterChange() {
        const filters = this.getFilters();
        this.querySelector("#sidebar-filters").classList.toggle("has-filters",
            Boolean(filters.paperId || filters.publishedAfter || filters.minPages));
        this.emit("filter-change", filters);
    }

    /** @returns {Object} The current search filters. */
    getFilters() {
        return {
            paperId: this.querySelector("#paper-select").value || null,
            publishedAfter: this.querySelector("#published-after").value || null,
            minPages: parseInt(this.querySelector("#min-pages").value) || null
        };
    }

    /** Show the signed-in user (or a sign-in prompt) and their saved chats. */
    setUser(user) {
        this.user = user || null;
        if (!this.user) this.conversations = [];
        this.renderAccount();
        this.renderConversations();
    }

    setConversations(conversations, activeId = this.activeConversation) {
        this.conversations = conversations || [];
        this.activeConversation = activeId;
        this.renderConversations();
    }

    setActiveConversation(id) {
        this.activeConversation = id;
        for (const item of this.querySelectorAll(".recent-item")) {
            const active = item.dataset.id === id;
            item.classList.toggle("active", active);
            if (active) item.querySelector(".recent-open").setAttribute("aria-current", "page");
            else item.querySelector(".recent-open").removeAttribute("aria-current");
        }
    }

    renderAccount() {
        const area = this.querySelector("#account-area");
        area.replaceChildren();
        if (!this.user) {
            const button = document.createElement("button");
            button.type = "button";
            button.className = "account-btn";
            button.dataset.accountAction = "sign-in";
            button.innerHTML = `<span class="avatar avatar-empty" aria-hidden="true"></span><span>Sign in</span>`;
            area.appendChild(button);
            return;
        }
        const row = document.createElement("div");
        row.className = "account-row";
        const avatar = document.createElement("span");
        avatar.className = "avatar";
        avatar.setAttribute("aria-hidden", "true");
        avatar.textContent = this.user.email.charAt(0).toUpperCase();
        const email = document.createElement("span");
        email.className = "account-email";
        email.textContent = this.user.email;
        email.title = this.user.email;
        const signOut = document.createElement("button");
        signOut.type = "button";
        signOut.className = "icon-btn";
        signOut.dataset.accountAction = "sign-out";
        signOut.setAttribute("aria-label", "Sign out");
        signOut.title = "Sign out";
        signOut.innerHTML = icon(ICONS.signOut);
        const settings = document.createElement("button");
        settings.type = "button";
        settings.className = "icon-btn";
        settings.dataset.accountAction = "account";
        settings.setAttribute("aria-label", "Account and data");
        settings.title = "Account and data";
        settings.innerHTML = icon(ICONS.settings);
        row.append(avatar, email, settings, signOut);
        area.appendChild(row);
    }

    renderConversations() {
        const list = this.querySelector("#recent-chats");
        const note = this.querySelector("#recents-note");
        list.replaceChildren();
        note.replaceChildren();
        if (!this.user) {
            const text = document.createElement("p");
            text.textContent = "You can chat without an account. Sign in to save your chats and come back to them later.";
            const button = document.createElement("button");
            button.type = "button";
            button.className = "btn btn-secondary";
            button.dataset.accountAction = "sign-in";
            button.textContent = "Sign in to save chats";
            note.append(text, button);
            return;
        }
        if (!this.conversations.length) {
            const text = document.createElement("p");
            text.textContent = "Your saved chats will appear here.";
            note.appendChild(text);
            return;
        }
        for (const conversation of this.conversations) {
            const item = document.createElement("li");
            item.className = "recent-item";
            item.dataset.id = conversation.id;
            item.title = conversation.title;
            const open = document.createElement("button");
            open.type = "button";
            open.className = "recent-open";
            open.textContent = conversation.title;
            const actions = document.createElement("div");
            actions.className = "recent-actions";
            for (const [action, label, path] of [["rename", "Rename", ICONS.pencil], ["delete", "Delete", ICONS.trash]]) {
                const button = document.createElement("button");
                button.type = "button";
                button.className = "recent-action";
                button.dataset.action = action;
                button.setAttribute("aria-label", `${label} chat: ${conversation.title}`);
                button.title = label;
                button.innerHTML = icon(path);
                actions.appendChild(button);
            }
            item.append(open, actions);
            list.appendChild(item);
        }
        this.setActiveConversation(this.activeConversation);
    }

    /** Edit a chat title in place: Enter or leaving the field saves, Escape cancels. */
    startRename(item) {
        const original = item.title;
        const input = document.createElement("input");
        input.type = "text";
        input.className = "recent-rename";
        input.value = original;
        input.maxLength = 200;
        input.setAttribute("aria-label", "Chat title");
        item.classList.add("editing");
        item.prepend(input);
        input.focus();
        input.select();
        let done = false;
        const finish = save => {
            if (done) return;
            done = true;
            const title = input.value.trim();
            input.remove();
            item.classList.remove("editing");
            if (save && title && title !== original) {
                item.title = title;
                item.querySelector(".recent-open").textContent = title;
                this.emit("rename-conversation", { id: item.dataset.id, title, previous: original });
            }
            item.querySelector(".recent-open").focus();
        };
        input.addEventListener("keydown", event => {
            if (event.key === "Enter") { event.preventDefault(); finish(true); }
            if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); finish(false); }
        });
        input.addEventListener("blur", () => finish(true));
    }

    /**
     * Populate the paper selector.
     * @param {Array} papers List of papers.
     */
    setPapers(papers) {
        const select = this.querySelector("#paper-select");
        if (!select) return;
        select.innerHTML = '<option value="">All papers</option>';
        papers.forEach(paper => {
            const opt = document.createElement("option");
            opt.value = paper.paper_id;
            opt.textContent = paper.title.length > 55 ? paper.title.substring(0, 52) + "..." : paper.title;
            select.appendChild(opt);
        });
    }

    /**
     * Show corpus size.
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
