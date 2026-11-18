import { formatMarkdown } from "../utils/helpers.js?v=20261119-ui";

const AGENT_LABELS = {
    planner: "Breaking the question into focused sub-questions",
    retriever: "Searching saved papers",
    guardrail: "Checking that the evidence is relevant",
    analyst: "Reading the papers: methods, results and limitations",
    comparator: "Comparing approaches across papers",
    gap_finder: "Looking for open questions and research gaps",
    writer: "Writing the report with citations",
    citation_checker: "Checking claims against the cited papers"
};

/**
 * Web Component for RAG Chat interface.
 */
class RagChat extends HTMLElement {
    connectedCallback() {
        this.render();
        this.setupListeners();
    }

    render() {
        const hour = new Date().getHours();
        const greeting = hour >= 5 && hour < 12 ? "Good morning" : hour >= 12 && hour < 18 ? "Good afternoon" : "Good evening";
        const icon = path => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${path}</svg>`;
        const suggestions = [
            ["Explain AR-RAG", "What is Autoregressive Retrieval Augmentation (AR-RAG)?", '<path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/><path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/>'],
            ["How Ragas scores RAG", "How does the Ragas framework evaluate RAG pipelines?", '<path d="M3 3v18h18"/><path d="m7 15 4-4 3 3 5-6"/>'],
            ["Retrieval security threats", "What are the main security threats in retrieval stages?", '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>']
        ];
        this.classList.add("is-empty");
        this.innerHTML = `
            <header class="chat-header">
                <div class="chat-title-info">
                    <h2>Research chat</h2>
                    <p>Answers grounded in the indexed arXiv papers</p>
                </div>
                <button id="toggle-sources-btn" class="btn sources-toggle" title="View sources" aria-label="View sources" aria-expanded="false" aria-controls="sources-panel">
                    <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Z"/><path d="M14 2v6h6M8 13h8M8 17h6"/></svg>
                    <span>Sources</span><span class="source-count" id="source-badge">0</span>
                </button>
            </header>

            <section class="message-feed" id="message-feed">
                <div class="welcome-card" id="welcome-card">
                    <h2 class="greeting">
                        <svg class="greeting-mark" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 4h6a4 4 0 0 1 4 4v13a3 3 0 0 0-3-3H2z"/><path d="M22 4h-6a4 4 0 0 0-4 4v13a3 3 0 0 1 3-3h7z"/></svg>
                        <span>${greeting}</span>
                    </h2>
                </div>
            </section>

            <footer class="input-panel">
                <form id="chat-form" class="input-form">
                    <div class="composer">
                        <textarea id="chat-input" placeholder="How can I help with your research?" rows="1" required aria-label="Your question"></textarea>
                        <div class="composer-toolbar">
                            <label class="mode-chip" title="Plans sub-questions, compares papers, finds research gaps and checks citations">
                                <input type="checkbox" id="deep-research-toggle" aria-describedby="deep-research-hint">
                                <svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5M11 8v6M8 11h6"/></svg>
                                <span>Deep research</span>
                            </label>
                            <button type="submit" class="send-btn" id="send-btn" aria-label="Send question" title="Send question">
                                <svg viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 19V5M5 12l7-7 7 7"/></svg>
                            </button>
                        </div>
                    </div>
                    <div class="composer-hint">
                        <span id="deep-research-hint" class="mode-hint">Deep research plans sub-questions, compares papers, finds research gaps and checks citations. Takes about a minute.</span>
                        <span class="disclaimer">Answers can be wrong. Check them against the cited sources.</span>
                        <span class="privacy-note">Questions are sent to outside AI services. Don't include personal details. <button type="button" class="link-btn privacy-link">Privacy &amp; data</button></span>
                    </div>
                </form>
                <div class="suggestions" role="group" aria-label="Example questions">
                    ${suggestions.map(([label, prompt, path]) =>
                        `<button type="button" class="suggestion-chip" data-prompt="${prompt}" title="${prompt}">${icon(path)}${label}</button>`).join("")}
                </div>
            </footer>
        `;
    }

    setupListeners() {
        const chatForm = this.querySelector("#chat-form");
        const chatInput = this.querySelector("#chat-input");
        const toggleSourcesBtn = this.querySelector("#toggle-sources-btn");

        // Toggle sources event
        toggleSourcesBtn.addEventListener("click", () => {
            this.dispatchEvent(new CustomEvent("toggle-sources", {
                bubbles: true
            }));
        });

        // Grow the input with its text, up to the CSS max-height, instead of scrolling one line.
        const autoGrow = () => {
            chatInput.style.height = "auto";
            chatInput.style.height = `${chatInput.scrollHeight}px`;
        };
        chatInput.addEventListener("input", autoGrow);

        // Click on suggestion buttons
        this.querySelectorAll(".suggestion-chip").forEach(btn => {
            btn.addEventListener("click", () => {
                chatInput.value = btn.dataset.prompt;
                autoGrow();
                chatInput.focus();
            });
        });

        this.querySelector(".privacy-link").addEventListener("click", () => {
            this.dispatchEvent(new CustomEvent("open-privacy", { bubbles: true }));
        });

        // Submit query event
        chatForm.addEventListener("submit", (e) => {
            e.preventDefault();
            this.handleQuerySubmit();
        });

        // Key down submit on Enter key without shift key
        chatInput.addEventListener("keydown", (e) => {
            if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                this.handleQuerySubmit();
            }
        });
    }

    handleQuerySubmit() {
        if (this.isBusy) return;
        const chatInput = this.querySelector("#chat-input");
        const query = chatInput.value.trim();
        if (!query) return;

        // Reset input
        this.resetInput();

        // Leave the centred greeting layout once the conversation starts.
        this.classList.remove("is-empty");

        // Dispatch submit event
        this.dispatchEvent(new CustomEvent("query-submit", {
            detail: { query, deepResearch: this.querySelector("#deep-research-toggle").checked },
            bubbles: true
        }));
    }

    resetInput() {
        const chatInput = this.querySelector("#chat-input");
        chatInput.value = "";
        chatInput.style.height = "auto";
    }

    /** Clear the conversation and return to the greeting screen. */
    reset() {
        for (const wrapper of this.querySelectorAll("#message-feed .message-wrapper")) {
            clearInterval(wrapper.timer);
            wrapper.remove();
        }
        this.classList.add("is-empty");
        this.setTitle(null);
        this.resetInput();
        this.updateSourceBadgeCount(0);
        this.setSourcesExpanded(false);
        this.querySelector("#chat-input").focus();
    }

    /** Show a chat's title in the header; null restores the default. */
    setTitle(title) {
        this.querySelector(".chat-title-info h2").textContent = title || "Research chat";
    }

    /** Replace the feed with a saved conversation's messages. */
    showConversation(conversation) {
        this.reset();
        this.setTitle(conversation.title);
        for (const message of conversation.messages || []) {
            if (message.role === "user") {
                this.appendMessage(message.content, "user");
            } else {
                const wrapper = this.appendMessage(message.content, "ai", message.sources || []);
                if (message.verification) this.appendVerification(wrapper, message.verification);
            }
        }
        if (conversation.messages?.length) this.classList.remove("is-empty");
        this.scrollToBottom();
    }

    setBusy(busy) {
        this.isBusy = busy;
        this.querySelector("#chat-input").disabled = busy;
        this.querySelector("#send-btn").disabled = busy;
        this.querySelector("#deep-research-toggle").disabled = busy;
        this.querySelector("#chat-form").setAttribute("aria-busy", String(busy));
    }

    /** Show the planner's sub-questions in the thinking panel, under the planner step. */
    showResearchPlan(id, subQuestions) {
        const wrapper = this.activeThinking(id);
        if (!wrapper || !subQuestions?.length) return;
        wrapper.plan = subQuestions;
        wrapper.querySelector(".research-plan")?.remove();
        const plan = document.createElement("div");
        plan.className = "research-plan";
        const heading = document.createElement("p");
        heading.textContent = "Research plan";
        const list = document.createElement("ol");
        for (const question of subQuestions) {
            const item = document.createElement("li");
            item.textContent = question;
            list.appendChild(item);
        }
        plan.append(heading, list);
        const planner = this.findStep(wrapper, "planner");
        (planner?.querySelector(".step-content") || wrapper.querySelector(".thinking-body")).appendChild(plan);
        this.scrollToBottom();
    }

    /** Placeholder shown while the citation checker runs after the report has streamed. */
    setVerificationPending(wrapper) {
        if (!wrapper || wrapper.querySelector(".verification-note")) return;
        const note = document.createElement("div");
        note.className = "verification-note pending";
        note.setAttribute("role", "status");
        note.textContent = "Checking the report's claims against the cited papers...";
        this.insertNote(wrapper, note);
    }

    /** Notes sit between the answer and its action row. */
    insertNote(wrapper, note) {
        wrapper.insertBefore(note, wrapper.querySelector(".message-actions"));
    }

    /**
     * Show the citation checker's result under a research report.
     * Claims come from the model, so they are only ever inserted as text.
     */
    appendVerification(wrapper, verification) {
        wrapper.querySelector(".verification-note")?.remove();
        if (!verification || verification.reason === "no_evidence") return;
        const note = document.createElement("div");
        note.setAttribute("role", "status");
        const title = document.createElement("p");
        title.className = "verification-title";
        note.appendChild(title);
        const issues = [];
        for (const id of verification.invalid_citations || []) {
            issues.push(`Cites Source ${id}, which is not one of the retrieved papers.`);
        }
        if (verification.cites_sources === false) issues.push("The report does not cite any retrieved paper.");
        for (const claim of verification.unsupported || []) {
            issues.push(`Not supported by the cited text: “${claim.claim}”${claim.note ? ` — ${claim.note}` : ""}`);
        }
        for (const claim of verification.partly_supported || []) {
            issues.push(`Only partly supported: “${claim.claim}”${claim.note ? ` — ${claim.note}` : ""}`);
        }
        const skipped = { time: "there was not enough time left", budget: "the model-call limit was reached",
            invalid_output: "the checker was unavailable", error: "the checker was unavailable" };

        if (verification.status === "verified") {
            note.className = "verification-note verified";
            title.textContent = `Citation check passed: ${verification.claims_checked} key claim(s) match the cited papers.`;
        } else if (verification.status === "needs_review") {
            note.className = "verification-note needs-review";
            title.textContent = "Citation check: some statements need checking against the papers.";
        } else {
            note.className = "verification-note unchecked";
            title.textContent = `Citation check skipped because ${skipped[verification.reason] || "it could not run"}. Check the sources before relying on this report.`;
        }
        if (issues.length) {
            const list = document.createElement("ul");
            for (const issue of issues) {
                const item = document.createElement("li");
                item.textContent = issue;
                list.appendChild(item);
            }
            note.appendChild(list);
        }
        this.insertNote(wrapper, note);
        this.scrollToBottom();
    }

    /**
     * Append a message bubble to the chat feed.
     * @param {string} text Markdown or plaintext of the message.
     * @param {string} sender 'user' or 'ai'
     */
    appendMessage(text, sender, sources = []) {
        const feed = this.querySelector("#message-feed");
        const wrapper = document.createElement("div");
        wrapper.className = `message-wrapper ${sender}`;
        wrapper.answerSources = sources;
        wrapper.rawText = text;

        const bubble = document.createElement("div");
        bubble.className = "message-bubble";
        wrapper.appendChild(bubble);

        if (sender === "user") {
            bubble.textContent = text;
        } else {
            wrapper.appendChild(this.createActions(wrapper));
            bubble.innerHTML = formatMarkdown(text);
            // Keep each answer's citations tied to that answer's sources.
            bubble.addEventListener("click", event => {
                const reference = event.target.closest("button[data-source-index]");
                if (reference && bubble.contains(reference)) {
                    this.dispatchEvent(new CustomEvent("source-citation", {
                        detail: { index: Number(reference.dataset.sourceIndex), sources: wrapper.answerSources }, bubbles: true
                    }));
                }
            });
        }

        feed.appendChild(wrapper);
        this.scrollToBottom();
        return wrapper;
    }

    /** Copy button shown under a finished answer. */
    createActions(wrapper) {
        const actions = document.createElement("div");
        actions.className = "message-actions";
        actions.innerHTML = `
            <button type="button" class="action-btn" aria-label="Copy answer" title="Copy">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>
                <span class="action-label">Copied</span>
            </button>`;
        const copy = actions.querySelector(".action-btn");
        copy.addEventListener("click", async () => {
            try {
                await navigator.clipboard.writeText(wrapper.rawText || "");
                copy.classList.add("copied");
                setTimeout(() => copy.classList.remove("copied"), 2000);
            } catch (error) {
                console.error("Copy failed:", error);
            }
        });
        return actions;
    }

    updateStreamingMessage(wrapper, text, sources, complete = false) {
        wrapper.answerSources = sources;
        wrapper.rawText = text;
        const feed = this.querySelector("#message-feed");
        const followAnswer = feed.scrollHeight - feed.scrollTop - feed.clientHeight <= 80;
        const bubble = wrapper.querySelector(".message-bubble");
        bubble.setAttribute("aria-busy", String(!complete));
        bubble.innerHTML = formatMarkdown(text);
        if (followAnswer) this.scrollToBottom();
    }

    markMessageIncomplete(wrapper) {
        const bubble = wrapper.querySelector(".message-bubble");
        bubble.setAttribute("aria-busy", "false");
        const notice = document.createElement("p");
        notice.className = "stream-error";
        notice.setAttribute("role", "status");
        notice.textContent = "This answer is incomplete. Please try again.";
        bubble.appendChild(notice);
    }

    /**
     * Append the collapsible "thinking" panel that lists each step while the answer is prepared.
     * @returns {string} Id of the panel.
     */
    appendLoadingBubble() {
        const feed = this.querySelector("#message-feed");
        const panelId = "loading-" + Date.now();

        const wrapper = document.createElement("div");
        wrapper.className = "message-wrapper thinking-wrapper";
        wrapper.id = panelId;
        wrapper.innerHTML = `
            <details class="thinking" open>
                <summary>
                    <span class="thinking-indicator" aria-hidden="true"></span>
                    <span class="thinking-label loading-status" role="status" aria-live="polite">Checking saved research papers...</span>
                    <span class="thinking-time" aria-hidden="true"></span>
                    <svg class="thinking-chevron" viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m6 9 6 6 6-6"/></svg>
                </summary>
                <div class="thinking-body"><ol class="thinking-steps"></ol></div>
            </details>
        `;
        wrapper.startedAt = Date.now();
        const time = wrapper.querySelector(".thinking-time");
        wrapper.timer = setInterval(() => {
            time.textContent = `${Math.round((Date.now() - wrapper.startedAt) / 1000)}s`;
        }, 1000);
        wrapper.timer?.unref?.();

        feed.appendChild(wrapper);
        this.scrollToBottom();
        return panelId;
    }

    /** The thinking panel with this id, or null once it has finished. */
    activeThinking(id) {
        const wrapper = this.querySelector(`#${id}`);
        return wrapper && !wrapper.dataset.finished ? wrapper : null;
    }

    findStep(wrapper, key) {
        return [...wrapper.querySelectorAll(".thinking-step")].find(step => step.dataset.key === key) || null;
    }

    /** Text is always inserted with textContent: step labels can include model-written questions. */
    createStep(text, key) {
        const step = document.createElement("li");
        step.className = "thinking-step running";
        step.dataset.key = key;
        step.innerHTML = `<span class="step-icon" aria-hidden="true"></span><div class="step-content"><div class="step-line"><span class="step-text"></span><span class="step-meta"></span></div></div>`;
        step.querySelector(".step-text").textContent = text;
        return step;
    }

    setStepState(step, state) {
        step.classList.remove("running", "done", "failed", "degraded");
        step.classList.add(state);
    }

    /** Add a progress stage as a step (quick answers); the previous stage is marked done. */
    addThinkingStep(id, text) {
        const wrapper = this.activeThinking(id);
        if (!wrapper || !text) return;
        const steps = wrapper.querySelector(".thinking-steps");
        const last = steps.lastElementChild;
        if (last?.dataset.key === "stage") {
            if (last.querySelector(".step-text").textContent === text) return;
            this.setStepState(last, "done");
            last.dataset.key = "stage-done";
        }
        steps.appendChild(this.createStep(text, "stage"));
        this.updateLoadingStatus(id, text);
    }

    /** Show a deep-research agent step as running, done, degraded or failed. */
    updateAgentStep(id, event) {
        const wrapper = this.activeThinking(id);
        if (!wrapper || !event?.agent) return;
        const key = event.sub_question ? `${event.agent}-${event.sub_question}` : event.agent;
        let step = this.findStep(wrapper, key);
        if (!step) {
            const question = event.agent === "retriever" ? wrapper.plan?.[event.sub_question - 1] : null;
            const label = question ? `Searching: ${question}`
                : AGENT_LABELS[event.agent] || event.agent.replace(/_/g, " ");
            step = this.createStep(label, key);
            wrapper.querySelector(".thinking-steps").appendChild(step);
        }
        const state = event.status === "running" ? "running"
            : event.status === "failed" ? "failed"
            : event.status === "degraded" ? "degraded" : "done";
        this.setStepState(step, state);
        const meta = [];
        if (state === "degraded") meta.push("partial");
        if (state === "failed") meta.push("failed");
        if (Number.isFinite(event.duration_ms) && state !== "running") meta.push(`${(event.duration_ms / 1000).toFixed(1)}s`);
        step.querySelector(".step-meta").textContent = meta.join(" · ");
        this.scrollToBottom();
    }

    updateLoadingStatus(id, message) {
        const status = this.activeThinking(id)?.querySelector(".loading-status");
        if (status) {
            status.textContent = message;
            this.scrollToBottom();
        }
    }

    /**
     * Stop the timer and fold the panel into "Thought for Ns". Panels with no real
     * steps (cache hits, greetings) are removed. Safe to call more than once.
     */
    finishThinking(id, { failed = false } = {}) {
        const wrapper = this.activeThinking(id);
        if (!wrapper) return;
        wrapper.dataset.finished = "true";
        clearInterval(wrapper.timer);
        const steps = wrapper.querySelectorAll(".thinking-step");
        if (steps.length <= 1 && !wrapper.plan) {
            wrapper.remove();
            return;
        }
        for (const step of steps) {
            if (step.classList.contains("running")) this.setStepState(step, failed ? "failed" : "done");
        }
        const seconds = Math.max(1, Math.round((Date.now() - wrapper.startedAt) / 1000));
        const details = wrapper.querySelector(".thinking");
        details.classList.add(failed ? "stopped" : "finished");
        details.open = false;
        wrapper.querySelector(".thinking-time").textContent = "";
        wrapper.querySelector(".thinking-label").textContent = failed ? `Stopped after ${seconds}s` : `Thought for ${seconds}s`;
    }

    /**
     * Remove bubble by ID (used for clearing the loading bubble).
     * @param {string} id 
     */
    removeBubble(id) {
        const el = this.querySelector(`#${id}`);
        if (el) el.remove();
    }

    /**
     * Scroll the feed container to the bottom.
     */
    scrollToBottom() {
        const feed = this.querySelector("#message-feed");
        if (feed) {
            feed.scrollTop = feed.scrollHeight;
        }
    }

    /**
     * Update the number of sources shown in the header badge.
     * @param {number} count 
     */
    updateSourceBadgeCount(count) {
        const badge = this.querySelector("#source-badge");
        if (badge) {
            badge.textContent = count;
        }
    }

    setSourcesExpanded(expanded) {
        this.querySelector("#toggle-sources-btn")?.setAttribute("aria-expanded", String(expanded));
    }
}

customElements.define("rag-chat", RagChat);
export default RagChat;
