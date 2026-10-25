import { formatMarkdown } from "../utils/helpers.js?v=20261025-stream";

/**
 * Web Component for RAG Chat interface.
 */
class RagChat extends HTMLElement {
    connectedCallback() {
        this.render();
        this.setupListeners();
    }

    render() {
        this.innerHTML = `
            <header class="chat-header">
                <div class="chat-title-info">
                    <h2>Interactive RAG Chat</h2>
                    <p>Grounding answers strictly in the scientific literature database</p>
                </div>
                <button id="toggle-sources-btn" class="btn sources-toggle" title="View sources" aria-label="View sources" aria-expanded="false" aria-controls="sources-panel">
                    <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Z"/><path d="M14 2v6h6M8 13h8M8 17h6"/></svg>
                    <span>Sources</span><span class="source-count" id="source-badge">0</span>
                </button>
            </header>

            <section class="message-feed" id="message-feed">
                <!-- Welcome Card -->
                <div class="welcome-card" id="welcome-card">
                    <div class="welcome-icon">
                        <i data-lucide="sparkles"></i>
                    </div>
                    <h2>Explore the research.</h2>
                    <p>Ask a question, compare methods, or explore a paper. Answers are grounded in research, with sources you can check.</p>
                    
                    <div class="example-questions">
                        <h3>Try asking:</h3>
                        <button class="example-btn">What is Autoregressive Retrieval Augmentation (AR-RAG)?</button>
                        <button class="example-btn">How does the Ragas framework evaluate RAG pipelines?</button>
                        <button class="example-btn">What are the main security threats in retrieval stages?</button>
                    </div>
                </div>
            </section>

            <footer class="input-panel">
                <form id="chat-form" class="input-form">
                    <div class="input-wrapper">
                        <textarea id="chat-input" placeholder="Type your query about arXiv papers..." rows="1" required></textarea>
                        <button type="submit" class="send-btn" id="send-btn" aria-label="Send question" title="Send question">
                            <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="m22 2-7 20-4-9-9-4Z"/><path d="M22 2 11 13"/></svg>
                        </button>
                    </div>
                </form>
            </footer>
        `;

        if (window.lucide) {
            window.lucide.createIcons();
        }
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

        // Click on suggestion buttons
        this.querySelectorAll(".example-btn").forEach(btn => {
            btn.addEventListener("click", () => {
                chatInput.value = btn.textContent;
                chatInput.focus();
            });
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

        // Hide welcome card
        const welcomeCard = this.querySelector("#welcome-card");
        if (welcomeCard) {
            welcomeCard.style.display = "none";
        }

        // Dispatch submit event
        this.dispatchEvent(new CustomEvent("query-submit", {
            detail: { query },
            bubbles: true
        }));
    }

    resetInput() {
        const chatInput = this.querySelector("#chat-input");
        chatInput.value = "";
        chatInput.style.height = "auto";
    }

    setBusy(busy) {
        this.isBusy = busy;
        this.querySelector("#chat-input").disabled = busy;
        this.querySelector("#send-btn").disabled = busy;
        this.querySelector("#chat-form").setAttribute("aria-busy", String(busy));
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

        const bubble = document.createElement("div");
        bubble.className = "message-bubble";

        if (sender === "user") {
            bubble.textContent = text;
        } else {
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

        wrapper.appendChild(bubble);
        feed.appendChild(wrapper);
        this.scrollToBottom();
        return wrapper;
    }

    updateStreamingMessage(wrapper, text, sources, complete = false) {
        wrapper.answerSources = sources;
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
     * Append the loading placeholder bubble.
     * @returns {string} Id of the loading bubble.
     */
    appendLoadingBubble() {
        const feed = this.querySelector("#message-feed");
        const bubbleId = "loading-" + Date.now();

        const wrapper = document.createElement("div");
        wrapper.className = "message-wrapper ai";
        wrapper.id = bubbleId;

        const bubble = document.createElement("div");
        bubble.className = "message-bubble";
        bubble.style.width = "60%";

        bubble.innerHTML = `
            <div class="skeleton-msg">
                <div class="skeleton-line long"></div>
                <div class="skeleton-line medium"></div>
                <div class="skeleton-line short"></div>
            </div>
            <p class="loading-status" role="status" aria-live="polite">Checking saved research papers...</p>
        `;

        wrapper.appendChild(bubble);
        feed.appendChild(wrapper);
        this.scrollToBottom();
        return bubbleId;
    }

    updateLoadingStatus(id, message) {
        const status = this.querySelector(`#${id} .loading-status`);
        if (status) {
            status.textContent = message;
            this.scrollToBottom();
        }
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
