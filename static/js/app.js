import { fetchPapers, fetchStats, queryRAG } from "./services/api.js?v=20261025-stream";
import { showToast } from "./utils/helpers.js?v=20261025-stream";

// Import Web Components to register them
import "./components/RagSidebar.js?v=20261025-stream";
import "./components/RagChat.js?v=20261025-stream";
import "./components/RagSources.js?v=20261025-stream";
import "./components/RagEvaluation.js?v=20261025-stream";

document.addEventListener("DOMContentLoaded", () => {
    // Select Web Components
    const sidebar = document.querySelector("rag-sidebar");
    const chat = document.querySelector("rag-chat");
    const evaluation = document.querySelector("rag-evaluation");
    const sourcesPanel = document.querySelector("rag-sources");
    const chatHistory = [];
    let queryInFlight = false;

    const filtersToggle = document.querySelector("#toggle-filters-btn");
    function closeFilters() {
        sidebar.classList.remove("mobile-open");
        filtersToggle?.setAttribute("aria-expanded", "false");
    }
    filtersToggle?.addEventListener("click", () => {
        const open = sidebar.classList.toggle("mobile-open");
        filtersToggle.setAttribute("aria-expanded", String(open));
    });
    sidebar.addEventListener("close-filters", () => {
        closeFilters();
        filtersToggle?.focus();
    });
    document.addEventListener("keydown", event => {
        if (event.key === "Escape" && sidebar.classList.contains("mobile-open")) {
            closeFilters();
            filtersToggle?.focus();
        }
    });

    // Initial Fetch & Render
    loadCorpus(sidebar);

    // Coordinate View Navigation
    sidebar.addEventListener("nav-change", (e) => {
        closeFilters();
        const view = e.detail.view;
        if (view === "chat") {
            chat.style.display = "flex";
            if (evaluation) evaluation.style.display = "none";
        } else if (view === "evaluation") {
            chat.style.display = "none";
            if (evaluation) {
                evaluation.style.display = "flex";
                evaluation.loadData();
            }
            if (sourcesPanel) sourcesPanel.toggle(false);
            chat.setSourcesExpanded(false);
        }
    });

    // Coordinate Filter Changes
    sidebar.addEventListener("filter-change", (e) => {
        // Active filters can be retrieved directly via event details or from sidebar API
        console.log("Active search parameters changed:", e.detail);
    });

    sidebar.addEventListener("filter-reset", () => {
        showToast("Filters reset successfully");
    });

    // Coordinate Sources Toggle
    chat.addEventListener("toggle-sources", () => {
        const open = !sourcesPanel.classList.contains("open");
        sourcesPanel.toggle(open);
        chat.setSourcesExpanded(open);
    });

    sourcesPanel.addEventListener("close-sources", () => {
        sourcesPanel.toggle(false);
        chat.setSourcesExpanded(false);
        chat.querySelector("#toggle-sources-btn")?.focus();
    });

    chat.addEventListener("source-citation", event => {
        sourcesPanel.setSources(event.detail.sources);
        sourcesPanel.highlightSource(event.detail.index, showToast);
        chat.updateSourceBadgeCount(event.detail.sources.length);
        chat.setSourcesExpanded(true);
    });

    // Coordinate Query Submissions
    chat.addEventListener("query-submit", async (e) => {
        if (queryInFlight) return;
        const queryText = e.detail.query;
        const activeFilters = sidebar.getFilters();
        queryInFlight = true;
        chat.setBusy(true);

        // 1. Append User Bubble & AI Loading Bubble
        chat.appendMessage(queryText, "user");
        const loadingId = chat.appendLoadingBubble();
        let currentStage = "local_search";
        const slowSearchTimer = setTimeout(() => {
            if (currentStage === "local_search") {
                chat.updateLoadingStatus(loadingId, "Still checking saved research papers. This is taking a little longer than usual...");
            }
        }, 4000);

        const progressMessages = {
            local_search: "Checking saved research papers...",
            live_search: "Checking live research websites for relevant papers. This can take a little longer...",
            writing_local_answer: "Found relevant saved papers. Putting together an answer with sources...",
            writing_live_answer: "Found papers online. Putting together an answer with sources..."
        };

        let answerText = "";
        let answerSources = [];
        let answerBubble = null;
        let paintTimer = null;
        const paintAnswer = () => {
            paintTimer = null;
            chat.updateStreamingMessage(answerBubble, answerText, answerSources);
        };

        try {
            // 2. Fetch Query Answer from RAG system
            const response = await queryRAG({
                query: queryText,
                paper_id: activeFilters.paperId,
                published_after: activeFilters.publishedAfter,
                min_pages: activeFilters.minPages,
                chat_history: chatHistory.map(message => ({ ...message }))
            }, (stage) => {
                currentStage = stage;
                if (progressMessages[stage]) chat.updateLoadingStatus(loadingId, progressMessages[stage]);
            }, (event) => {
                if (event.type === "sources") {
                    answerSources = event.sources || [];
                    sourcesPanel.setSources(answerSources);
                    chat.updateSourceBadgeCount(answerSources.length);
                } else if (event.type === "delta" && event.text) {
                    answerText += event.text;
                    if (!answerBubble) {
                        chat.removeBubble(loadingId);
                        answerBubble = chat.appendMessage("", "ai", answerSources);
                        paintAnswer();
                    } else if (paintTimer === null) {
                        // Limit Markdown/math work while tokens arrive rapidly.
                        paintTimer = setTimeout(paintAnswer, 50);
                    }
                }
            });

            // 3. Remove Loading Bubble
            chat.removeBubble(loadingId);

            // 4. Render AI response and associated sources
            clearTimeout(paintTimer);
            if (answerBubble) {
                chat.updateStreamingMessage(answerBubble, response.answer, response.sources || [], true);
            } else {
                // Cache hits, greetings, and refusals arrive as a single result.
                chat.appendMessage(response.answer, "ai", response.sources || []);
            }
            // Keep three completed turns in memory. Bound each message so history
            // stays within the API's message and request-body limits.
            chatHistory.push(
                { role: "user", content: Array.from(queryText).slice(0, 2000).join("") },
                { role: "assistant", content: Array.from(response.answer).slice(0, 2000).join("") }
            );
            chatHistory.splice(0, Math.max(0, chatHistory.length - 6));
            chat.updateSourceBadgeCount(response.sources ? response.sources.length : 0);
            sourcesPanel.setSources(response.sources || []);

        } catch (err) {
            clearTimeout(paintTimer);
            if (answerBubble) {
                chat.updateStreamingMessage(answerBubble, answerText, answerSources, true);
                chat.markMessageIncomplete(answerBubble);
            }
            console.error("Query Error:", err);
            chat.removeBubble(loadingId);
            chat.appendMessage(`❌ **Error querying pipeline**: ${err.message}`, "ai");
            showToast("Failed to run RAG query", "error");
        } finally {
            clearTimeout(paintTimer);
            clearTimeout(slowSearchTimer);
            queryInFlight = false;
            chat.setBusy(false);
        }
    });

    // Retain compatibility for callers that open a source by its index.
    window.highlightCitation = function(index) {
        if (sourcesPanel) {
            sourcesPanel.highlightSource(index, showToast);
            chat.setSourcesExpanded(true);
        }
    };
});

/**
 * Fetch and load the initial paper corpus into the sidebar selector.
 * @param {HTMLElement} sidebarComponent The sidebar custom element.
 */
async function loadCorpus(sidebarComponent) {
    try {
        const papers = await fetchPapers();
        sidebarComponent.setPapers(papers);
        
        // Fetch and display dynamic stats from Chroma DB
        try {
            const stats = await fetchStats();
            sidebarComponent.setStats(stats.papers, stats.chunks);
        } catch (statsErr) {
            console.error("Error loading stats:", statsErr);
        }
    } catch (err) {
        console.error("Error loading papers list:", err);
        showToast(err.message || "Error loading indexed corpus", "error");
    }
}
