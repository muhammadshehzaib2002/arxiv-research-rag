import {
    fetchPapers, fetchStats, queryRAG, researchRAG, fetchCurrentUser, signOut,
    listConversations, createConversation, fetchConversation, renameConversation, deleteConversation, saveTurn
} from "./services/api.js?v=20261119-notice";
import { showToast } from "./utils/helpers.js?v=20261119-ui";

// Import Web Components to register them
import "./components/RagSidebar.js?v=20261119-notice";
import "./components/RagChat.js?v=20261119-notice";
import "./components/RagSources.js?v=20261119-ui";
import "./components/RagEvaluation.js?v=20261119-notice";
import "./components/RagAuth.js?v=20261119-notice";
import "./components/RagPrivacy.js?v=20261119-notice";

document.addEventListener("DOMContentLoaded", () => {
    // Select Web Components
    const sidebar = document.querySelector("rag-sidebar");
    const chat = document.querySelector("rag-chat");
    const evaluation = document.querySelector("rag-evaluation");
    const sourcesPanel = document.querySelector("rag-sources");
    const chatHistory = [];
    let queryInFlight = false;

    chat.addEventListener("open-privacy", () => document.querySelector("rag-privacy")?.open());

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

    // ------------------------------------------------------------------
    // Optional accounts and saved chats. Anyone can chat; only signed-in
    // users' chats are saved, and a chat started before signing in is
    // saved as soon as they sign in.
    // ------------------------------------------------------------------
    const auth = document.querySelector("rag-auth");
    let currentUser = null;
    let conversationId = null;     // saved chat on screen, once it exists on the server
    let conversationTask = null;   // resolves to that chat's id while it is being created
    let chatSession = 0;           // changes whenever a different chat is shown
    let unsavedTurns = [];         // finished turns asked before signing in
    let saveQueue = Promise.resolve();
    const busyWarning = () => showToast("Wait for the current answer to finish first", "warning");

    function titleFor(question) {
        const title = question.replace(/\s+/g, " ").trim();
        return title.length > 80 ? `${title.slice(0, 79).trimEnd()}…` : title;
    }

    // Keep only what the sources panel shows; passages can carry long text.
    function savedSource(source) {
        const fields = ["index", "paper_id", "title", "authors", "page_start", "pdf_url",
            "relevance_score", "is_live_mcp", "extraction_warning"];
        return Object.fromEntries(fields.filter(key => source[key] != null).map(key => [key, source[key]]));
    }

    // The open chat's id lives in the URL hash so a reload reopens it.
    function showLocation(id) {
        const { history, location } = window;
        if (!history?.replaceState || !location) return;
        history.replaceState(null, "", id ? `#/chat/${id}` : location.pathname + location.search);
    }

    async function refreshConversations() {
        if (!currentUser) {
            sidebar.setConversations([], null);
            return;
        }
        try {
            sidebar.setConversations(await listConversations(), conversationId);
        } catch (err) {
            console.error("Could not load saved chats:", err);
        }
    }

    function startNewChat() {
        chatSession += 1;
        conversationId = null;
        conversationTask = null;
        unsavedTurns = [];
        chatHistory.length = 0;
        sourcesPanel.toggle(false);
        sourcesPanel.setSources([]);
        chat.reset();
        sidebar.setActiveConversation(null);
        showLocation(null);
    }

    /** Save turns in order, creating the chat on the server with the first one. */
    function queueSave(turns) {
        const session = chatSession;
        if (!conversationTask) {
            conversationTask = createConversation(titleFor(turns[0].question)).then(conversation => {
                if (session === chatSession) {
                    conversationId = conversation.id;
                    chat.setTitle(conversation.title);
                    showLocation(conversation.id);
                }
                return conversation.id;
            });
        }
        const task = conversationTask;
        saveQueue = saveQueue
            .then(() => task)
            .then(async id => {
                for (const turn of turns) await saveTurn(id, turn);
            })
            .then(refreshConversations)
            .catch(err => {
                console.error("Could not save chat:", err);
                showToast(`This chat was not saved${err.message ? `: ${err.message}` : ""}`, "error");
                if (session === chatSession && !conversationId) conversationTask = null;
            });
    }

    function rememberTurn(question, response, deepResearch) {
        const turn = {
            question,
            answer: response.answer,
            sources: (response.sources || []).map(savedSource),
            verification: response.verification || null,
            deep_research: deepResearch
        };
        if (currentUser) queueSave([turn]);
        else unsavedTurns.push(turn);
    }

    async function openConversation(id) {
        closeFilters();
        if (queryInFlight) return busyWarning();
        if (!currentUser) return;
        const session = ++chatSession;
        let conversation;
        try {
            conversation = await fetchConversation(id);
        } catch (err) {
            if (session !== chatSession) return;
            showToast(err.status === 404 ? "That chat no longer exists" : "Could not open that chat", "error");
            showLocation(conversationId);
            refreshConversations();
            return;
        }
        if (session !== chatSession || queryInFlight) return;
        sidebar.querySelector("#nav-chat-btn")?.click();
        conversationId = id;
        conversationTask = Promise.resolve(id);
        unsavedTurns = [];
        chat.showConversation(conversation);
        chatHistory.length = 0;
        for (const message of conversation.messages.slice(-6)) {
            chatHistory.push({ role: message.role, content: Array.from(message.content).slice(0, 2000).join("") });
        }
        const lastAnswer = [...conversation.messages].reverse().find(message => message.role === "assistant");
        sourcesPanel.toggle(false);
        sourcesPanel.setSources(lastAnswer?.sources || []);
        chat.updateSourceBadgeCount(lastAnswer?.sources?.length || 0);
        sidebar.setActiveConversation(id);
        showLocation(id);
    }

    async function loadAccount() {
        try {
            currentUser = await fetchCurrentUser();
        } catch (err) {
            console.error("Could not check sign-in:", err);
            return;
        }
        sidebar.setUser(currentUser);
        const linked = /^#\/chat\/([0-9a-f]{32})$/.exec(window.location?.hash || "")?.[1];
        if (!currentUser) {
            if (linked) showLocation(null);
            return;
        }
        await refreshConversations();
        if (linked) openConversation(linked);
    }
    loadAccount();

    sidebar.addEventListener("new-chat", () => {
        closeFilters();
        if (queryInFlight) return busyWarning();
        sidebar.querySelector("#nav-chat-btn")?.click();
        startNewChat();
    });

    sidebar.addEventListener("open-conversation", event => openConversation(event.detail.id));

    sidebar.addEventListener("rename-conversation", async ({ detail }) => {
        try {
            await renameConversation(detail.id, detail.title);
            if (detail.id === conversationId) chat.setTitle(detail.title);
        } catch (err) {
            showToast(`Could not rename the chat${err.message ? `: ${err.message}` : ""}`, "error");
        }
        refreshConversations();
    });

    sidebar.addEventListener("delete-conversation", async ({ detail }) => {
        if (detail.id === conversationId && queryInFlight) return busyWarning();
        if (!window.confirm(`Delete "${detail.title}"? This cannot be undone.`)) return;
        try {
            await deleteConversation(detail.id);
        } catch (err) {
            if (err.status !== 404) {
                showToast("Could not delete the chat", "error");
                return;
            }
        }
        if (detail.id === conversationId) startNewChat();
        refreshConversations();
    });

    sidebar.addEventListener("sign-in", async () => {
        closeFilters();
        const user = await auth.open();
        if (!user) return;
        currentUser = user;
        sidebar.setUser(user);
        showToast(`Signed in as ${user.email}`);
        if (unsavedTurns.length) {
            const turns = unsavedTurns;
            unsavedTurns = [];
            queueSave(turns);
        } else {
            refreshConversations();
        }
    });

    sidebar.addEventListener("sign-out", async () => {
        if (queryInFlight) return busyWarning();
        try {
            await signOut();
        } catch (err) {
            showToast("Could not sign out", "error");
            return;
        }
        currentUser = null;
        sidebar.setUser(null);
        startNewChat();
        showToast("Signed out");
    });

    sidebar.addEventListener("account", async () => {
        if (queryInFlight) return busyWarning();
        closeFilters();
        if (await auth.openAccount(currentUser) !== "deleted") return;
        currentUser = null;
        unsavedTurns = [];
        sidebar.setUser(null);
        startNewChat();
        showToast("Your account and saved chats were deleted");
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
        const deepResearch = Boolean(e.detail.deepResearch);
        const activeFilters = sidebar.getFilters();
        queryInFlight = true;
        chat.setBusy(true);

        // 1. Append User Bubble & AI Loading Bubble
        chat.appendMessage(queryText, "user");
        const loadingId = chat.appendLoadingBubble();
        let currentStage = deepResearch ? "planning" : "local_search";
        const slowSearchTimer = setTimeout(() => {
            if (currentStage === "local_search") {
                chat.updateLoadingStatus(loadingId, "Still checking saved research papers. This is taking a little longer than usual...");
            }
        }, 4000);

        const progressMessages = {
            local_search: "Checking saved research papers...",
            live_search: "Checking live research websites for relevant papers. This can take a little longer...",
            writing_local_answer: "Found relevant saved papers. Putting together an answer with sources...",
            writing_live_answer: "Found papers online. Putting together an answer with sources...",
            planning: "Planning the research: breaking your question into focused searches...",
            searching: "Searching saved papers for each part of the question...",
            analyzing: "Reading the papers: pulling out methods, comparing them and looking for open questions...",
            writing_report: "Writing the research report with citations..."
        };
        // Quick answers list each stage as a step; deep research lists its agents instead,
        // so its stages only change the panel's headline.
        const showStage = stage => {
            if (!progressMessages[stage]) return;
            if (deepResearch) chat.updateLoadingStatus(loadingId, progressMessages[stage]);
            else chat.addThinkingStep(loadingId, progressMessages[stage]);
        };
        showStage(currentStage);
        let plannedQuestions = 0;
        let searchedQuestions = 0;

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
            const ask = deepResearch ? researchRAG : queryRAG;
            const response = await ask({
                query: queryText,
                paper_id: activeFilters.paperId,
                published_after: activeFilters.publishedAfter,
                min_pages: activeFilters.minPages,
                chat_history: chatHistory.map(message => ({ ...message }))
            }, (stage) => {
                currentStage = stage;
                if (stage === "verifying") chat.setVerificationPending(answerBubble);
                else showStage(stage);
            }, (event) => {
                if (event.type === "sources") {
                    answerSources = event.sources || [];
                    sourcesPanel.setSources(answerSources);
                    chat.updateSourceBadgeCount(answerSources.length);
                } else if (event.type === "delta" && event.text) {
                    answerText += event.text;
                    if (!answerBubble) {
                        chat.finishThinking(loadingId);
                        answerBubble = chat.appendMessage("", "ai", answerSources);
                        paintAnswer();
                    } else if (paintTimer === null) {
                        // Limit Markdown/math work while tokens arrive rapidly.
                        paintTimer = setTimeout(paintAnswer, 50);
                    }
                }
            }, (event) => {
                // Deep research only: show the plan and each agent step, and count finished searches.
                if (event.type === "plan") {
                    plannedQuestions = event.sub_questions.length;
                    chat.showResearchPlan(loadingId, event.sub_questions);
                    return;
                }
                chat.updateAgentStep(loadingId, event);
                if (event.agent === "retriever" && event.status !== "running" && plannedQuestions) {
                    searchedQuestions += 1;
                    chat.updateLoadingStatus(loadingId, `Searched ${searchedQuestions} of ${plannedQuestions} parts of the question...`);
                }
            });

            // 3. Fold the thinking panel (it stays above the answer)
            chat.finishThinking(loadingId);

            // 4. Render AI response and associated sources
            clearTimeout(paintTimer);
            if (answerBubble) {
                chat.updateStreamingMessage(answerBubble, response.answer, response.sources || [], true);
            } else {
                // Cache hits, greetings, and refusals arrive as a single result.
                answerBubble = chat.appendMessage(response.answer, "ai", response.sources || []);
            }
            if (response.verification) chat.appendVerification(answerBubble, response.verification);
            rememberTurn(queryText, response, deepResearch);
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
            chat.finishThinking(loadingId, { failed: true });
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
