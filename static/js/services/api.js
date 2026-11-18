let accessToken = "";
let pendingLogin = null;

function requestAccessToken(administration = false) {
    if (pendingLogin) return pendingLogin;
    pendingLogin = new Promise((resolve, reject) => {
        const dialog = document.createElement("dialog");
        dialog.className = "access-dialog";
        dialog.setAttribute("aria-labelledby", "access-dialog-title");
        dialog.setAttribute("aria-describedby", "access-dialog-description");
        dialog.innerHTML = `<form>
            <h2 id="access-dialog-title">${administration ? "Administrator access" : "Site access"}</h2>
            <p id="access-dialog-description">${administration ? "Enter your administrator access token to view and manage evaluations." : "Enter your site access token to continue."}</p>
            <label for="access-token">Access token</label>
            <input id="access-token" type="password" name="token" autocomplete="off" required autofocus>
            <div class="access-dialog-actions">
                <button type="button" id="cancel-auth" class="btn btn-secondary">Cancel</button>
                <button type="submit" class="btn btn-primary">Continue</button>
            </div>
        </form>`;
        document.body.appendChild(dialog);
        const close = () => { dialog.remove(); pendingLogin = null; };
        dialog.querySelector("form").onsubmit = event => {
            event.preventDefault();
            const token = dialog.querySelector("input").value;
            close(); resolve(token);
        };
        const cancel = event => { event.preventDefault(); close(); reject(new Error("Authentication cancelled.")); };
        dialog.querySelector("#cancel-auth").onclick = cancel;
        dialog.oncancel = cancel;
        dialog.showModal();
    });
    return pendingLogin;
}

/**
 * `bearerChallengeOnly` is for account routes: they answer 401 when nobody is signed in,
 * which must not open the administrator token prompt. Only the server's Bearer challenge does.
 */
async function apiFetch(url, options = {}, { bearerChallengeOnly = false } = {}) {
    const headers = new Headers(options.headers || {});
    const requestToken = accessToken;
    if (requestToken) headers.set("Authorization", `Bearer ${requestToken}`);
    let response = await fetch(url, { ...options, headers });
    const tokenChallenge = !bearerChallengeOnly || /^Bearer/i.test(response.headers.get("WWW-Authenticate") || "");
    if (response.status === 401 && tokenChallenge) {
        // Another startup request may already have completed the shared login.
        if (accessToken === requestToken) {
            accessToken = await requestAccessToken(url.startsWith("/api/eval/") || url === "/api/metrics");
        }
        headers.set("Authorization", `Bearer ${accessToken}`);
        response = await fetch(url, { ...options, headers });
    }
    if (!response.ok) {
        const body = await response.json().catch(() => null);
        const detail = typeof body?.detail === "string" ? body.detail
            : Array.isArray(body?.detail) && typeof body.detail[0]?.msg === "string" ? body.detail[0].msg.replace(/^Value error, /, "")
            : `API request failed (${response.status}).`;
        const message = response.status === 503 && detail === "Hosted API access requires RAG_API_TOKEN."
            ? "Hosted access is not configured. Set RAG_API_TOKEN on the server and restart the service."
            : detail;
        const error = new Error(message);
        error.status = response.status;
        throw error;
    }
    return response;
}

/**
 * API services for the arXiv RAG application.
 */

/**
 * Fetch the list of indexed research papers.
 * @returns {Promise<Array>} List of paper objects containing id, title, etc.
 */
export async function fetchPapers() {
    console.log("📡 API: Fetching research papers corpus...");
    const response = await apiFetch("/api/papers");
    const data = await response.json();
    console.log("✅ API: Papers list retrieved. Count:", data.length);
    return data;
}

/**
 * Fetch database stats (paper and chunk count).
 * @returns {Promise<Object>} Stats object.
 */
export async function fetchStats() {
    console.log("📡 API: Fetching database statistics...");
    const response = await apiFetch("/api/stats");
    const data = await response.json();
    console.log("✅ API: Database stats retrieved:", data);
    return data;
}

/**
 * Submit a search query to the RAG backend.
 * @param {Object} queryParams Query payload including query text and filters.
 * @returns {Promise<Object>} Object containing target answer and source citations.
 */
export async function queryRAG(queryParams, onProgress = () => {}, onAnswer = () => {}) {
    console.log("📡 API: Submitting RAG query:", queryParams);
    return streamEvents("/api/query/stream", queryParams, onProgress, onAnswer);
}

/**
 * Run the multi-agent deep research pipeline.
 * `onAgent` receives `plan` events (the sub-questions) and `agent` step events.
 * @returns {Promise<Object>} Report, sources, plan, citation check and agent trace.
 */
export async function researchRAG(queryParams, onProgress = () => {}, onAnswer = () => {}, onAgent = () => {}) {
    console.log("📡 API: Starting deep research:", queryParams);
    return streamEvents("/api/research/stream", queryParams, onProgress, onAnswer, onAgent);
}

async function streamEvents(url, queryParams, onProgress, onAnswer, onAgent = () => {}) {
    const response = await apiFetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(queryParams)
    });

    if (!response.body) {
        throw new Error("Your browser cannot show live search progress. Please try an updated browser.");
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    function handleLine(line) {
        if (!line.trim()) return null;
        const event = JSON.parse(line);
        if (event.type === "status") onProgress(event.stage);
        if (event.type === "sources" || event.type === "delta") onAnswer(event);
        if (event.type === "plan" || event.type === "agent") onAgent(event);
        if (event.type === "error") throw new Error(event.message || "The search could not be completed.");
        if (event.type === "result") {
            const { type, ...result } = event;
            return { ...result, sources: event.sources || [] };
        }
        return null;
    }

    try {
        while (true) {
            const { value, done } = await reader.read();
            buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
            const lines = buffer.split("\n");
            buffer = lines.pop();
            for (const line of lines) {
                const result = handleLine(line);
                if (result) return result;
            }
            if (done) {
                const result = handleLine(buffer);
                if (result) return result;
                throw new Error("The search ended before an answer was ready. Please try again.");
            }
        }
    } finally {
        await reader.cancel().catch(() => {});
        reader.releaseLock();
    }
}

/**
 * Fetch the latest RAG Triad evaluation results.
 * @returns {Promise<Object>} Latest evaluation summary and details.
 */
export async function fetchLatestEval() {
    console.log("📡 API: Requesting latest evaluation report...");
    const response = await apiFetch("/api/eval/latest");
    const data = await response.json();
    console.log("✅ API: Latest eval report received:", data);
    return data;
}

/**
 * Fetch historical RAG Triad evaluation runs.
 * @returns {Promise<Array>} List of historical summaries.
 */
export async function fetchEvalHistory() {
    console.log("📡 API: Requesting evaluation history timeline...");
    const response = await apiFetch("/api/eval/history");
    const data = await response.json();
    console.log("✅ API: Eval history timeline received. Runs count:", data.length);
    return data;
}

/**
 * Trigger a new RAG Triad evaluation run.
 * @returns {Promise<Object>} Newly calculated evaluation results.
 */
export async function runEval() {
    console.log("📡 API: Triggering live RAG Triad Evaluation Suite (approx 20-30s)...");
    const response = await apiFetch("/api/eval/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" }
    });
    const data = await response.json();
    console.log("✅ API: Live evaluation suite completed. Summary scores:", {
        faithfulness: data.faithfulness,
        answer_relevancy: data.answer_relevancy,
        context_precision: data.context_precision,
        context_recall: data.context_recall,
        average_score: data.average_score
    });
    return data;
}

/**
 * Where questions are sent and how long data is kept, from the server's own configuration.
 * @returns {Promise<Object>}
 */
export async function fetchPrivacy() {
    const response = await apiFetch("/api/privacy");
    return response.json();
}

/* ----------------------------------------------------
   Optional accounts and saved chat history
   ---------------------------------------------------- */

async function accountRequest(url, method = "GET", body) {
    const options = { method, headers: {} };
    if (body !== undefined) {
        options.headers["Content-Type"] = "application/json";
        options.body = JSON.stringify(body);
    }
    const response = await apiFetch(url, options, { bearerChallengeOnly: true });
    return response.status === 204 ? null : response.json();
}

/** The signed-in user, or null for visitors without an account. */
export async function fetchCurrentUser() {
    return (await accountRequest("/api/auth/me")).user;
}

export async function signIn(email, password) {
    return (await accountRequest("/api/auth/login", "POST", { email, password })).user;
}

export async function signUp(email, password) {
    return (await accountRequest("/api/auth/register", "POST", { email, password })).user;
}

export async function signOut() {
    await accountRequest("/api/auth/logout", "POST");
}

/** Everything stored about the signed-in user: their account and every saved chat. */
export async function fetchAccountData() {
    return accountRequest("/api/auth/export");
}

/** Permanently delete the account and its saved chats; the password is checked again. */
export async function deleteAccount(password) {
    await accountRequest("/api/auth/delete-account", "POST", { password });
}

export async function listConversations() {
    return (await accountRequest("/api/conversations")).conversations;
}

export async function createConversation(title) {
    return accountRequest("/api/conversations", "POST", { title });
}

export async function fetchConversation(id) {
    return accountRequest(`/api/conversations/${encodeURIComponent(id)}`);
}

export async function renameConversation(id, title) {
    return accountRequest(`/api/conversations/${encodeURIComponent(id)}`, "PATCH", { title });
}

export async function deleteConversation(id) {
    await accountRequest(`/api/conversations/${encodeURIComponent(id)}`, "DELETE");
}

/** Save one question with its answer, sources and citation check. */
export async function saveTurn(id, turn) {
    return accountRequest(`/api/conversations/${encodeURIComponent(id)}/turns`, "POST", turn);
}
