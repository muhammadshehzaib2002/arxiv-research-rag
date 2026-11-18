import { fetchPrivacy } from "../services/api.js?v=20261119-notice";

const plural = (count, word) => `${count} ${word}${count === 1 ? "" : "s"}`;

/**
 * "Privacy & data" notice: where questions go, what is masked, and what is kept for how long.
 * The details come from /api/privacy so the notice matches the server's configuration.
 */
class RagPrivacy extends HTMLElement {
    connectedCallback() {
        this.innerHTML = `
            <dialog class="access-dialog auth-dialog privacy-dialog" aria-labelledby="privacy-title">
                <div class="privacy-body">
                    <h2 id="privacy-title">Privacy &amp; data</h2>
                    <p class="privacy-status" role="status">Loading…</p>
                    <div class="privacy-content" hidden></div>
                    <button type="button" class="icon-btn auth-close" aria-label="Close" title="Close">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="m6 6 12 12M6 18 18 6"/></svg>
                    </button>
                </div>
            </dialog>`;
        this.dialog = this.querySelector("dialog");
        this.dialog.querySelector(".auth-close").addEventListener("click", () => this.dialog.close());
    }

    async open() {
        const status = this.querySelector(".privacy-status");
        const content = this.querySelector(".privacy-content");
        status.textContent = "Loading…";
        status.hidden = false;
        content.hidden = true;
        this.dialog.showModal();
        try {
            this.render(await fetchPrivacy());
            status.hidden = true;
            content.hidden = false;
        } catch (error) {
            status.textContent = "Could not load the privacy details. Please try again.";
        }
    }

    render(info) {
        const content = this.querySelector(".privacy-content");
        content.replaceChildren();
        const section = (title, ...children) => {
            const element = document.createElement("section");
            element.className = "account-section";
            const heading = document.createElement("h3");
            heading.textContent = title;
            element.append(heading, ...children);
            content.appendChild(element);
        };
        const paragraph = text => {
            const element = document.createElement("p");
            element.textContent = text;
            return element;
        };
        const list = items => {
            const element = document.createElement("ul");
            for (const [label, text] of items) {
                const item = document.createElement("li");
                if (label) {
                    const strong = document.createElement("strong");
                    strong.textContent = label;
                    item.append(strong, " ");
                }
                item.append(text);
                element.appendChild(item);
            }
            return element;
        };

        section("Where your questions go",
            paragraph("To answer, this site sends your question, your recent messages in the chat and the matching paper passages to:"),
            list((info.providers || []).map(provider => [`${provider.name}:`, provider.purpose])));

        section("Personal details", paragraph(info.redaction
            ? "Emails, phone numbers, card and ID numbers, and API keys or passwords are masked before a question leaves this server, and in saved chats and logs. Masking can miss things, so please don't include personal information."
            : "Questions are sent as typed. Please don't include personal information."));

        const days = info.chat_retention_days;
        section("What is kept, and for how long", list([
            ["Without an account:", `nothing is linked to you. A very similar question may be answered from a cache for up to ${plural(info.answer_cache_minutes, "minute")}.`],
            ["With an account:", `your email, a scrambled (hashed) password and your saved chats. ${days
                ? `Chats with no new message for ${plural(days, "day")} are deleted automatically.`
                : "Chats are kept until you delete them."} You stay signed in for up to ${plural(info.session_days, "day")}.`],
            ["Server logs:", "network addresses, request times and masked question text, kept for a limited time to fix problems."],
        ]));

        section("Your choices", paragraph(
            "You can use the site without an account and delete any saved chat. Signed in, open Account and data (the gear next to Sign out) to download everything stored about you or delete your account."));
    }
}

customElements.define("rag-privacy", RagPrivacy);
export default RagPrivacy;
