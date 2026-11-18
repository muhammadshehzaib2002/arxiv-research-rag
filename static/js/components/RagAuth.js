import { signIn, signUp, fetchAccountData, deleteAccount } from "../services/api.js?v=20261119-privacy";

/**
 * Sign-in and sign-up dialog. `open()` resolves to the signed-in user, or null if closed.
 * The account dialog (`openAccount()`) downloads the user's data or deletes the account.
 */
class RagAuth extends HTMLElement {
    connectedCallback() {
        this.innerHTML = `
            <dialog class="access-dialog auth-dialog sign-in-dialog" aria-labelledby="auth-title">
                <form novalidate>
                    <h2 id="auth-title">Sign in</h2>
                    <p class="auth-lead">Save your chats and pick them up again on any device. You can keep chatting without an account.</p>
                    <div class="auth-field">
                        <label for="auth-email">Email</label>
                        <input id="auth-email" name="email" type="email" autocomplete="email" maxlength="254" required>
                    </div>
                    <div class="auth-field">
                        <label for="auth-password">Password</label>
                        <input id="auth-password" name="password" type="password" autocomplete="current-password" minlength="8" maxlength="256" required>
                        <p class="auth-hint" id="auth-password-hint">At least 8 characters.</p>
                    </div>
                    <p class="form-error" role="alert" hidden></p>
                    <button type="submit" class="btn btn-primary auth-submit">Sign in</button>
                    <p class="auth-switch">
                        <span class="auth-switch-text">No account yet?</span>
                        <button type="button" class="link-btn" data-switch>Create one</button>
                    </p>
                    <button type="button" class="icon-btn auth-close" aria-label="Close" title="Close">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="m6 6 12 12M6 18 18 6"/></svg>
                    </button>
                </form>
            </dialog>
            <dialog class="access-dialog auth-dialog account-dialog" aria-labelledby="account-title">
                <form novalidate>
                    <h2 id="account-title">Your account</h2>
                    <p class="auth-lead account-dialog-email"></p>
                    <section class="account-section">
                        <h3>Your data</h3>
                        <p>Download a copy of your account and every saved chat as a JSON file.</p>
                        <button type="button" class="btn btn-secondary account-export">Download my data</button>
                    </section>
                    <section class="account-section account-danger">
                        <h3>Delete account</h3>
                        <p>This permanently deletes your account and all your saved chats. It cannot be undone.</p>
                        <div class="auth-field">
                            <label for="account-password">Enter your password to confirm</label>
                            <input id="account-password" name="password" type="password" autocomplete="current-password" maxlength="256">
                        </div>
                        <p class="form-error" role="alert" hidden></p>
                        <button type="submit" class="btn btn-danger account-delete">Delete my account</button>
                    </section>
                    <button type="button" class="icon-btn auth-close" aria-label="Close" title="Close">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="m6 6 12 12M6 18 18 6"/></svg>
                    </button>
                </form>
            </dialog>`;
        this.dialog = this.querySelector(".sign-in-dialog");
        this.form = this.dialog.querySelector("form");
        this.error = this.dialog.querySelector(".form-error");
        this.querySelector("[data-switch]").addEventListener("click", () => this.setMode(this.mode === "sign-in" ? "sign-up" : "sign-in"));
        this.dialog.querySelector(".auth-close").addEventListener("click", () => this.dialog.close());
        this.dialog.addEventListener("close", () => this.settle(null));
        this.form.addEventListener("submit", event => {
            event.preventDefault();
            this.submit();
        });
        this.setMode("sign-in");

        this.accountDialog = this.querySelector(".account-dialog");
        this.accountError = this.accountDialog.querySelector(".form-error");
        this.accountDialog.querySelector(".auth-close").addEventListener("click", () => this.accountDialog.close());
        this.accountDialog.addEventListener("close", () => this.settleAccount(null));
        this.accountDialog.querySelector(".account-export").addEventListener("click", () => this.exportData());
        this.accountDialog.querySelector("form").addEventListener("submit", event => {
            event.preventDefault();
            this.deleteAccount();
        });
    }

    /**
     * Account settings for the signed-in user.
     * @returns {Promise<"deleted"|null>} "deleted" once the account is gone, null if closed.
     */
    openAccount(user) {
        this.settleAccount(null);
        this.accountDialog.querySelector("form").reset();
        this.accountDialog.querySelector(".account-dialog-email").textContent = user?.email || "";
        this.showAccountError("");
        this.accountDialog.showModal();
        return new Promise(resolve => { this.accountResolver = resolve; });
    }

    settleAccount(result) {
        const resolve = this.accountResolver;
        this.accountResolver = null;
        resolve?.(result);
    }

    showAccountError(message) {
        this.accountError.textContent = message;
        this.accountError.hidden = !message;
    }

    async exportData() {
        const button = this.accountDialog.querySelector(".account-export");
        button.disabled = true;
        this.showAccountError("");
        try {
            const data = await fetchAccountData();
            const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }));
            const link = document.createElement("a");
            link.href = url;
            link.download = "my-research-chats.json";
            document.body.appendChild(link);
            link.click();
            link.remove();
            setTimeout(() => URL.revokeObjectURL(url), 1000);
        } catch (error) {
            this.showAccountError(error.message || "Could not download your data. Please try again.");
        } finally {
            button.disabled = false;
        }
    }

    async deleteAccount() {
        const password = this.accountDialog.querySelector("#account-password").value;
        if (!password) return this.showAccountError("Enter your password to delete your account.");
        const button = this.accountDialog.querySelector(".account-delete");
        button.disabled = true;
        this.showAccountError("");
        try {
            await deleteAccount(password);
            this.settleAccount("deleted");
            this.accountDialog.close();
        } catch (error) {
            this.showAccountError(error.message || "Could not delete your account. Please try again.");
        } finally {
            button.disabled = false;
        }
    }

    setMode(mode) {
        this.mode = mode;
        const signingUp = mode === "sign-up";
        this.querySelector("#auth-title").textContent = signingUp ? "Create your account" : "Sign in";
        this.querySelector(".auth-submit").textContent = signingUp ? "Create account" : "Sign in";
        this.querySelector(".auth-switch-text").textContent = signingUp ? "Already have an account?" : "No account yet?";
        this.querySelector("[data-switch]").textContent = signingUp ? "Sign in" : "Create one";
        this.querySelector("#auth-password").autocomplete = signingUp ? "new-password" : "current-password";
        this.querySelector("#auth-password-hint").hidden = !signingUp;
        this.showError("");
    }

    showError(message) {
        this.error.textContent = message;
        this.error.hidden = !message;
    }

    /** @returns {Promise<Object|null>} */
    open(mode = "sign-in") {
        this.settle(null);
        this.form.reset();
        this.setMode(mode);
        this.dialog.showModal();
        this.querySelector("#auth-email").focus();
        return new Promise(resolve => { this.resolver = resolve; });
    }

    settle(user) {
        const resolve = this.resolver;
        this.resolver = null;
        resolve?.(user);
    }

    async submit() {
        const emailInput = this.querySelector("#auth-email");
        const email = emailInput.value.trim();
        const password = this.querySelector("#auth-password").value;
        if (!email || !emailInput.checkValidity()) return this.showError("Enter a valid email address.");
        if (password.length < 8) return this.showError("Use a password of at least 8 characters.");
        const button = this.querySelector(".auth-submit");
        button.disabled = true;
        this.showError("");
        try {
            const user = await (this.mode === "sign-up" ? signUp : signIn)(email, password);
            this.settle(user);
            this.dialog.close();
        } catch (error) {
            this.showError(error.message || "Something went wrong. Please try again.");
        } finally {
            button.disabled = false;
        }
    }
}

customElements.define("rag-auth", RagAuth);
export default RagAuth;
