import { signIn, signUp } from "../services/api.js?v=20261119-accounts";

/**
 * Sign-in and sign-up dialog. `open()` resolves to the signed-in user, or null if closed.
 */
class RagAuth extends HTMLElement {
    connectedCallback() {
        this.innerHTML = `
            <dialog class="access-dialog auth-dialog" aria-labelledby="auth-title">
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
            </dialog>`;
        this.dialog = this.querySelector("dialog");
        this.form = this.querySelector("form");
        this.error = this.querySelector(".form-error");
        this.querySelector("[data-switch]").addEventListener("click", () => this.setMode(this.mode === "sign-in" ? "sign-up" : "sign-in"));
        this.querySelector(".auth-close").addEventListener("click", () => this.dialog.close());
        this.dialog.addEventListener("close", () => this.settle(null));
        this.form.addEventListener("submit", event => {
            event.preventDefault();
            this.submit();
        });
        this.setMode("sign-in");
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
