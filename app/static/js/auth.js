(() => {
    const publishableKey = document.querySelector("[data-clerk-publishable-key]")?.dataset.clerkPublishableKey;
    const authScreen = document.getElementById("auth-screen");
    const appContent = document.getElementById("app-content");

    const showApp = () => {
        authScreen.style.display = "none";
        appContent.style.display = "block";
    };
    const showSignIn = (clerk) => {
        appContent.style.display = "none";
        authScreen.style.display = "flex";
        if (!document.getElementById("clerk-sign-in").hasChildNodes()) {
            clerk.mountSignIn(document.getElementById("clerk-sign-in"));
        }
    };

    if (!publishableKey) {
        // Local development only; production startup requires Clerk settings.
        window.clerkReady = Promise.resolve(null);
        showApp();
        return;
    }

    window.clerkReady = (async () => {
        if (!window.Clerk) throw new Error("Clerk authentication could not load.");
        await window.Clerk.load({ ui: { ClerkUI: window.__internal_ClerkUICtor } });
        const clerk = window.Clerk;
        if (clerk.isSignedIn) {
            showApp();
            clerk.mountUserButton(document.getElementById("clerk-user-button"));
        } else {
            showSignIn(clerk);
        }
        let wasSignedIn = clerk.isSignedIn;
        clerk.addListener(() => {
            if (clerk.isSignedIn !== wasSignedIn) window.location.reload();
            wasSignedIn = clerk.isSignedIn;
        });
        return clerk;
    })();
})();

window.apiFetch = async (input, init = {}) => {
    const clerk = await window.clerkReady;
    const headers = new Headers(init.headers || {});
    if (clerk?.session) {
        const token = await clerk.session.getToken();
        if (token) headers.set("Authorization", `Bearer ${token}`);
    }
    return fetch(input, { ...init, headers });
};
