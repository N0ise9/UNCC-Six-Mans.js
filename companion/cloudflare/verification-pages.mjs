import { secret } from "./relay-http.mjs";

function page(title, content, screen = "", status = 200) {
  const nonce = secret();
  const headers = {
    "Content-Type": "text/html; charset=utf-8", "Cache-Control": "no-store", "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY",
    "Content-Security-Policy": "default-src 'none'; script-src 'nonce-" + nonce + "'; connect-src 'self'; style-src 'self'; img-src 'self'; font-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
  };
  // All HTML fragments below are constants. Account data is rendered using textContent in verification.js.
  const html = `<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="theme-color" content="#101512"><title>${title} · Norm</title>
<link rel="icon" href="/companion-assets/norm.png">
<link rel="stylesheet" href="/companion-assets/player.css"><link rel="stylesheet" href="/companion-assets/verification.css">
${screen ? '<script nonce="' + nonce + '" src="/companion-assets/verification.js" defer></script>' : ''}
</head><body>
<header class="masthead"><div class="wrap head-inner"><a class="brand" href="/companion"><img src="/companion-assets/norm.png" width="40" height="40" alt="">Norm <span class="brand-secondary">Companion</span></a></div></header>
<main class="verify-panel" data-screen="${screen}"><h1>${title}</h1>${content}
<p id="message" role="status"></p>${screen ? '<noscript>Enable JavaScript in this browser to link your account.</noscript>' : ''}</main>
</body></html>`;
  return new Response(html, {status, headers});
}
export function startPage(epic) {
  return page("Link your Rocket League account",
    `<p>Continue if you ran <strong>/rl verify</strong> for your own Discord account.</p>
    <p id="who" class="identity"></p><div class="verify-actions">
    <button class="button primary" id="steam" disabled>Sign in with Steam</button>
    ${epic ? '<button class="button secondary" id="epic" disabled>Sign in with Epic Games</button>' : ''}
    </div>${epic ? '' : '<p>Playing through Epic Games? In Discord, run <strong>/rl verify</strong> with your Epic Account ID in <strong>epic_id</strong> to link it as self-reported.</p>'}`, "start");
}
export function finishPage() {
  return page("Confirm your accounts", `<p id="who" class="identity"></p><p id="player" class="identity"></p>
    <button id="confirm" class="button primary" disabled>Link these accounts</button>`, "finish");
}
export function companionPage(selfReported = false) {
  return page("Connect Norm Companion App",
    `${selfReported ? "<p>Check the Epic Account ID you entered in Discord. Norm will label it as self-reported.</p>" : ""}
    <p>Run the Windows app and enable <strong>Allow browser links to open this app</strong>. Open it here to finish pairing.</p>
    <p id="who" class="identity"></p><p id="player" class="identity"></p><div class="verify-actions">
    <a id="open" class="button primary" hidden>Open Norm Companion App</a>
    <a class="button secondary" href="/download/Norm%20Companion%20App.exe" download>Download for Windows</a></div>`, selfReported ? "epic-claim" : "launch");
}
export function providerComplete() {
  return page("Signed in", "<p>Return to the private Discord message where you ran <strong>/rl verify</strong>. Open <strong>Confirm account</strong> in this browser to review your accounts.</p>");
}
export function browserError(status) {
  return page("Account verification unavailable", "<p>Open the original Discord message and try again in the same browser. If your link expired, run <strong>/rl verify</strong> for a new one.</p>", "", status);
}
