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
<p id="message" role="status"></p>${screen ? '<noscript>Enable JavaScript in this browser to link your account.</noscript>' : ''}
<p><a href="/companion#guide" target="_blank" rel="noopener noreferrer">Steam and Epic pairing instructions</a></p></main>
</body></html>`;
  return new Response(html, {status, headers});
}
export function startPage(epic) {
  return page("Link your Rocket League account",
    `<p>On the PC where you play Rocket League, sign in with the account you use to play. Continue only if you ran <strong>/rl verify</strong> for the Discord account shown below.</p>
    <p id="who" class="identity"></p><div class="verify-actions">
    <button class="button primary" id="steam" disabled>Sign in with Steam</button>
    ${epic ? '<button class="button secondary" id="epic" disabled>Sign in with Epic Games</button>' : ''}
    </div><p>After signing in, return to Norm’s private Discord reply and open <strong>Confirm account</strong> in this same browser.</p>
    <p>Playing through Epic Games? ${epic ? 'You can sign in above or link your account with its ID. ' : ''}To use your ID, run <strong>/rl verify</strong> in Discord and paste your own 32-character Epic Account ID into <strong>epic_id</strong>. Norm will send you a private companion link and label the ID as self-reported.</p>`, "start");
}
export function finishPage() {
  return page("Confirm your accounts", `<p>Check that the Discord account and Rocket League player below are yours. If the wrong player appears, start again with <strong>/rl verify</strong> in Discord and sign in with the account you use to play.</p>
    <p id="who" class="identity"></p><p id="player" class="identity"></p>
    <button id="confirm" class="button primary" disabled>Link these accounts</button>`, "finish");
}
export function companionPage(selfReported = false) {
  return page("Connect Norm Companion App",
    `<p>${selfReported ? 'Check that the Epic Account ID shown below matches your own. Norm records the ID you entered in Discord as self-reported.' : 'Check that the Discord account and the Rocket League player you confirmed are yours.'}</p>
    <p id="who" class="identity"></p><p id="player" class="identity"></p>
    <p>On your Rocket League PC, run Norm Companion App. Turn on <strong>Allow browser links to open this app</strong> during setup or under <strong>More options</strong>. If you need the app, choose <strong>Download for Windows</strong> and run the downloaded file first.</p>
    <div class="verify-actions">
    <a id="open" class="button primary" hidden>Open Norm Companion App</a>
    <a class="button secondary" href="/download/Norm%20Companion%20App.exe" download>Download for Windows</a></div>
    <p>Choose <strong>Open Norm Companion App</strong> and allow your browser to open it. In the app, check the player ID and choose <strong>Yes</strong> to sync future recordings. If the setup wizard is open, choose <strong>Finish setup</strong>. After playing with that account, use <strong>/rl stats</strong> to post your totals in the Discord channel.</p>`, selfReported ? "epic-claim" : "launch");
}
export function providerComplete() {
  return page("Signed in", "<p>Return to Norm’s private reply to <strong>/rl verify</strong> in Discord. Choose <strong>Confirm account</strong> and open it in the same browser you used to sign in.</p><p>Review the player and Discord account, then choose <strong>Link these accounts</strong>.</p>");
}
export function browserError(status) {
  return page("Account verification unavailable", "<p>Open the original Discord message and try again in the same browser. If your link expired, run <strong>/rl verify</strong> for a new one.</p>", "", status);
}
