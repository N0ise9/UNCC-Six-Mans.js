"use strict";

const ticket = location.hash.slice(1);
history.replaceState(null, "", location.pathname);
const element = id => document.getElementById(id);
const message = text => { element("message").textContent = text; };
const owner = data => { element("who").textContent = "Discord user " + data.user + " in server " + data.guild; };
const game = data => { element("player").textContent = "Rocket League player " + data.playerId; };

async function api(action, data = {}) {
  if (!/^[A-Za-z0-9_-]{43}$/.test(ticket)) throw Error("Reopen this step using the button in Norm’s private Discord reply.");
  const res = await fetch("/verify/" + action, { method: "POST", credentials: "same-origin",
    headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ticket, ...data }) });
  if (!res.ok) {
    if (res.status >= 500) throw Error("Norm couldn’t load this step. Wait a moment and reopen the button in Discord.");
    if (action === "epic-claim") throw Error("This private link is no longer available. Run /rl verify in Discord with your Epic Account ID in epic_id to get a fresh link.");
    if (action === "review" || action === "finish") throw Error("Complete Sign in first, then open Confirm account from Norm’s private reply in the same browser. If the link expired, run /rl verify again.");
    if (action === "launch") throw Error("Choose Get companion link in the original Discord reply and open the new link in the browser you used to sign in. If the request expired, run /rl verify again.");
    throw Error("Run /rl verify in Discord for a fresh link, then open Sign in on the PC where you play.");
  }
  return res.json();
}
function action(button, fn) {
  button.disabled = false;
  button.onclick = async () => {
    button.disabled = true;
    try { await fn(); } catch (error) { message(error.message); button.disabled = false; }
  };
}
async function showScreen() {
  const screen = document.querySelector("main").dataset.screen;
  switch (screen) {
    case "start": {
      const id = location.pathname.split("/").pop();
      owner(await api("inspect", { id }));
      for (const provider of ["steam", "epic"]) {
        const button = element(provider);
        if (button) action(button, async () => { location.assign((await api("begin", { id, provider })).url); });
      }
      break;
    }
    case "finish": {
      const data = await api("review");
      owner(data);
      game(data);
      action(element("confirm"), async () => {
        await api("finish");
        message("Account confirmed. Return to the original /rl verify reply in Discord and choose Get companion link. In Norm’s next private reply, choose Open Norm Companion App.");
      });
      break;
    }
    case "epic-claim":
    case "launch": {
      const data = await api(screen);
      owner(data);
      game(data);
      const link = element("open");
      link.href = "normcompanion://verify/" + (screen === "epic-claim" ? ticket : data.handoff);
      link.hidden = false;
      break;
    }
  }
}
showScreen().catch(error => message(error.message));
