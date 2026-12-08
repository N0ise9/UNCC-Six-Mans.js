"use strict";

const ticket = location.hash.slice(1);
history.replaceState(null, "", location.pathname);
const element = id => document.getElementById(id);
const message = text => { element("message").textContent = text; };
const owner = data => { element("who").textContent = "Discord user " + data.user + " in server " + data.guild; };
const game = data => { element("player").textContent = "Rocket League player " + data.playerId; };

async function api(action, data = {}) {
  if (!/^[A-Za-z0-9_-]{43}$/.test(ticket)) throw Error("Open the private button in the original Discord message.");
  const res = await fetch("/verify/" + action, { method: "POST", credentials: "same-origin",
    headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ticket, ...data }) });
  if (!res.ok) throw Error(action === "epic-claim" ?
    "This private link is no longer available. Run /rl verify with your Epic Account ID again." :
    "Use the same browser for each step. If you finished sign-in and this link expired, run /rl verify again.");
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
        message("Account confirmed. Return to your original Discord message and choose Get companion link.");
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
