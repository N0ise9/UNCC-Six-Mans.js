import { execFile, spawn } from "node:child_process";
import path from "node:path";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import { watchSkills } from "./practice-summary.mjs";

const cwd = fileURLToPath(new URL("../practice/", import.meta.url));
const python = path.join(cwd, ".local", "test311", "Scripts", "python.exe");
const options = { cwd, windowsHide: true };
const readPreview = async (skill, size) => {
  const { stdout } = await promisify(execFile)(python, ["-B", "neural_watch.py", skill, String(size)],
    { ...options, timeout: 20000, maxBuffer: 4 * 1024 * 1024 });
  return JSON.parse(stdout);
};
const startGame = (skill, size) => spawn(python, ["-B", "-u", "watch_game.py", skill, String(size)],
  { ...options, stdio: ["pipe", "pipe", "ignore"] });

export function parseWatchRoute(url) {
  if (url === "/watch/status" || url === "/watch/stop") return { action: url.slice(7) };
  const match = /^\/watch\/(preview|game)\/([123])\/([a-z0-9_]{1,32})$/.exec(url);
  if (!match || !watchSkills.includes(match[3]) || (match[3] === "joint_pass" && match[2] === "1")) return null;
  return { action: match[1], size: Number(match[2]), skill: match[3] };
}

const failure = message => ({ state: "error", message });
const active = new Set(["starting", "playing", "stopping"]);
const terminal = new Set(["stopped", "blocked", "error"]);

export function watchCommands(preview = readPreview, launch = startGame) {
  let child, previewing = false;
  let status = { state: "idle", message: "Ready to watch a drill." };
  function stop() {
    if (child && active.has(status.state) && status.state !== "stopping") {
      status = { ...status, state: "stopping", message: "Stopping the drill…" };
      child.stdin.end("stop\n");
    }
    return status;
  }

  async function command({ action, skill, size }) {
    if (action === "status") return status;
    if (action === "stop") return stop();
    if (action === "preview") {
      if (previewing) return failure("A preview is still being prepared. Try again in a moment.");
      previewing = true;
      try {
        const attempt = await preview(skill, size);
        if (attempt.skill !== skill || attempt.size !== size || !Array.isArray(attempt.frames) || !attempt.frames.length)
          throw Error("Invalid preview");
        return { attempt };
      } catch {
        return failure("Couldn’t make this attempt. Check that Neural Norm has a saved model and try again.");
      } finally {
        previewing = false;
      }
    }
    if (action !== "game") throw Error("Unknown action");
    if (child) return { ...status, message: "Stop the current drill and wait for it to finish before starting another." };
    const failed = failure("The spectator session ended unexpectedly. Check RLBot and return to the offline main menu.");
    try {
      child = launch(skill, size);
    } catch {
      return status = failed;
    }
    status = { state: "starting", skill, size, message: "Checking Rocket League…" };
    // The controller exits on EOF, even when the watcher disappears. Ignore unrelated SDK logs.
    child.stdin.on("error", () => {});
    child.on("error", () => { status = failed; });
    createInterface({ input: child.stdout }).on("line", line => {
      if (!line.startsWith("WATCH ") || line.length > 1024 || terminal.has(status.state)) return;
      let event;
      try { event = JSON.parse(line.slice(6)); } catch { return; }
      if (typeof event?.message !== "string" || (!active.has(event.state) && !terminal.has(event.state)) ||
          (status.state === "stopping" && !terminal.has(event.state))) return;
      status = { ...status, state: event.state, message: event.message };
      for (const field of ["generation", "attempts"]) {
        if (Number.isSafeInteger(event[field]) && event[field] >= 0) status[field] = event[field];
      }
      if (typeof event.success === "boolean") status.success = event.success;
      else delete status.success;
    });
    child.once("close", () => {
      if (active.has(status.state)) status = status.state === "stopping"
        ? { ...status, state: "stopped", message: "Playback stopped." } : failed;
      child = null;
    });
    return status;
  }
  command.close = stop;
  return command;
}
