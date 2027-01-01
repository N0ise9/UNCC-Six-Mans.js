import { execFile } from "node:child_process";
import { randomUUID } from "node:crypto";
import fs from "node:fs";
import { createServer } from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import { parseWatchRoute } from "./study-drills.mjs";
import { resourceReader } from "./study-resources.mjs";
import { completedAcademy } from "./practice-match.mjs";

const practice = fileURLToPath(new URL("../practice/", import.meta.url));
const python = path.join(practice, ".local", "test311", "Scripts", "python.exe");
const launchTraining = mode => promisify(execFile)(python, ["-u", "start.py", mode],
  { cwd: practice, windowsHide: true, shell: false, timeout: 30000 });

function mark(file) {
  if (!fs.existsSync(file)) fs.writeFileSync(file, "true", { flag: "wx", mode: 0o600 });
}

export function trainingCommands(folder, status, launch = launchTraining) {
  const pause = path.join(folder, "training.paused");
  const enabled = () => fs.existsSync(path.join(folder, "academy", "enabled"));
  return async action => {
    const ai = status();
    const academy = enabled();
    const match = academy && fs.existsSync(path.join(folder, "match", "enabled"));
    if (academy || action === "stop") {
      fs.mkdirSync(folder, { recursive: true });
      mark(pause);
      mark(path.join(folder, "replays.stop"));
    }
    if (action === "stop") {
      if (ai.competitive?.running || fs.existsSync(path.join(folder, "competitive", "enabled")))
        mark(path.join(folder, "competitive", "paused"));
      if (academy) mark(path.join(folder, ai.match ? "match" : "academy", "paused"));
      // A transient read failure must not strand a running match trainer.
      if (match && !ai.match) mark(path.join(folder, "match", "paused"));
      return ai.watching || ai.competitive?.running ? "stopping" : "stopped";
    }
    if (action !== "start" || ai.stopping || ai.competitive?.running || (ai.watching && !ai.continuous))
      throw Error("Training is busy.");
    if (academy && completedAcademy(ai.academy) && !match) return "stopped";
    if (!ai.continuous) await launch(match && ai.competitive?.enabled ? "--match-only" : "--training-only");
    // start.py alone clears the chosen pause marker after checking the worker lock.
    // Never clear the legacy pause on a switch between training modes.
    const next = status();
    if (academy && completedAcademy(next.academy) && !next.match) return "stopped";
    if (!next.continuous || enabled() !== academy) throw Error("Trainer did not start.");
    if (!academy) fs.rmSync(pause, { force: true });
    return "running";
  };
}

export function competitiveCommands(folder, status, launch = launchTraining) {
  return async action => {
    const ai = status();
    const c = ai.competitive;
    if (action === "stop" && fs.existsSync(path.join(folder, "competitive"))) {
      mark(path.join(folder, "competitive", "paused"));
      return { state: c?.running ? "stopping" : "stopped" };
    }
    if (action !== "start" || !c || !completedAcademy(ai.academy) || !ai.match ||
        (!c.parentGeneration && ai.match.stage !== 7) ||
        ai.watching || ai.stopping || c.stopping) throw Error("Competitive training unavailable.");
    if (!c.running) await launch("--competitive-only");
    const next = status();
    if (!next.competitive?.running || next.watching) throw Error("Competitive trainer did not start.");
    return { state: "running" };
  };
}

// Keep file names, paths and commands out of the dashboard protocol. The
// Python host resolves both opaque IDs against its own current catalog.
const lanChoice = /^(?:norm(?:-[1-9][0-9]{0,14})?|b-[0-9a-f]{16})$/;
export function parseLanRoute(url) {
  if (url === "/lan/list") return ["list"];
  if (!url.startsWith("/lan/save/")) return null;
  const choices = url.slice("/lan/save/".length).split("/");
  if (choices.length !== 2 && !(choices.length === 3 &&
      ["champion", "league", "learner", "protected", "standard"].includes(choices[2]))) return null;
  return choices.slice(0, 2).every(id => lanChoice.test(id)) ? ["save", ...choices] : null;
}

export function lanCommands(run = promisify(execFile)) {
  return async args => {
    const { stdout } = await run(python, ["-B", "lan_lineup.py", ...args],
      { cwd: practice, windowsHide: true, shell: false, timeout: 105000 });
    return JSON.parse(stdout);
  };
}

// The same dashboard may stay open while the Academy finishes. Check the
// active phase for each authenticated request before consulting the catalog.
export function matchLanCommands(status, run) {
  const teams = lanCommands(run);
  return args => {
    if (!status()?.match || args.some(id => id.startsWith("norm-"))) return null;
    return teams(args);
  };
}

// Phase 2 uses its own watcher. Starting or stopping it must never write a
// trainer pause marker or switch models.
export function playCommands(status, run = promisify(execFile)) {
  return async action => {
    if (!["start", "stop"].includes(action) || (action === "start" && !status()?.match))
      throw Error("Match play unavailable.");
    await run(python, ["-B", "play_match.py", action],
      { cwd: practice, windowsHide: true, shell: false, timeout: 105000 });
    return { state: action === "start" ? "starting" : "stopping" };
  };
}

// A recording request always names a numeric match and a decision offset.
// Leave the two existing snapshot endpoints and their conditional reads intact.
function brainRoute(url) {
  const feed = /^\/brain\/(training|lan)(?:\?after=(\d{1,15}))?$/.exec(url);
  if (feed) return { source: feed[1], after: feed[2] && Number(feed[2]) };
  const list = /^\/brain\/training\?games(?:&watch=([1-9]\d{0,14}))?$/.exec(url);
  if (list) return { source: "training", query: { games: true, watch: list[1] && Number(list[1]) } };
  const part = /^\/brain\/training\?game=([1-9]\d{0,14})&start=(0|[1-9]\d{0,4})$/.exec(url);
  if (part && Number(part[2]) < 15000)
    return { source: "training", query: { game: Number(part[1]), start: Number(part[2]) } };
}

// The local file dashboard gets a new capability each time the watcher
// starts. LAN catalog scans and saves serialize independently of training.
export async function listenForTraining(command, watch = null, lan = null, play = null, brain = null, competitive = null,
  resources = resourceReader()) {
  const token = randomUUID();
  const busy = new Set();
  let port;
  const server = createServer({ requestTimeout: 5000, headersTimeout: 5000 }, async (req, res) => {
    const end = code => res.writeHead(code).end();
    res.setHeader("Cache-Control", "no-store");
    const drill = watch && parseWatchRoute(req.url);
    const lineup = lan && parseLanRoute(req.url);
    const playing = play && ["/play/start", "/play/stop"].includes(req.url);
    const reading = brain && brainRoute(req.url);
    const hardware = req.url === "/resources";
    const competing = competitive && ["/competitive/start", "/competitive/stop"].includes(req.url);
    if (req.headers.host !== "127.0.0.1:" + port || req.headers.origin !== "null" ||
        (!lineup && !drill && !playing && !reading && !competing && !hardware && !["/start", "/stop"].includes(req.url)) || req.headers["transfer-encoding"] ||
        Number(req.headers["content-length"] ?? 0) !== 0) return end(403);
    res.setHeader("Access-Control-Allow-Origin", "null");
    if (req.method === "OPTIONS") {
      if (req.headers["access-control-request-method"] !== "POST" ||
          req.headers["access-control-request-headers"]?.toLowerCase() !== "x-norm-token") return end(403);
      res.setHeader("Access-Control-Allow-Headers", "X-Norm-Token");
      res.setHeader("Access-Control-Allow-Methods", "POST");
      res.setHeader("Access-Control-Allow-Private-Network", "true");
      return end(204);
    }
    if (req.method !== "POST" || req.headers["x-norm-token"] !== token) return end(403);
    const group = reading || drill || hardware ? null : playing ? "play" : lineup ? "lan" : "training";
    if (busy.has(group)) return end(409);
    if (group) busy.add(group);
    try {
      const result = hardware ? resources() : reading ? await brain(reading.source, reading.query) :
        competing ? await competitive(req.url.slice("/competitive/".length)) :
        playing ? await play(req.url.slice("/play/".length)) :
        lineup ? await lan(lineup) : drill ? await watch(drill) : { state: await command(req.url.slice(1)) };
      if (lineup && result === null) return end(403);
      if (reading?.after !== undefined && reading.after === result?.sample?.updated) return end(204);
      res.writeHead(200, { "Content-Type": "application/json" }).end(JSON.stringify(result));
    } catch {
      end(503);
    } finally {
      busy.delete(group);
    }
  });
  await new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", resolve);
  });
  port = server.address().port;
  return { config: { port, token }, close() {
    resources.close?.();
    watch?.close?.();
    server.close();
    server.closeAllConnections();
  } };
}
