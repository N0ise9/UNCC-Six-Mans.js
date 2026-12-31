// Local post-match study. Never subscribes to a game process, sends a
// command to the game or changes the Companion's capture and upload paths.
import { createHash, randomUUID } from "node:crypto";
import { execFileSync } from "node:child_process";
import { createRequire } from "node:module";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { setTimeout as wait } from "node:timers/promises";
import { parseArgs } from "node:util";
import { parse as dotenv } from "dotenv";
import { buildReviewReader, readReview } from "./build-replay-reader.mjs";
import { compareReplay } from "./compare-replay.mjs";
import { practiceReader } from "./practice-summary.mjs";
import { brainReader } from "./study-brain.mjs";
import { loadHistory } from "./study-history.mjs";
import { readLive } from "./study-live.mjs";
import { competitiveCommands, lanCommands, listenForTraining, matchLanCommands, playCommands, trainingCommands } from "./study-controls.mjs";
import { watchCommands } from "./study-drills.mjs";

const project = fileURLToPath(new URL("../", import.meta.url));
const require = createRequire(import.meta.url);
require("tsx/cjs");
const { learnMotion } = require("../src/runtime/walkthroughForecast.ts");
const { learnMatch } = require("../src/runtime/walkthroughLearningSamples.ts");
const { reviewSequences } = require("../src/runtime/walkthroughSequences.ts");
const { attachDecisionStates } = require("../src/runtime/walkthroughOutcomes.ts");

const hash = (s) => createHash("sha256").update(s).digest("hex");
const script = (name, obj) => "window." + name + "=" + JSON.stringify(obj).replaceAll("<", "\\u003c") + ";\n";
const template = (name) => fs.readFileSync(path.join(project, "scripts", name), "utf8");
// Bundle once for the local file:// dashboard. The 2D view and the learner
// never load a WebGL renderer. The browser needs no network connection.
export function spectatorBundle() {
  const { outputFiles } = require("esbuild").buildSync({
    entryPoints: [path.join(project, "scripts", "study-spectator.js")],
    bundle: true, format: "iife", globalName: "NormSpectator", minify: true,
    write: false, platform: "browser", target: "es2022", legalComments: "inline",
  });
  const license = fs.readFileSync(path.join(path.dirname(require.resolve("three")), "..", "LICENSE"), "utf8");
  return "/*\n" + license + "\n*/\n" + outputFiles[0].text;
}
const json = (file, fallback) => (fs.existsSync(file) ? JSON.parse(fs.readFileSync(file, "utf8")) : fallback);
const slotCount = 6;
const first = (a, b) => a.at - b.at;
const newest = (a, b) => b.at - a.at;

// Stage alongside the old version. Readers always see a complete snapshot.
function save(file, contents) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  const staged = file + "." + randomUUID() + ".new";
  try {
    fs.writeFileSync(staged, contents, { flag: "wx", mode: 0o600 });
    fs.renameSync(staged, file);
  } finally {
    fs.rmSync(staged, { force: true });
  }
}

export function analyze(decoded, modified, since) {
  const { players, frames, size, events, sampleMs, durationMs, startedAt: at, study } = decoded;
  const linked = players.filter((p) => p.linked);
  if (
    !Number.isSafeInteger(at) ||
    at < since ||
    at > modified + 60000 ||
    linked.length !== 1 ||
    !study?.frames ||
    !frames.length ||
    !Number.isFinite(durationMs)
  )
    return;
  const end = Math.max(modified, at + durationMs);
  const row = { at, end, size, frames: frames.length, study };
  // Native observations are meaningful for 4v4 even when Norm cannot
  // validate the role model. Never relabel it as 3v3.
  if (![1, 2, 3].includes(size)) return { row };
  const id = linked[0].id;
  // Use every named touch to evaluate pressure and the next possession.
  // learnMatch itself restricts the decision examples to the selected car.
  const touches = players.map((p) => ({
    playerId: p.id,
    average: null,
    observed: 0,
    scored: 0,
    touches: events
      .filter((e) => e.label === "Touch" && e.playerId === p.id)
      .map((e) => ({ t: e.t, score: null, detail: "" })),
  }));
  // Decisions and results use exact recorded times. The motion estimator
  // alone needs the evenly spaced buckets for its one-second targets.
  const actual = frames.map(({ observedMs, ...f }) => ({ ...f, t: observedMs ?? f.t }));
  const samples = learnMatch(players, actual, events, size, sampleMs, touches);
  reviewSequences(players, actual, events, size, sampleMs, samples, [], true);
  attachDecisionStates(players, actual, size, samples, events, sampleMs);
  const observations = (samples.find((s) => s.playerId === id)?.observations ?? []).filter((o) => o.state);
  const motion = learnMotion(players, frames, events, size, sampleMs);
  row.tactics = observations.map(({ t, role, scenario, choice, outcome, followUp }) => ({
    t,
    role,
    scenario,
    choice,
    outcome,
    later: followUp?.outcome,
  }));
  const model = motion || observations.length ? { at, end, size, motion, observations } : undefined;
  // An incomplete roster can still yield some native measurements. Never
  // invent a successful touch, or a decision, to fill a gap in the tracks.
  let detail;
  try {
    detail = compareReplay(decoded);
  } catch (err) {
    if (err.message !== "No continuous tracked play for this player.") throw err;
    return { row, model };
  }
  const { checks, choices, mechanics, roles } = detail;
  const { windows, near, unclear, different } = choices;
  Object.assign(row, {
    mechanics: mechanics.counts,
    flightsHit: mechanics.episodes.filter((e) => e.kind === "flight" && e.touches > 0).length,
    roles: roles[0]?.rotations.length ?? 0,
    choices: { windows, near, unclear, different },
    contacts: checks.contacts,
    ball: checks.ball.find((r) => r.horizonMs === 1000),
  });
  return { row, model, detail };
}

export function mergeLive(state, game) {
  if (!game?.id || Date.parse(game.start) < Date.parse(state.since)) return false;
  const old = state.live[game.id];
  // A revised reader may obtain extra measurements from a retained capture.
  if (
    old?.source === "live" &&
    game.source === "live" &&
    old.end === game.end &&
    old.slowerTrials == null &&
    game.slowerTrials != null &&
    old.finished === game.finished
  ) {
    state.live[game.id] = { ...old, ...game, size: game.size ?? old.size };
    return true;
  }
  if (
    old &&
    ((old.finished && !game.finished) ||
      (old.finished === game.finished &&
        ((old.source === "live" && game.source === "history") ||
          (old.source === game.source && Date.parse(old.end) >= Date.parse(game.end)))))
  )
    return false;
  state.live[game.id] = { ...game, size: game.size ?? old?.size ?? null };
  return true;
}

export function keepModel(games) {
  const byStart = new Map();
  for (const g of games) if (g && [1, 2, 3].includes(g.size)) byStart.set(g.at, g);
  const all = [...byStart.values()].sort(newest);
  return [1, 2, 3].flatMap((size) => all.filter((g) => g.size === size).slice(0, 240));
}

// Each step is an existing model check, never a share of a target number
// of matches. The score belongs to the dashboard and cannot enable advice.
export function readinessReport(learned) {
  function describe(model, movement) {
    const result = model?.readiness?.();
    const rows = (result?.rows ?? []).map((row) => {
      // Norm compares two actions in the same role, situation and time
      // window. An accepted action on its own cannot supply that comparison.
      const paired =
        movement ||
        result.rows.some(
          (other) =>
            other.role === row.role && other.scenario === row.scenario && other.choice !== row.choice && other.ready
        );
      // Up to 40 points for training coverage, 40 for the limiting
      // validation sample, then quality and (for tactics) a usable pair.
      // Rounding can never promote a row through a model check.
      let percent = 0;
      if (row.observed) percent = 5 + Math.floor(35 * row.train);
      if (row.tests) percent = 40 + Math.floor(40 * row.test);
      if (row.ready) percent = paired ? 100 : 90;
      return { ...row, paired, percent };
    });
    return {
      rows,
      enough: result?.enough ?? false,
      passed: result?.passed ?? false,
      tests: model?.metrics?.examples ?? 0,
      testGames: (movement ? model?.metrics?.validationGames : model?.metrics?.games) ?? 0,
    };
  }
  return {
    motion: describe(learned?.motion, true),
    short: describe(learned?.short, false),
    long: describe(learned?.long, false),
  };
}

export function modelReport(games, fit) {
  const before = Date.now();
  return [1, 2, 3].map((size) => {
    const learned = fit(games, size, before);
    return {
      size,
      games: learned?.games ?? 0,
      movement: learned?.movement ?? 0,
      observations: learned?.observations ?? 0,
      validatedContexts: learned?.motion.metrics.validatedContexts ?? 0,
      short: learned?.short.passed ?? false,
      long: learned?.long.passed ?? false,
      readiness: readinessReport(learned),
    };
  });
}

function replayFiles(folders, since, time) {
  const files = [];
  for (const folder of folders) {
    if (!fs.existsSync(folder)) continue;
    for (const dirent of fs.readdirSync(folder, { withFileTypes: true })) {
      if (!dirent.isFile() || !/\.replay$/i.test(dirent.name)) continue;
      const file = path.join(folder, dirent.name);
      const stat = fs.statSync(file, { throwIfNoEntry: false });
      if (!stat || stat.size === 0 || stat.mtimeMs < since || time - stat.mtimeMs < 5000) continue;
      const key = hash(file.toLowerCase() + "|" + stat.size + "|" + stat.mtimeMs);
      files.push({ file, key, at: Math.ceil(stat.mtimeMs), size: stat.size });
    }
  }
  return files.sort(first);
}

function localFolders() {
  const roots = new Set([path.join(process.env.USERPROFILE, "Documents")]);
  const docs = execFileSync(
    "powershell.exe",
    [
      "-NoProfile",
      "-NonInteractive",
      "-Command",
      "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8;[Environment]::GetFolderPath('MyDocuments')",
    ],
    { encoding: "utf8", windowsHide: true, timeout: 10000 }
  )
    .trim()
    .replace(/^\uFEFF/, "");
  if (docs) roots.add(docs);
  return [...roots].flatMap((dir) =>
    ["Demos", "DemosEpic"].map((f) => path.join(dir, "My Games", "Rocket League", "TAGame", f))
  );
}

// Keep the driving dashboard independent of player selection, history, replay
// decoding and the study fit. Leave both archive files untouched.
export function observer({ root, companion, folders, reader, owner, since, fit, decode, practiceOnly = false }) {
  const index = path.join(root, "state.json"),
    model = path.join(root, "model.json");
  const empty = { version: 1, since, owner: hash(owner), live: {}, seen: {}, replays: {}, slot: 0 };
  const state = practiceOnly ? empty : json(index, empty);
  if (state.version !== 1 || state.owner !== hash(owner)) throw Error("The study belongs to a different selection.");
  let games = practiceOnly ? [] : json(model, { version: 1, games: [] }).games;
  const cutoff = Date.parse(state.since),
    revisions = new Map();
  const matches = path.join(companion, "captures", "matches");
  const readPractice = practiceReader(root, alive);
  let dirty = true,
    modelDirty = !practiceOnly,
    fastRevision,
    publishedPractice,
    models = [];
  const add = (row) => {
    if (mergeLive(state, row)) dirty = true;
  };

  async function scanLive(paused = () => false) {
    if (practiceOnly) return;
    if (!fs.existsSync(matches)) return;
    for (const entry of fs.readdirSync(matches, { withFileTypes: true })) {
      if (!entry.isFile() || !/\.jsonl\.gz$/i.test(entry.name)) continue;
      const file = path.join(matches, entry.name),
        stat = fs.statSync(file, { throwIfNoEntry: false });
      if (!stat || !stat.size || stat.mtimeMs < cutoff) continue;
      const prior = revisions.get(file);
      if (prior?.size === stat.size && prior.time === stat.mtimeMs) continue;
      // Check for a sealed gzip shortly after the writer stops. Incomplete
      // captures stay provisional and never become replay training trials.
      if (prior && Date.now() - prior.read < 15000 && Date.now() - stat.mtimeMs < 1800) continue;
      if (paused()) return;
      const row = await readLive(file, { allowPartial: true });
      if (paused()) return;
      if (row) {
        add(row);
        revisions.set(file, { size: stat.size, time: stat.mtimeMs, read: Date.now() });
      }
    }
    for (const file of revisions.keys()) if (!fs.existsSync(file)) revisions.delete(file);
  }

  function insert({ row, model: training, detail }) {
    const old = state.replays[row.at];
    if (old && old.frames >= row.frames) return;
    if (detail) {
      const slot = old?.slot ?? (state.slot++ % slotCount) + 1;
      const directory = "match-" + slot;
      const dir = path.join(root, directory);
      for (const earlier of Object.values(state.replays))
        if (earlier.slot === slot) {
          delete earlier.slot;
          delete earlier.detail;
        }
      save(path.join(dir, "Comparison.html"), template("comparison-report.html"));
      save(path.join(dir, "comparison-data.js"), script("COMPARISON", { ...detail, studyAt: row.at }));
      Object.assign(row, { detail: directory + "/Comparison.html", slot });
    }
    state.replays[row.at] = row;
    games = keepModel([...games.filter((g) => g.at !== row.at), training]);
    dirty = modelDirty = true;
  }

  async function scanReplays(time = Date.now(), paused = () => false) {
    if (practiceOnly) return;
    for (const f of replayFiles(folders, cutoff, time)) {
      const prior = state.seen[f.key];
      if (prior && (!prior.retry || prior.retry > time)) continue;
      if (paused()) return;
      if (f.size > 32 * 1024 * 1024) {
        state.seen[f.key] = { issue: true };
        dirty = true;
        continue;
      }
      let decoded;
      try {
        decoded = decode ? await decode(f.file) : await readReview(reader, ["--study", f.file], owner);
        if (paused()) return;
      } catch {
        const attempts = (prior?.attempts ?? 0) + 1;
        state.seen[f.key] = { attempts, issue: true, retry: attempts < 3 ? time + attempts * 30000 : null };
        dirty = true;
        continue;
      }
      const current = fs.statSync(f.file, { throwIfNoEntry: false });
      if (!current || current.size !== f.size || Math.ceil(current.mtimeMs) !== f.at) continue;
      let result;
      try {
        result = analyze(decoded, f.at, cutoff);
      } catch {
        // One broken replay must not prevent later files from being studied.
        state.seen[f.key] = { issue: true };
        dirty = true;
        continue;
      }
      if (result) insert(result);
      state.seen[f.key] = { issue: !result && !decoded.startedAt };
      dirty = true;
    }
  }

  // The local car changes much faster than the study. Keep the short feed
  // independent of replay parsing, the study fit and the full history file.
  function publishPractice(practice = readPractice(), updated = new Date().toISOString()) {
    const revision = JSON.stringify(practice);
    if (revision === fastRevision) return false;
    save(path.join(root, "practice-data.js"), script("PRACTICE", { updated, practice }));
    fastRevision = revision;
    return true;
  }

  function publish(enabled, force = false, studyOnly = false) {
    if (studyOnly && !dirty && !force) return;
    const practice = readPractice();
    const revision = JSON.stringify(practice);
    if (!dirty && !force && revision === publishedPractice) return;
    if (modelDirty) {
      models = modelReport(games, fit);
      save(model, JSON.stringify({ version: 1, games }));
      modelDirty = false;
    }
    const replays = Object.values(state.replays).sort(newest);
    const live = Object.values(state.live).sort((a, b) => Date.parse(b.start) - Date.parse(a.start));
    const summary = {
      updated: new Date().toISOString(),
      since: state.since,
      enabled: enabled && !practiceOnly,
      issues: Object.values(state.seen).filter((f) => f.issue).length,
      models,
      practice,
      replays,
      live: live.map(({ id, ...rest }) => rest),
    };
    if (!practiceOnly && (dirty || force)) save(index, JSON.stringify(state));
    publishPractice(practice, summary.updated);
    save(path.join(root, "study-data.js"), script("STUDY", summary));
    if (dirty || force) save(path.join(root, "Study.html"), template("study-report.html"));
    publishedPractice = revision;
    dirty = false;
    return { replays: replays.length, live: live.length, issues: summary.issues, models };
  }
  return { add, scanLive, scanReplays, publish, publishPractice, readPractice, since: state.since };
}

function alive(pid) {
  if (!Number.isSafeInteger(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
}

async function main() {
  const { values: v } = parseArgs({
    options: {
      watch: { type: "boolean" },
      once: { type: "boolean" },
      status: { type: "boolean" },
      stop: { type: "boolean" },
      "history-home": { type: "string" },
      help: { type: "boolean" },
    },
  });
  if (v.help || !Object.keys(v).length) {
    console.log("npm run review:study -- --watch | --once [--history-home <bot folder>] | --status | --stop");
    return;
  }
  if ([v.watch, v.once, v.stop, v.status].filter(Boolean).length !== 1 || (v["history-home"] && !v.once))
    throw Error("Choose one study operation. History can only run once.");
  const root = path.join(process.env.LOCALAPPDATA, "Norm Replay Study");
  const companion = path.join(process.env.LOCALAPPDATA, "Norm Companion");
  const player = path.join(companion, "player-id.txt");
  const lock = path.join(root, "running.json"),
    stop = path.join(root, "stop-request");
  fs.mkdirSync(root, { recursive: true });
  const running = json(lock, null),
    active = alive(running?.pid);
  if (v.status || v.stop) {
    if (active && v.stop) save(stop, running.token);
    console.log(active ? (v.stop ? "Stop requested" : "Watching") : "Stopped", path.join(root, "Study.html"));
    return;
  }
  if (active) throw Error("A study is already running.");
  if (running) fs.unlinkSync(lock);
  const token = randomUUID();
  fs.writeFileSync(lock, JSON.stringify({ pid: process.pid, token }), { flag: "wx" });
  const controlsFile = path.join(root, "training-controls.js");
  let controls;
  try {
    try {
      save(path.join(root, "study-spectator.js"), spectatorBundle());
    } catch (error) {
      console.warn("3D camera unavailable. Continuing in 2D.", error.message);
    }
    const local = path.join(process.env.LOCALAPPDATA, "Norm Practice");
    const folder = fs.existsSync(local) ? fs.realpathSync.native(local) : local;
    const academy = fs.existsSync(path.join(folder, "academy", "enabled"));
    if (academy && v["history-home"]) throw Error("History import is paused during Academy training.");
    const selected = () => !academy && fs.existsSync(player) ? fs.readFileSync(player, "utf8").trim() : "";
    const owner = selected();
    if (!owner && !academy) throw Error("Select a player in Companion.");
    const fitStudy = academy ? null : require("../src/runtime/walkthroughStudy.ts").fitStudy;
    const reader = academy ? null : buildReviewReader(project);
    const midnight = new Date();
    midnight.setHours(0, 0, 0, 0);
    const scan = observer({
      root,
      companion,
      folders: academy ? [] : localFolders(),
      practiceOnly: academy,
      reader,
      owner,
      since: midnight.toISOString(),
      fit: fitStudy,
    });
    if (v["history-home"]) {
      const home = path.resolve(v["history-home"]);
      const env = { ...dotenv(fs.readFileSync(path.join(home, ".env"))), NORM_HOME: home };
      for (const row of await loadHistory({ since: scan.since, player: owner, env, includePartial: true }))
        scan.add(row);
    }
    const samePlayer = () => selected() === owner;
    if (!samePlayer()) throw Error("Player changed.");
    const paused = () => academy || fs.existsSync(path.join(folder, "training.paused"));
    if (v.watch) {
      try {
        controls = await listenForTraining(trainingCommands(folder, scan.readPractice),
          academy ? null : watchCommands(), academy ? matchLanCommands(scan.readPractice) : lanCommands(),
          academy ? playCommands(scan.readPractice) : null, academy ? brainReader(folder) : null,
          academy ? competitiveCommands(folder, scan.readPractice) : null);
      } catch {
        console.warn("Training controls unavailable. The study will continue.");
      }
    }
    save(controlsFile, script("NORM_TRAINING", controls?.config ?? null));
    if (!v.watch || !paused()) {
      await scan.scanLive(v.watch ? paused : undefined);
      await scan.scanReplays(Date.now(), v.watch ? paused : undefined);
    }
    console.log(scan.publish(!!v.watch, true));
    if (!v.watch) return;
    let exit = false;
    process.on("SIGINT", () => {
      exit = true;
    });
    process.on("SIGTERM", () => {
      exit = true;
    });
    try {
      let next = 0, nextCapture = Date.now() + 2500, nextFull = Date.now() + 30000;
      while (!exit) {
        await wait(500);
        if (!samePlayer() || (fs.existsSync(stop) && fs.readFileSync(stop, "utf8") === token)) break;
        try {
          scan.publishPractice();
          if (Date.now() < nextCapture) continue;
          nextCapture = Date.now() + 2500;
          if (!paused()) {
            await scan.scanLive(paused);
            if (!paused() && Date.now() >= next) {
              await scan.scanReplays(Date.now(), paused);
              next = Date.now() + 20000;
            }
          }
          const studyOnly = Date.now() < nextFull;
          scan.publish(true, false, studyOnly);
          if (!studyOnly) nextFull = Date.now() + 30000;
        } catch {
          // Sharing violations and transient locks must not lose the next match.
          save(path.join(root, "last-issue.txt"), new Date().toISOString() + "  Could not finish scan. Retrying.");
          await wait(5000);
        }
      }
    } finally {
      scan.publish(false, true);
    }
  } finally {
    controls?.close();
    if (controls) save(controlsFile, script("NORM_TRAINING", null));
    if (json(lock, null)?.token === token) fs.unlinkSync(lock);
    if (fs.existsSync(stop) && fs.readFileSync(stop, "utf8") === token) fs.unlinkSync(stop);
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url))
  main().catch(() => {
    console.error("Study could not start. Check player selection, build tools, study files and running status.");
    process.exitCode = 1;
  });
