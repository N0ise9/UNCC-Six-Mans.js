import { createHash } from "node:crypto";
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { setTimeout as sleep } from "node:timers/promises";
import { fileURLToPath, pathToFileURL } from "node:url";
import { parseArgs } from "node:util";
import { addGame, modes, pairs, reader, save, syncLibrary } from "./practice-corpus.mjs";
import { fitReplayMotion, poolReplayMotion } from "./practice-motion.mjs";
import { sceneRefresh } from "./practice-scenes.mjs";

const action = { release: "strike", keepClose: "control", closeDown: "challenge", hold: "shadow",
  push: "support", cover: "cover" };
const mean = a => a[1] / a[0];
const variance = a => Math.max(0, a[2] / a[0] - mean(a) ** 2) / (a[0] - 1);

// Compare the same choices within the same role and position. The separate
// validation set must also favor the winner. These are associations, not
// causal estimates, so they only break close calls in the driving policy.
export function fitChoices(train, check) {
  const values = {};
  let compared = 0;
  for (const [key, a] of Object.entries(train)) {
    const state = key.slice(0, key.lastIndexOf("/"));
    const [role, scenario, cover] = state.split("/");
    const [left, right] = pairs[scenario];
    if (!key.endsWith("/" + left)) continue;
    const other = state + "/" + right;
    const b = train[other], c = check[key], d = check[other];
    if (!b || !c || !d || Math.min(a[0], b[0]) < 12 || Math.min(c[0], d[0]) < 6) continue;
    compared++;
    const delta = mean(a) - mean(b);
    const test = mean(c) - mean(d);
    if (Math.abs(delta) < Math.max(0.05, 2 * Math.sqrt(variance(a) + variance(b))) ||
        Math.sign(delta) * test < 0.025) continue;
    const winner = delta > 0 ? left : right;
    if (winner === "push" && (scenario === "teammatePush" || role === "last" || cover === "0")) continue;
    if (winner === "closeDown" && role === "last" && cover === "0") continue;
    const bonus = Math.min(0.14, Math.abs(delta) * 0.5);
    values[state] = [action[winner], action[delta > 0 ? right : left], +bonus.toFixed(4)];
  }
  return { values, compared };
}

export function includeStudy(corpus, games, duplicates = new Set()) {
  const seen = new Set();
  let used = 0;
  for (const g of games) {
    if (!g || !Number.isSafeInteger(g.at) || g.at <= 0 || !Number.isSafeInteger(g.end) ||
        !modes.includes(g.size) || !Array.isArray(g.observations) || g.observations.length > 512) continue;
    const key = g.size + "/" + g.at;
    if (seen.has(key) || duplicates.has(key)) continue;
    const digest = createHash("sha256").update("local-study/" + key).digest("hex");
    if (addGame(corpus, digest, g.size, g.end - g.at, g.observations, g.motion)) {
      seen.add(key);
      used++;
    }
  }
  return used;
}

export function fitReplays(snapshot, games = [], duplicates = new Set()) {
  if (snapshot.through || snapshot.scanned !== snapshot.base) throw Error("Incomplete scan.");
  // Study data can roll off. Re-merge it from scratch on a private copy.
  const corpus = structuredClone(snapshot.corpus);
  const local = includeStudy(corpus, games, duplicates);
  const sharedMotion = poolReplayMotion(modes.map(size => corpus[size].train.motion));
  const models = {};
  for (const size of modes) {
    const { train, check } = corpus[size];
    const moves = fitReplayMotion(train.motion, check.motion, sharedMotion);
    const choices = fitChoices(train.actions, check.actions);
    models[size] = {
      tactics: choices.values, motion: moves.values,
      metrics: {
        trained: train.games, held: check.games, decisions: train.decisions + check.decisions,
        followups: train.followups + check.followups, movements: train.movements + check.movements,
        compared: choices.compared, validated: Object.keys(choices.values).length, forecast: moves.metrics,
      },
    };
  }
  return { version: 1, library: snapshot.scanned - snapshot.skipped, skipped: snapshot.skipped, local, models };
}

async function overlap(db, games, latest) {
  // Check equal start and mode only when the library actually overlaps the
  // study. No private replay bytes or player identifiers are sent.
  const list = games.filter(g => g?.at <= latest && modes.includes(g.size));
  if (!list.length) return new Set();
  const { rows } = await db.query(`SELECT t.n, t.ms FROM unnest($1::int[],$2::bigint[]) AS t(n,ms)
    WHERE EXISTS (SELECT 1 FROM norm_stats.pro_replay_training p
      WHERE p.team_size=t.n AND p.model_version IN (1,2)
      AND p.started_at=to_timestamp(t.ms/1000.0))`, [list.map(g => g.size), list.map(g => g.at)]);
  return new Set(rows.map(row => row.n + "/" + row.ms));
}

async function refresh(home, root, stopped) {
  const db = reader(home);
  db.on("error", () => {});
  try {
    await db.connect();
    const state = await syncLibrary(db, path.join(root, "replay-totals.json"), console.log, stopped);
    if (!state || stopped()) return;
    const file = path.join(process.env.LOCALAPPDATA, "Norm Replay Study", "model.json");
    const study = fs.existsSync(file) ? JSON.parse(fs.readFileSync(file, "utf8")) : { version: 1, games: [] };
    if (study.version !== 1 || !Array.isArray(study.games) || study.games.length > 720)
      throw Error("Invalid local study.");
    const duplicates = await overlap(db, study.games, state.latest);
    if (stopped()) return;
    const model = fitReplays(state, study.games, duplicates);
    const output = path.join(root, "replays.json");
    if (fs.existsSync(output) && fs.readFileSync(output, "utf8") === JSON.stringify(model)) return false;
    save(output, model);
    console.log(`Updated from ${model.library} library games and ${model.local} local games.`);
    for (const [size, m] of Object.entries(model.models))
      console.log(`${size}v${size}: ${m.metrics.decisions} decisions, ${m.metrics.movements} movements, ` +
        `${m.metrics.validated} tactical and ${m.metrics.forecast.validatedContexts} movement contexts passed ` +
        `(${m.metrics.forecast.transferredContexts} learned across modes)`);
    return true;
  } finally {
    await db.end().catch(() => {});
  }
}

const practiceDir = fileURLToPath(new URL("../practice/", import.meta.url));

function trainer(dir, env, args, launch, optional = false) {
  const python = path.join(dir, ".local", env, "Scripts", "python.exe");
  if (optional) {
    try {
      if (![python, path.join(dir, args[0])].every(file => fs.statSync(file, { throwIfNoEntry: false })?.isFile()))
        return null;
    } catch { return null; }
  }
  return () => new Promise((resolve, reject) => {
    const worker = launch(python, ["-u", ...args], { cwd: dir, windowsHide: true, stdio: ["ignore", "inherit", "inherit"] });
    worker.once("error", reject);
    worker.once("exit", code => code === 0 ? resolve() : reject(Error("Trainer unavailable.")));
  });
}

export function neuralTrainer(dir = practiceDir, launch = spawn) {
  return trainer(dir, "neural311", ["neural_train.py", "--watch"], launch, true);
}

// A replay scan can last longer than a generation. Let the next simulation
// use the last complete snapshots while the scanner publishes new ones.
export async function runLearner({ watch, train, scan, collect, simulate, neural, stopped, wait = sleep, warn = console.warn }) {
  if (!watch) {
    await scan();
    if (train && collect && !stopped()) {
      try { await collect(stopped); }
      catch (err) { warn("Replay starts unavailable. Keeping previous starts.", err.code ?? ""); }
    }
    if (train && !stopped()) await simulate();
    return;
  }
  async function repeat(work, pause, label) {
    while (!stopped()) {
      let seconds = pause;
      try {
        await work();
      } catch (error) {
        warn(label + " interrupted. Keeping saved progress and retrying.", error.code ?? "");
        seconds = pause || 30;
      }
      for (let i = 0; i < seconds && !stopped(); i++) await wait(1000);
    }
  }
  await Promise.all([
    repeat(scan, 120, "Replay update"),
    train && repeat(simulate, 0, "Simulation"),
    train && collect && repeat(() => collect(stopped), 120, "Replay sampling"),
    // This worker runs across generations. Wait for its final save on stop,
    // and back off even after an unexpected exit with code zero.
    train && neural && repeat(neural, 30, "Neural training"),
  ]);
}

async function main() {
  const { values: v } = parseArgs({ options: {
    "bot-home": { type: "string" }, watch: { type: "boolean" }, train: { type: "boolean" },
    stop: { type: "boolean" }, status: { type: "boolean" },
  } });
  const local = path.join(process.env.LOCALAPPDATA, "Norm Practice");
  const root = fs.existsSync(local) ? fs.realpathSync.native(local) : local;
  const lock = path.join(root, "replays.pid"), stop = path.join(root, "replays.stop");
  let running = false;
  const previous = fs.existsSync(lock);
  if (previous) {
    const pid = Number(fs.readFileSync(lock, "utf8"));
    if (Number.isSafeInteger(pid) && pid > 0) {
      try { process.kill(pid, 0); running = true; } catch { /* previous session ended */ }
    }
  }
  if (v.stop || v.status || running) {
    if (v.stop && running) save(stop, true);
    console.log(running ? v.stop ? "Stop requested" : "Replay learner running" : "Replay learner stopped");
    return;
  }
  if (!v["bot-home"]) throw Error("Missing bot folder.");
  fs.mkdirSync(root, { recursive: true });
  if (previous) fs.rmSync(lock);
  fs.writeFileSync(lock, String(process.pid), { flag: "wx" });
  const continuous = path.join(root, "continuous.pid");
  try {
    fs.rmSync(stop, { force: true });
    if (v.watch && v.train) {
      fs.rmSync(path.join(root, "training.paused"), { force: true });
      save(continuous, process.pid);
    } else fs.rmSync(continuous, { force: true });
    const home = path.resolve(v["bot-home"]);
    const stopped = () => fs.existsSync(stop);
    await runLearner({ watch: v.watch, train: v.train, stopped,
      simulate: trainer(practiceDir, "test311", ["run.py", "train", "--episodes", "1000", "--background"], spawn),
      neural: v.watch && v.train && neuralTrainer(),
      scan: () => refresh(home, root, stopped), collect: v.train && sceneRefresh(home, root) });
  } finally {
    fs.rmSync(continuous, { force: true });
    fs.rmSync(lock, { force: true });
  }
}

if (process.argv[1] && pathToFileURL(path.resolve(process.argv[1])).href === import.meta.url)
  main().catch(err => {
    console.error("Replay training could not finish. Check --bot-home and the stats connection.", err.code ?? "");
    process.exitCode = 1;
  });
