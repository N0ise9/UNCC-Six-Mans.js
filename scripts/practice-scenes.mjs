// Reconstruct only the starting state. Neither future replay decisions nor
// recorded outcomes are targets or rewards for simulated play.
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { buildReviewReader, readReview } from "./build-replay-reader.mjs";
import { archiveSampler } from "./practice-archives.mjs";
import { modes, reader, save, trainingGame } from "./practice-corpus.mjs";

const project = fileURLToPath(new URL("../", import.meta.url));
const sources = ["pro", "ssl", "elite"];
const vector = (v, n = 3) => Array.isArray(v) && v.length === n && v.every(Number.isFinite);

// The importer deduplicates recordings by game. Only the exact recording
// that belongs to a training game is allowed through, never a validation
// match or an unclassified file found next to the library.
export async function trainingFiles(db, buffers) {
  const files = new Map(buffers.map(bytes => [createHash("sha256").update(bytes).digest("hex"), bytes]));
  const { rows } = await db.query(`SELECT file_sha256,game_key,team_size,training_source
    FROM norm_stats.pro_replay_training WHERE file_sha256 = ANY($1::text[]) AND model_version IN (1,2)`,
  [[...files.keys()]]);
  return rows.filter(r => files.has(r.file_sha256) && trainingGame(r.game_key) &&
    modes.includes(r.team_size) && sources.includes(r.training_source))
    .map(r => ({ bytes: files.get(r.file_sha256), size: r.team_size, source: r.training_source }));
}

function extract(frame, seats, source) {
  const { ball, ballVelocity, ballSpin } = frame;
  if (!vector(ball) || !vector(ballVelocity) || !vector(ballSpin) || Math.hypot(...ballVelocity) < 150 ||
      Math.abs(ball[1]) > 4980 || frame.cars?.length !== seats.length) return;
  const byId = new Map(frame.cars.map(car => [car.id, car]));
  const cars = [];
  let nearest = Infinity;
  for (const id of seats) {
    const { p, v, q, omega, boost } = byId.get(id) ?? {};
    if (!vector(p) || !vector(v) || !vector(q, 4) || !vector(omega) ||
        !Number.isFinite(boost) || boost < 0 || boost > 100) return;
    nearest = Math.min(nearest, Math.hypot(...p.map((x, i) => x - ball[i])));
    cars.push({ p, v, q, omega, boost });
  }
  if (nearest >= 175 && nearest <= 3200) return { source, ball, ballVelocity, ballSpin, cars };
}

export function replayScenes(game, size, source, random = Math.random) {
  if (!modes.includes(size) || !sources.includes(source) || game?.size !== size || game.sampleMs !== 125 ||
      game.players?.length !== 2 * size || !Array.isArray(game.frames)) return [];
  const teams = [0, 1].map(team => game.players.filter(p => p.team === team).map(p => p.id));
  if (teams.some(team => team.length !== size)) return [];
  const seats = teams[0].flatMap((id, i) => [id, teams[1][i]]);
  if (new Set(seats).size !== 2 * size) return [];
  // Sample across the match instead of taking ten adjacent frames.
  // Require measured live play around the start, with no cuts or resets.
  const frames = game.frames, buckets = Array.from({ length: 10 }, () => []);
  let run = 0;
  for (const [i, frame] of frames.entries()) {
    run = !frame.cut && frame.t - frames[i - 1]?.t === game.sampleMs ? run + 1 : 0;
    if (run < 6) continue;
    const start = frames[i - 2];
    const scene = extract(start, seats, source);
    if (scene) buckets[Math.floor(i * buckets.length / frames.length)].push({ scene, t: start.t });
  }
  const selected = [];
  let previous = -Infinity;
  for (const items of buckets) {
    const choices = items.filter(x => x.t - previous >= 3000);
    if (!choices.length) continue;
    const { scene, t } = choices[Math.floor(random() * choices.length)];
    selected.push(scene);
    previous = t;
  }
  return selected;
}

export function updateScenes(file, additions) {
  let stored;
  try {
    if (fs.statSync(file).size <= 4_000_000) stored = JSON.parse(fs.readFileSync(file, "utf8"));
  } catch { /* A missing or corrupt optional cache can be rebuilt. */ }
  const next = { version: 1, modes: {} };
  for (const size of modes) {
    const old = stored?.version === 1 ? stored.modes?.[size] : null;
    const unique = new Map();
    for (const frame of [...(Array.isArray(old) ? old : []), ...additions[size]]) {
      if (sources.includes(frame?.source) && frame.cars?.length === 2 * size)
        unique.set(JSON.stringify(frame), frame);
    }
    next.modes[size] = [...unique.values()].slice(-512);
  }
  save(file, next);
  return modes.map(size => next.modes[size].length);
}

export function sceneRefresh(home, root) {
  const sample = archiveSampler(home);
  let exe;
  return async (stopped = () => false) => {
    const buffers = await sample(stopped);
    if (!buffers.length || stopped()) return;
    const db = reader(home);
    db.on("error", () => {});
    let files;
    try {
      await db.connect();
      files = await trainingFiles(db, buffers);
    } finally {
      await db.end().catch(() => {});
    }
    if (!files.length || stopped()) return;
    exe ??= buildReviewReader(project);
    const additions = { 1: [], 2: [], 3: [] };
    for (const { bytes, size, source } of files) {
      if (stopped()) return;
      try {
        const game = await readReview(exe, ["--anonymous-stdin"], bytes, 30000);
        additions[size].push(...replayScenes(game, size, source));
      } catch { /* One incompatible recording must not discard other starts. */ }
    }
    const fresh = Object.values(additions).flat();
    if (!fresh.length || stopped()) return;
    const counts = updateScenes(path.join(root, "replay-scenes.json"), additions);
    console.log(`Sampled ${fresh.length} starts (${fresh.filter(s => s.source === "pro").length} pro). ` +
      `Cached for 1v1/2v2/3v3: ${counts.join("/")}.`);
  };
}
