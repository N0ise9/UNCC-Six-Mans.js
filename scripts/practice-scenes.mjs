// Simulated drills use starting states only. Anonymous sequences for the
// separate neural learner use the same decoder pass and whole-match split.
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { buildReviewReader, readReview } from "./build-replay-reader.mjs";
import { archiveSampler } from "./practice-archives.mjs";
import { modes, reader, save, trainingGame } from "./practice-corpus.mjs";
import { replayClips, replaySeats, sources, updateClips } from "./practice-clips.mjs";

const project = fileURLToPath(new URL("../", import.meta.url));
const vector = (v, n = 3) => Array.isArray(v) && v.length === n && v.every(Number.isFinite);

// The importer deduplicates recordings by game. Split by game, not by
// perspective, file, or frame. Only exact imported recordings qualify.
export async function splitReplayFiles(db, buffers) {
  const files = new Map(buffers.map(bytes => [createHash("sha256").update(bytes).digest("hex"), bytes]));
  const { rows } = await db.query(`SELECT file_sha256,game_key,team_size,training_source
    FROM norm_stats.pro_replay_training WHERE file_sha256 = ANY($1::text[]) AND model_version IN (1,2)`,
  [[...files.keys()]]);
  const result = { train: [], check: [] };
  for (const row of rows) {
    if (!files.has(row.file_sha256) || typeof row.game_key !== "string" || !/^[0-9a-f]{64}$/.test(row.game_key) ||
        !modes.includes(row.team_size) || !sources.includes(row.training_source)) continue;
    const split = trainingGame(row.game_key) ? "train" : "check";
    result[split].push({ bytes: files.get(row.file_sha256), size: row.team_size, source: row.training_source });
  }
  return result;
}

export async function trainingFiles(db, buffers) {
  return (await splitReplayFiles(db, buffers)).train;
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
  const seats = replaySeats(game, size, source);
  if (!seats) return [];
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
      files = await splitReplayFiles(db, buffers);
    } finally {
      await db.end().catch(() => {});
    }
    if ((!files.train.length && !files.check.length) || stopped()) return;
    exe ??= buildReviewReader(project);
    const additions = { 1: [], 2: [], 3: [] };
    const clips = { train: [], check: [] };
    for (const split of ["train", "check"]) for (const { bytes, size, source } of files[split]) {
      if (stopped()) return;
      try {
        const game = await readReview(exe, ["--training-stdin"], bytes, 30000);
        if (split === "train") additions[size].push(...replayScenes(game, size, source));
        clips[split].push(...replayClips(game, size, source));
      } catch { /* One incompatible recording must not discard other starts. */ }
    }
    const fresh = Object.values(additions).flat();
    if (stopped()) return;
    if (fresh.length) {
      const counts = updateScenes(path.join(root, "replay-scenes.json"), additions);
      console.log(`Sampled ${fresh.length} starts (${fresh.filter(s => s.source === "pro").length} pro). ` +
        `Cached for 1v1/2v2/3v3: ${counts.join("/")}.`);
    }
    if (clips.train.length || clips.check.length) {
      const count = updateClips(path.join(root, "neural-replays.json"), clips);
      console.log(`Cached ${count.train} neural training clips and ${count.check} held-out clips.`);
    }
  };
}
