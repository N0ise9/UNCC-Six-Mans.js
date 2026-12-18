// A clip follows the same anonymous seats for eight consecutive grid ticks.
// Never include match keys, seat names, clocks or outcomes in the local cache.
import fs from "node:fs";
import { modes, save } from "./practice-corpus.mjs";

export const sources = ["pro", "ssl", "elite"];
const ticks = 8, step = 125;
const perMode = { train: 333, check: 83 };
const maxBytes = 32_000_000;

export function replaySeats(game, size, source) {
  if (!modes.includes(size) || !sources.includes(source) || game?.size !== size || game.sampleMs !== step ||
      !Array.isArray(game.players) || game.players.length !== 2 * size || !Array.isArray(game.frames)) return;
  const teams = [0, 1].map(team => game.players.filter(p => p?.team === team).map(p => p.id));
  if (teams.some(team => team.length !== size)) return;
  const seats = teams[0].flatMap((id, i) => [id, teams[1][i]]);
  if (seats.every(id => id != null) && new Set(seats).size === 2 * size) return seats;
}

// Replicated states can lag a player's input. In particular, a dodge or
// double jump is not a measured button press. Never infer axes from motion.
function controls(raw, cached) {
  const result = {};
  for (const [key, channel] of [["steer", "Steer"], ["throttle", "Throttle"]]) {
    const value = raw?.[cached ? key : channel];
    if (cached) {
      if (Number.isFinite(value) && Math.abs(value) <= 1) result[key] = value;
    } else if (Number.isInteger(value) && value >= 0 && value <= 255) {
      // Preserve both endpoints and the neutral byte exactly.
      result[key] = (value - 128) / (value < 128 ? 128 : 127);
    }
  }
  for (const [key, channel] of [["boost", "Boosting"], ["jump", "Jump"], ["handbrake", "Powerslide"]]) {
    const value = raw?.[cached ? key : channel];
    if (typeof value === "boolean") result[key] = value;
  }
  return result;
}

const vector = (v, cap) => Array.isArray(v) && v.length === 3 && v.every(Number.isFinite) && Math.hypot(...v) <= cap;

function project(frame, size, seats) {
  if (!Array.isArray(frame?.cars) || frame.cars.length !== 2 * size) return;
  const { ball, ballVelocity, ballSpin } = frame;
  if (!vector(ball, 10_000) || !vector(ballVelocity, 6010.02) || !vector(ballSpin, 6.101)) return;
  const cars = [];
  const rows = seats ? seats.map(id => frame.cars.find(c => c?.id === id)) : frame.cars;
  for (const row of rows) {
    const { p, v, q, omega, boost } = row ?? {};
    if (!vector(p, 10_000) || !vector(v, 2600.02) || !vector(omega, 6.001) ||
        !Array.isArray(q) || q.length !== 4 || !q.every(Number.isFinite) || Math.abs(Math.hypot(...q) - 1) >= 0.01 ||
        !Number.isFinite(boost) || boost < 0 || boost > 100) return;
    cars.push({ p, v, q, omega, boost, controls: controls(row.controls, !seats) });
  }
  return { ball, ballVelocity, ballSpin, cars };
}

function continuous(a, b, elapsed) {
  // Use actual observation times to reject teleports and respawns. The
  // reader takes the last native observation at or before each grid tick.
  const gap = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
  return gap(a.ball, b.ball) <= 120 + 6.01 * elapsed &&
    a.cars.every((car, i) => gap(car.p, b.cars[i].p) <= 80 + 2.6 * elapsed);
}

export function replayClips(game, size, source, random = Math.random, maxSlices = 12) {
  const seats = replaySeats(game, size, source);
  if (!seats) return [];
  const frames = game.frames, clips = [];
  // One random window per time slice. Overlapping clips from the same
  // possession would give long uninterrupted plays disproportionate weight.
  const slices = Math.min(maxSlices, Math.max(1, Math.floor(frames.length / (4 * ticks))));
  for (let i = 0; i < slices; i++) {
    const end = Math.floor((i + 1) * frames.length / slices);
    const window = [];
    let prior, selected, count = 0;
    for (let j = Math.floor(i * frames.length / slices); j < end; j++) {
      const row = frames[j], t = row?.t, at = row?.observedMs ?? t;
      const frame = !row?.cut && Number.isSafeInteger(t) && t >= 0 && t % step === 0 &&
        Number.isSafeInteger(at) && at >= 0 && at <= t && t - at <= step / 2 && project(row, size, seats);
      if (!frame) {
        window.length = 0;
        continue;
      }
      if (window.length && (t - frames[j - 1].t !== step || !continuous(window.at(-1), frame, at - prior)))
        window.length = 0;
      prior = at;
      window.push(frame);
      if (window.length > ticks) window.shift();
      if (window.length === ticks && random() < 1 / ++count) selected = window.slice();
    }
    if (selected) clips.push({ size, source, frames: selected });
  }
  return clips;
}

export function updateClips(file, additions) {
  let old;
  try {
    const info = fs.lstatSync(file);
    if (info.isFile() && info.size <= maxBytes) old = JSON.parse(fs.readFileSync(file, "utf8"));
  } catch { /* Absent or damaged optional data can be rebuilt. */ }
  const next = { version: 1 };
  for (const [split, limit] of Object.entries(perMode)) {
    const previous = old?.version === 1 && Array.isArray(old[split]) ? old[split] : [];
    const groups = new Map(modes.map(size => [size, new Map()]));
    for (const row of [...previous, ...additions[split]]) {
      const { size, source, frames } = row ?? {};
      if (!groups.has(size) || !sources.includes(source) || !Array.isArray(frames) || frames.length !== ticks)
        continue;
      // Reproject even the existing cache. Extra metadata cannot be carried forward.
      const clean = frames.map(f => project(f, size));
      if (!clean.every(Boolean)) continue;
      const clip = { size, source, frames: clean };
      const key = JSON.stringify(clip);
      // All fields are ASCII. 1,248 clips at this ceiling fit under 32 MB.
      if (key.length <= 24_000) groups.get(size).set(key, clip);
    }
    next[split] = modes.flatMap(size => [...groups.get(size).values()].slice(-limit));
  }
  save(file, next);
  return { train: next.train.length, check: next.check.length };
}
