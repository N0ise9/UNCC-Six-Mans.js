// Only publish counters. The policy keys, weights and replay corpus stay in Norm Practice.
import fs from "node:fs";
import { createHash } from "node:crypto";
import path from "node:path";
import { builds, runtimeReceipt } from "./practice-versions.mjs";

const actions = ["strike", "control", "challenge", "shadow", "support", "cover"];
const sizes = [1, 2, 3];
const trials = ["drills", "scored", "conceded", "with_touch"];
const record = (value) => value !== null && typeof value === "object" && !Array.isArray(value);
const valid = (n) => Number.isSafeInteger(n) && n >= 0;
const count = (n) => (valid(n) ? n : 0);
const counts = (row, keys) => Object.fromEntries(keys.map((key) => [key, count(row?.[key])]));

function replays(data, updated) {
  if (!record(data.models) || !valid(data.library) || !valid(data.local)) return null;
  const modes = [];
  for (const size of sizes) {
    const model = data.models[size];
    if (!record(model?.metrics) || !record(model.tactics)) continue;
    const { forecast } = model.metrics;
    const winners = counts(null, actions);
    for (const row of Object.values(model.tactics)) {
      if (!Array.isArray(row) || row.length !== 3) continue;
      const [win, other, bonus] = row;
      if (actions.includes(win) && actions.includes(other) && win !== other && Number.isFinite(bonus) && bonus > 0)
        winners[win]++;
    }
    modes.push({
      size,
      ...counts(model.metrics, ["trained", "held", "decisions", "followups", "movements", "compared", "validated"]),
      forecast: {
        ...counts(forecast, ["examples", "contexts", "validatedContexts", "transferredContexts"]),
        rmse: valid(forecast?.rmse) ? forecast.rmse : null,
        velocityRmse: valid(forecast?.velocityRmse) ? forecast.velocityRmse : null,
      },
      actions: winners,
    });
  }
  return { library: data.library, local: data.local, updated, modes };
}

function checkpoint(data, updated) {
  if (!record(data.counts) || !record(data.values)) return null;
  return {
    updated,
    ...counts(data.counts, ["updates", "drills", "scored", "conceded", "projected", "comparisons", "adjustments"]),
    situations: Object.keys(data.values).length,
  };
}

function byMode(rows, totals) {
  // Before team drills the entire simulation checkpoint came from 1v1.
  if (rows === undefined) rows = { 1: totals };
  return sizes
    .filter((size) => record(rows?.[size]))
    .map((size) => ({ size, ...counts(rows[size], ["drills", "updates"]) }));
}

function revision(value = "legacy") {
  return typeof value === "string" && /^(?:legacy|[a-f0-9]{32})$/.test(value) ? value : null;
}

function skillTotals(rows, measure) {
  const totals = { touch: 0, read: 0 };
  if (!record(rows)) return totals;
  for (const [key, row] of Object.entries(rows)) {
    const skill = /^(touch|read)\/.+/.exec(key)?.[1];
    if (!skill || key.length > 32 || totals[skill] === null) continue;
    const n = totals[skill] + measure(row);
    totals[skill] = valid(n) ? n : null;
  }
  return totals;
}

// Each row contains training and held-out counts, sums and squared sums.
function samples(row) {
  if (!Array.isArray(row) || row.length !== 6 || !row.every(Number.isSafeInteger)) return 0;
  for (const i of [0, 3]) {
    const n = row[i], sum = row[i + 1], squares = row[i + 2];
    if (n < 0 || squares < 0 || squares > n * 350 ** 2 || sum ** 2 > n * squares) return 0;
  }
  return row[0] + row[3];
}

function skillReport(training, matches, accepted) {
  function report(skill) {
    const simulated = training ? training.samples[skill] : 0;
    const live = matches ? matches.samples[skill] : 0;
    const total = valid(simulated) && valid(live) ? simulated + live : null;
    return {
      simulated,
      live,
      samples: valid(total) ? total : null,
      uses: matches?.uses[skill] ?? 0,
      accepted: sizes.map((size) => ({ size, count: accepted?.tuning[size][skill] ?? 0 })),
    };
  }
  return { touch: report("touch"), read: report("read") };
}

function simulation(data, updated) {
  const metrics = checkpoint(data, updated);
  if (!metrics) return null;
  metrics.byMode = byMode(data.by_mode, metrics);
  const tuning = {};
  for (const size of sizes) {
    tuning[size] = skillTotals(data.tuning?.[size], (bias) => Number.isSafeInteger(bias) && Math.abs(bias) <= 80 ? 1 : 0);
  }
  return { revision: revision(data.revision), metrics, samples: skillTotals(data.skills, samples), tuning };
}

function matches(data, updated) {
  const metrics = checkpoint(data, updated);
  if (!metrics) return null;
  metrics.simComparisons = count(data.counts.sim_comparisons);
  metrics.simChanges = count(data.counts.sim_changes);
  if (valid(data.counts.self_play_goals)) metrics.selfGoals = data.counts.self_play_goals;
  return {
    metrics,
    samples: skillTotals(data.skills, samples),
    uses: { touch: count(data.counts.touch_uses), read: count(data.counts.read_uses) },
  };
}

function telemetry({ pid, counts: totals, situations, samples, copies }, updated) {
  if (!valid(pid) || !pid || !valid(situations) || !valid(samples?.touch) || !valid(samples?.read) ||
      !record(totals) || !Object.values(totals).every(valid)) return null;
  const view = matches({ counts: totals, values: {} }, updated);
  view.metrics.situations = situations;
  view.samples = { touch: samples.touch, read: samples.read };
  const verified = valid(copies?.blue) && valid(copies?.orange) && copies.blue <= 4 && copies.orange <= 4 &&
    copies.blue + copies.orange > 0 ? { blue: copies.blue, orange: copies.orange } : null;
  return { pid, view, verified };
}

function latest(saved, pulse, loaded, alive) {
  if (!pulse || (loaded && pulse.pid !== loaded.pid) || !alive(pulse.pid)) return saved;
  const { view, verified } = pulse;
  const current = view.metrics;
  const age = Date.now() - Date.parse(current.updated);
  // NTFS can timestamp a write slightly ahead of Date.now() on the same PC.
  const fresh = age >= -500 && age < 5000;
  // A delayed writer must never roll back a completed goal or match save.
  const newerSave = saved && (current.updated <= saved.metrics.updated ||
      ["updates", "scored", "conceded", "simComparisons", "simChanges", "comparisons", "adjustments", "selfGoals"]
        .some((k) => count(current[k]) < count(saved.metrics[k])));
  const result = newerSave ? saved : { ...view, metrics: { ...current, live: fresh } };
  if (!fresh || !verified) return result;
  return { ...result, metrics: { ...result.metrics, copies: verified } };
}

function driver(data, updated) {
  const id = revision(data.revision);
  if (!id || !valid(data.pid) || !data.pid || !valid(data.drills) || !valid(data.updates)) return null;
  return {
    pid: data.pid,
    revision: id,
    metrics: { updated, drills: data.drills, updates: data.updates, byMode: byMode(data.by_mode, data) },
  };
}

function batch({ pid, phase, size, completed, total, workers, activeSizes, replayDrills, proDrills, replayScenes }, updated) {
  if (!valid(pid) || !pid || !["training", "evaluating", "benchmarking"].includes(phase) || !sizes.includes(size))
    return null;
  if (!valid(total) || !total || !valid(completed) || completed > total) return null;
  const metrics = { updated, phase, size, completed, total };
  if (valid(workers) && workers >= 1 && workers <= 6) metrics.workers = workers;
  if (Array.isArray(activeSizes) && activeSizes.length <= sizes.length) {
    const modes = sizes.filter((n) => activeSizes.includes(n));
    if (modes.length === activeSizes.length) metrics.activeSizes = modes;
  }
  // Evaluation and benchmark totals count test plays, not training drills.
  if (valid(replayDrills) && (phase !== "training" || replayDrills <= completed)) {
    metrics.replayDrills = replayDrills;
    if (valid(proDrills) && proDrills <= replayDrills) metrics.proDrills = proDrills;
  }
  if (valid(replayScenes) && replayScenes <= 1536) metrics.replayScenes = replayScenes;
  return { pid, metrics };
}

function comparison({ accepted, before, after }) {
  for (const row of [before, after]) {
    if (!record(row) || !trials.every((key) => valid(row[key]))) return null;
    if (!row.drills || row.scored + row.conceded > row.drills || row.with_touch > row.drills) return null;
  }
  if (typeof accepted !== "boolean" || before.drills !== after.drills) return null;
  return { accepted, before: counts(before, trials), after: counts(after, trials) };
}

function generations({ benchmark, rows }) {
  if (benchmark !== 1 || !Array.isArray(rows)) return [];
  const history = [];
  for (const row of rows) {
    if (!record(row?.by_mode) || !valid(row.at) || !valid(row.generation) ||
        row.generation <= (history.at(-1)?.generation ?? 0)) continue;
    const date = new Date(row.at);
    if (!Number.isFinite(date.getTime())) continue;
    const byMode = [];
    for (const size of sizes) {
      const mode = row.by_mode[size];
      if (!record(mode) || typeof mode.timing !== "boolean") break;
      const result = comparison({ accepted: mode.accepted, before: mode.current, after: mode.next });
      if (!result || result.before.drills !== 96) break;
      const pair = { size, current: result.before, next: result.after, accepted: result.accepted, timing: mode.timing };
      if (valid(mode.better) && valid(mode.worse) && mode.better + mode.worse <= result.before.drills) {
        pair.better = mode.better;
        pair.worse = mode.worse;
      }
      byMode.push(pair);
    }
    // Omitting a mode would change the mix of plays in the combined benchmark.
    if (byMode.length === sizes.length) {
      const entry = { generation: row.generation, updated: date.toISOString(), byMode };
      if (valid(row.elapsedMs) && row.elapsedMs > 0) entry.elapsedMs = row.elapsedMs;
      history.push(entry);
    }
  }
  return history.slice(-1000);
}

function evaluation(data, updated) {
  if (data.by_mode === undefined) {
    const result = comparison(data);
    return result && { updated, ...result };
  }
  if (!record(data.by_mode)) return null;
  const byMode = [];
  for (const size of sizes) {
    const row = data.by_mode[size];
    const result = record(row) && comparison(row);
    if (!result) continue;
    const skills = record(row.skills) && comparison(row.skills);
    if (skills) result.skills = skills;
    byMode.push({ size, ...result });
  }
  return byMode.length ? { updated, byMode } : null;
}

// Check new snapshots every scan, including scans with no Companion activity.
// Cache only the projected metrics. A missing or unreadable file affects just its own panel.
export function practiceReader(studyRoot, alive) {
  const folder = path.join(path.dirname(studyRoot), "Norm Practice");
  const cache = new Map();
  const versions = builds();
  function read(name, project) {
    try {
      const file = path.join(folder, name + ".json");
      const stat = fs.statSync(file, { throwIfNoEntry: false });
      if (!stat?.isFile() || !stat.size || stat.size > 2_000_000) return null;
      const stamp = [stat.ino, stat.mtimeMs, stat.size].join("/");
      if (cache.get(name)?.stamp === stamp) return cache.get(name).metrics;
      const bytes = fs.readFileSync(file);
      const data = JSON.parse(bytes.toString("utf8"));
      const metrics = data?.version === 1 ? project(data, stat.mtime.toISOString(), bytes) : null;
      cache.set(name, { stamp, metrics });
      return metrics;
    } catch {
      return null;
    }
  }

  function readPid(file) {
    try {
      const lock = path.join(folder, file);
      const stat = fs.statSync(lock, { throwIfNoEntry: false });
      if (!stat?.isFile() || stat.size > 32) return null;
      const pid = fs.readFileSync(lock, "utf8").trim();
      return /^[1-9]\d*$/.test(pid) && valid(Number(pid)) ? Number(pid) : null;
    } catch {
      return null;
    }
  }

  function replaySnapshot(data, updated, bytes) {
    const metrics = replays(data, updated);
    return metrics && { metrics, hash: createHash("sha256").update(bytes).digest("hex") };
  }
  return () => {
    // A promotion or a process exit can change status without another driver write.
    const accepted = read("validated", simulation);
    const training = read("training", simulation);
    const loaded = read("driver", driver);
    const receipt = read("runtime", runtimeReceipt);
    const runtime = receipt && alive(receipt.pid) ? receipt : null;
    const current = loaded && (!runtime || loaded.pid === runtime.pid) && alive(loaded.pid) ? loaded : null;
    const live = latest(read("matches", matches), read("live", telemetry), runtime ?? loaded, alive);
    const replay = read("replays", replaySnapshot);
    const progress = read("batch", batch);
    const pid = readPid("replays.pid");
    const watching = pid !== null && alive(pid);
    return {
      ...(replay?.metrics ?? { library: 0, local: 0, updated: null, modes: [] }),
      versions: versions(runtime, current, accepted, replay?.hash),
      watching,
      paused: fs.existsSync(path.join(folder, "training.paused")),
      stopping: watching && fs.existsSync(path.join(folder, "replays.stop")),
      continuous: watching && readPid("continuous.pid") === pid,
      training: training?.metrics ?? null,
      validated: accepted?.metrics ?? null,
      matches: live?.metrics ?? null,
      skills: skillReport(training, live, accepted),
      evaluation: read("evaluation", evaluation),
      generations: read("generations", generations) ?? [],
      driver: loaded && {
        ...loaded.metrics,
        active: !!current,
        current:
          loaded.revision === accepted?.revision &&
          loaded.metrics.drills === accepted.metrics.drills &&
          loaded.metrics.updates === accepted.metrics.updates,
      },
      batch: progress && alive(progress.pid) ? progress.metrics : null,
    };
  };
}
