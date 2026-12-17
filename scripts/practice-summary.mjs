// Only publish counters. The policy keys, weights and replay corpus stay in Norm Practice.
import fs from "node:fs";
import path from "node:path";

const actions = ["strike", "control", "challenge", "shadow", "support", "cover"];
const trials = ["drills", "scored", "conceded", "with_touch"];
const record = (value) => value !== null && typeof value === "object" && !Array.isArray(value);
const valid = (n) => Number.isSafeInteger(n) && n >= 0;
const count = (n) => (valid(n) ? n : 0);
const counts = (row, keys) => Object.fromEntries(keys.map((key) => [key, count(row?.[key])]));

function replays(data, updated) {
  if (!record(data.models) || !valid(data.library) || !valid(data.local)) return null;
  const modes = [];
  for (const size of [1, 2, 3]) {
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
        ...counts(forecast, ["examples", "contexts", "validatedContexts"]),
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

function evaluation({ accepted, before, after }, updated) {
  for (const row of [before, after]) {
    if (!record(row) || !trials.every((key) => valid(row[key]))) return null;
    if (!row.drills || row.scored + row.conceded > row.drills || row.with_touch > row.drills) return null;
  }
  if (typeof accepted !== "boolean" || before.drills !== after.drills) return null;
  return { updated, accepted, before: counts(before, trials), after: counts(after, trials) };
}

// Check new snapshots every scan, including scans with no Companion activity.
// Cache only the projected metrics. A missing or unreadable file affects just its own panel.
export function practiceReader(studyRoot, alive) {
  const folder = path.join(path.dirname(studyRoot), "Norm Practice");
  const cache = new Map();
  function read(name, project) {
    try {
      const file = path.join(folder, name + ".json");
      const stat = fs.statSync(file, { throwIfNoEntry: false });
      if (!stat?.isFile() || !stat.size || stat.size > 2_000_000) return null;
      const stamp = [stat.ino, stat.mtimeMs, stat.size].join("/");
      if (cache.get(name)?.stamp === stamp) return cache.get(name).metrics;
      const data = JSON.parse(fs.readFileSync(file, "utf8"));
      const metrics = data?.version === 1 ? project(data, stat.mtime.toISOString()) : null;
      cache.set(name, { stamp, metrics });
      return metrics;
    } catch {
      return null;
    }
  }

  function watching() {
    try {
      const lock = path.join(folder, "replays.pid");
      const stat = fs.statSync(lock, { throwIfNoEntry: false });
      if (!stat?.isFile() || stat.size > 32) return false;
      const pid = fs.readFileSync(lock, "utf8").trim();
      return /^\d+$/.test(pid) && alive(Number(pid));
    } catch {
      return false;
    }
  }

  return () => ({
    ...(read("replays", replays) ?? { library: 0, local: 0, updated: null, modes: [] }),
    watching: watching(),
    training: read("training", checkpoint),
    validated: read("validated", checkpoint),
    matches: read("matches", checkpoint),
    evaluation: read("evaluation", evaluation),
  });
}
