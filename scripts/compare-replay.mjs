// Local, retrospective evaluation. There is no connection to the running game,
// the bot, the guild catalog or the training database.
import { execFileSync } from "node:child_process";
import { createRequire } from "node:module";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { buildReviewReader } from "./build-replay-reader.mjs";

const project = fileURLToPath(new URL("../", import.meta.url));
const require = createRequire(import.meta.url);
require("tsx/cjs");
const { livePlayReads } = require("../src/runtime/walkthroughPlayForecast.ts");
const { reviewRotations } = require("../src/runtime/walkthroughRoles.ts");
const { measuredPlay } = require("../src/runtime/walkthroughMeasuredPlay.ts");
const { checkForecasts } = require("../src/runtime/walkthroughForecastCheck.ts");
const { checkChoices } = require("../src/runtime/walkthroughChoiceCheck.ts");
const { checkMechanics } = require("../src/runtime/walkthroughMechanicCheck.ts");

// Replay flags can persist, and several can change in one sampling interval.
// Count an interval once. Neither the rate nor the delay is a measure of
// a player's reaction time or a controller's internal decision frequency.
export function controlObservations(players, frames, events, size, sampleMs) {
  const owner = players.find(p => p.linked);
  const roster = new Map(players.map(p => [p.id, p]));
  const { playing } = measuredPlay(frames, events, roster, size, sampleMs);
  const fields = ["Steer", "Throttle", "Jump", "DoubleJump", "Boosting", "Powerslide", "Dodge"];
  const controls = frames.map(f => f.cars.find(c => c.id === owner.id)?.controls);
  const changes = Object.fromEntries(fields.map(k => [k, 0]));
  const changed = new Set();
  let activeMs = 0, observed = 0;
  for (const [i, f] of frames.entries()) {
    const a = controls[i - 1], b = controls[i];
    if (!playing[i] || !a || !b || a.Steer == null || b.Steer == null) continue;
    observed++;
    activeMs += f.t - frames[i - 1].t;
    for (const k of fields) {
      if (a[k] == null || b[k] == null || a[k] === b[k]) continue;
      changes[k]++;
      changed.add(i);
    }
  }
  return { activeMs, observed, changes, intervalsChanged: changed.size };
}

export function compareReplay(decoded) {
  const { players, size, sampleMs } = decoded;
  const linked = players.filter(p => p.linked);
  if (linked.length !== 1) throw Error("Could not uniquely match the selected player to this replay.");
  if (![1, 2, 3].includes(size)) throw Error("Choose a 1v1, 2v2 or 3v3 Soccar replay.");
  // Use actual observations for both clocks. The nominal bucket endpoint can
  // be several physics steps later, particularly around a fast wall bounce.
  const frames = decoded.frames.map(({ observedMs, ...f }) => ({ ...f, t: observedMs ?? f.t }));
  if (frames.length < 2 || frames.some((f, i) => !Number.isInteger(f.t) || (i && f.t <= frames[i-1].t)))
    throw Error("Insufficient consecutive replay measurements.");
  const events = decoded.events.slice().sort((a, b) => a.t - b.t);
  const goals = events.filter(e => /^(Blue|Orange) goal$/.test(e.label));
  const scoresDerived = frames[0].clock === 300 && goals.length > 0 &&
    frames.every(f => f.blueScore == null && f.orangeScore == null);
  if (scoresDerived) {
    let i = 0, blue = 0, orange = 0;
    for (const frame of frames) {
      while (i < goals.length && goals[i].t <= frame.t) {
        if (goals[i++].label === "Blue goal") blue++;
        else orange++;
      }
      frame.blueScore = blue;
      frame.orangeScore = orange;
    }
  }
  const playerId = linked[0].id;
  const hits = events.filter(e => e.playerId === playerId && e.label === "Touch");
  const touches = [{ playerId, average: null, observed: hits.length, scored: 0,
    touches: hits.map(e => ({ t: e.t, score: null, detail: "" })) }];
  const args = [players, frames, events, size, sampleMs, touches];
  const start = performance.now();
  const reads = livePlayReads(...args);
  const elapsed = performance.now() - start;
  if (!reads.length) throw Error("No continuous tracked play for this player.");
  const timing = { totalMs: Math.round(elapsed), perFrameMs: Number((elapsed / frames.length).toFixed(3)) };
  const checks = checkForecasts(...args, reads);
  const choices = checkChoices(...args, reads);
  const controls = controlObservations(players, frames, events, size, sampleMs);
  const mechanics = checkMechanics(players, frames, events, size, sampleMs, reads);
  // Rotation dwell and evaluation need later observations. They are not
  // inputs to the coaching pass. Split dwell periods at tracking gaps.
  const stops = frames.filter(f => f.cut).map(f => ({ t: f.t, label: "Pause" }));
  const roles = reviewRotations(players, frames, [...events, ...stops], size, sampleMs);
  return { players, frames, events, size, sampleMs, scoresDerived, reads, roles, checks, choices, timing, controls,
    mechanics };
}

export function writeComparison(result, output) {
  const html = fs.readFileSync(path.join(project, "scripts/comparison-report.html"));
  const data = "window.COMPARISON=" + JSON.stringify(result).replaceAll("<", "\\u003c") + ";\n";
  fs.mkdirSync(output, { recursive: true });
  const index = path.join(output, "Comparison.html"), payload = path.join(output, "comparison-data.js");
  if (fs.existsSync(index) || fs.existsSync(payload)) throw Error("Choose a new output folder for this comparison.");
  fs.writeFileSync(payload, data, { flag: "wx", mode: 0o600 });
  fs.writeFileSync(index, html, { flag: "wx", mode: 0o600 });
}

function run(args) {
  const { values } = parseArgs({ args, options: {
    replay: { type: "string" }, out: { type: "string" }, "local-player": { type: "boolean" },
    "player-file": { type: "string" }, help: { type: "boolean" },
  } });
  if (values.help) {
    console.log("npm run review:compare -- --replay <saved.replay> --out <folder> (--local-player | --player-file <file>)");
    return;
  }
  if (!values.out || !values.replay || !/\.replay$/i.test(values.replay) ||
      Boolean(values["local-player"]) === Boolean(values["player-file"]))
    throw Error("Specify a saved replay, an output folder and one player source. Use --help for details.");
  const file = values["player-file"] ?? path.join(process.env.LOCALAPPDATA ?? "", "Norm Companion", "player-id.txt");
  if (!fs.statSync(file).isFile() || fs.statSync(file).size > 256) throw Error("Invalid player selection file.");
  const input = fs.readFileSync(file, "utf8").trim();
  if (!input || !fs.statSync(values.replay).isFile()) throw Error("Missing player selection or replay.");
  const reader = buildReviewReader(project);
  const data = execFileSync(reader, [path.resolve(values.replay)], {
    input, timeout: 60000, maxBuffer: 64 * 1024 * 1024, windowsHide: true, stdio: "pipe",
  });
  const result = compareReplay(JSON.parse(data));
  writeComparison(result, values.out);
  console.log("Saved Comparison.html with", result.reads[0].moments.length, "reads and",
    result.choices.windows, "measured windows.");
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try { run(process.argv.slice(2)); }
  catch (error) {
    console.error(error.code || error.status ? "Local comparison failed. Check the files and Rust build." : error.message);
    process.exitCode = 1;
  }
}
