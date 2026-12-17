import { createReadStream } from "node:fs";
import { createRequire } from "node:module";
import { pipeline } from "node:stream/promises";
import { createGunzip } from "node:zlib";
import { historyId } from "./study-history.mjs";

const require = createRequire(import.meta.url);
require("tsx/cjs");
const { soccarSize } = require("../src/runtime/walkthroughFormat.ts");

const number = (n, max = 100000) => Number.isFinite(n) && n >= 0 && n <= max;
const counter = (n) => Number.isInteger(n) && number(n);
const side = (n) => n === 0 || n === 1;
const rounded = (n) => Math.round(n * 1000) / 1000;
const ratio = (sum, n) => (n ? rounded(sum / n) : null);
const states = [
  ["boostingSeconds", (s) => s.bBoosting],
  ["supersonicSeconds", (s) => s.bSupersonic],
  ["powerslideSeconds", (s) => s.bPowersliding],
  [
    "airborneSeconds",
    (s) =>
      typeof s.bOnGround === "boolean" && typeof s.bOnWall === "boolean" && !(s.bOnGround && s.bOnWall)
        ? !s.bOnGround && !s.bOnWall
        : undefined,
  ],
];

// The live feed may leave out false flags and empty tanks. Never turn an
// absent field into zero, infer an aerial from silence or bridge a pause.
function liveMatch() {
  // Compare subsequent individual contacts using only the selected car's
  // live hit feed. A teammate or rival can also touch in between.
  const pending = [];
  function hit(row, at) {
    if (!prior || at - prior.at > 250 || paused || countdown) return;
    for (const trial of pending) {
      if (at - trial.at >= 120 && at - trial.at <= 1500) trial.again = true;
    }
    if (
      !number(row.PreHitSpeed) ||
      row.PreHitSpeed < 10 ||
      !number(row.PostHitSpeed) ||
      (pending.length && at - pending.at(-1).at < 120)
    )
      return;
    const ratio = row.PostHitSpeed / row.PreHitSpeed;
    if (ratio <= 0.85 || ratio >= 1.15) pending.push({ at, again: false, type: ratio < 1 ? "slower" : "faster" });
  }
  let result,
    first,
    last,
    ended,
    countdown = false,
    paused = false,
    prior;
  let measured = 0,
    boostMs = 0,
    lowBoostMs = 0,
    boost = 0,
    speed = 0,
    speedMs = 0;
  function observe(row, at) {
    const { game, self } = row;
    if (!game || !self || game.bReplay === true) {
      prior = null;
      return;
    }
    result.samples++;
    if (side(self.TeamNum)) result.team = self.TeamNum;
    if (Number.isInteger(game.PlaylistId) && game.PlaylistId > 0) result.playlistId = game.PlaylistId;
    for (const key of ["blueScore", "orangeScore"]) if (counter(game[key])) result[key] = game[key];
    for (const key of ["Score", "Goals", "Shots", "Saves", "Assists", "Touches"]) {
      if (counter(self[key])) result[key.toLowerCase()] = self[key];
    }
    if (countdown || paused || game.bHasWinner || self.bHasCar === false || self.bDemolished) {
      prior = null;
      return;
    }
    if (number(self.Boost, 100)) result.boostSamples++;
    if (number(self.Speed)) result.speedSamples++;
    const dt = prior && at - prior.at;
    // Require the full observation window for successes and misses alike.
    if (!prior || dt > 250) pending.length = 0;
    while (pending.length && at - pending[0].at > 1500) {
      const trial = pending.shift();
      result[trial.type + "Trials"]++;
      if (trial.again) result[trial.type + "Repeat"]++;
    }
    if (dt > 0 && dt <= 1100) {
      const p = prior.self;
      measured += dt;
      if (number(p.Boost, 100) && number(self.Boost, 100)) {
        boostMs += dt;
        boost += (dt * (p.Boost + self.Boost)) / 2;
        lowBoostMs += (dt * ((p.Boost < 25 ? 1 : 0) + (self.Boost < 25 ? 1 : 0))) / 2;
      }
      if (number(p.Speed) && number(self.Speed)) {
        speedMs += dt;
        speed += (dt * (p.Speed + self.Speed)) / 2;
      }
      for (const [key, read] of states) {
        const a = read(p),
          b = read(self);
        if (typeof a === "boolean" && typeof b === "boolean") result[key] = (result[key] ?? 0) + (a && b ? dt : 0);
      }
      // Team of the last touch, not a claim of possession or intent.
      if (side(prior.ballTeam) && side(game.ballTeam))
        result.teamSwitches = (result.teamSwitches ?? 0) + Number(prior.ballTeam !== game.ballTeam);
    }
    prior = { self, at, ballTeam: game.ballTeam };
  }

  function add(row) {
    const at = typeof row?.utc === "string" && row.utc.endsWith("Z") ? Date.parse(row.utc) : NaN;
    if (!Number.isFinite(at) || at < last || ended || typeof row.kind !== "string") return false;
    last = at;
    if (!result) {
      if (
        row.kind !== "start" ||
        typeof row.session !== "string" ||
        !row.session.trim() ||
        (row.gameKey != null && typeof row.gameKey !== "string")
      )
        return false;
      first = at;
      result = {
        id: historyId(row.gameKey, row.session),
        start: new Date(at).toISOString(),
        source: "live",
        samples: 0,
        playlistId: null,
        team: null,
        blueScore: null,
        orangeScore: null,
        score: null,
        goals: null,
        shots: null,
        saves: null,
        assists: null,
        touches: null,
        boostSamples: 0,
        speedSamples: 0,
        ballHits: 0,
        slowerTrials: 0,
        slowerRepeat: 0,
        fasterTrials: 0,
        fasterRepeat: 0,
        highBallHits: null,
        ballHitHeights: 0,
        teamSwitches: null,
      };
      return true;
    }
    switch (row.kind) {
      case "start":
        return false;
      case "end":
        ended = row;
        break;
      case "sample":
        observe(row, at);
        break;
      case "MatchPaused":
      case "MatchUnpaused":
        paused = row.kind === "MatchPaused";
        prior = null;
        break;
      case "GoalScored":
      case "CountdownBegin":
      case "RoundStarted":
        countdown = row.kind !== "RoundStarted";
        prior = null;
        break;
      case "BallHit":
        result.ballHits++;
        hit(row, at);
        if (number(row.Location?.Z)) {
          result.ballHitHeights++;
          result.highBallHits = (result.highBallHits ?? 0) + Number(row.Location.Z >= 300);
        }
        break;
    }
    return true;
  }

  function summary(complete) {
    if (!result?.samples || last <= first || !result.id) return null;
    const finished = complete && ended?.reason === "match-ended" && ended.partial === false;
    for (const [key] of states) result[key] = result[key] == null ? null : result[key] / 1000;
    return {
      ...result,
      end: new Date(last).toISOString(),
      finished,
      partial: !finished,
      size: soccarSize(result.playlistId) ?? null,
      scoreSource: result.blueScore != null && result.orangeScore != null ? "live" : null,
      seconds: measured / 1000,
      boostSeconds: boostMs / 1000,
      speedSeconds: speedMs / 1000,
      meanBoost: ratio(boost, boostMs),
      lowBoostPct: ratio(lowBoostMs * 100, boostMs),
      meanSpeed: ratio(speed, speedMs),
    };
  }
  return { add, summary };
}

// Keep one row at a time. A writer may still hold the gzip stream open.
// Only a complete gzip trailer and an explicit match end can finalize it.
export async function readLive(file, { allowPartial = false } = {}) {
  const match = liveMatch();
  let complete = false;
  try {
    await pipeline(createReadStream(file), createGunzip(), async (source) => {
      let pending = "";
      source.setEncoding("utf8");
      for await (const text of source) {
        const lines = (pending + text).split("\n");
        pending = lines.pop();
        if (pending.length > 8192) throw new Error("Invalid capture line.");
        for (const line of lines) {
          if (line.length > 8192 || !match.add(JSON.parse(line))) throw new Error("Invalid capture.");
        }
      }
      if (pending && !match.add(JSON.parse(pending))) throw new Error("Invalid final capture line.");
    });
    complete = true;
  } catch (error) {
    if (!allowPartial || error.code !== "Z_BUF_ERROR") return null;
  }
  const result = match.summary(complete);
  return result?.partial && !allowPartial ? null : result;
}
