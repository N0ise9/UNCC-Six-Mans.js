import { createHash } from "node:crypto";
import { standardArenas } from "./analyticsField";
import type {
  WalkthroughCoachEvent as Event, WalkthroughCoachFrame as Frame, WalkthroughCoachPlayer as Player,
} from "./walkthroughCoaching";
import { learnMotion, type MotionSample } from "./walkthroughForecast";
import { learnMatch, type Observation } from "./walkthroughLearningSamples";
import { measuredPlay } from "./walkthroughMeasuredPlay";
import { attachDecisionStates } from "./walkthroughOutcomes";
import { validRoleSize } from "./walkthroughRoles";
import { reviewSequences } from "./walkthroughSequences";
import type { TouchReview } from "./walkthroughTouches";

type Decoded = {
  version: number;
  partial?: boolean;
  matchId: string | null;
  startedAt: number | null;
  date: string;
  arena: string;
  size: number;
  players: Pick<Player, "id" | "team">[];
  frames: Frame[];
  events: Event[];
};
export type ProRecord = {
  gameKey: string;
  fileHash: string;
  at: number;
  duration: number;
  size: number;
  observations: Observation[];
  motion: MotionSample;
};

// Only deterministic input errors can be skipped on a later resume.
type Reason = "date" | "arena" | "lineup" | "positions" | "events" | "match_id" | "digest" | "continuity" | "examples";
class TrainingRejection extends Error {
  constructor(readonly code: Reason, message: string) {
    super(message);
  }
}
export function isTrainingRejection(error: unknown) {
  return error instanceof TrainingRejection;
}

const maxMs = 21600000;
const stamp = (t: number) => Number.isSafeInteger(t) && t >= 0 && t <= maxMs;
const vector = (v: unknown, length: number) => Array.isArray(v) && v.length === length &&
  v.every(n => Number.isFinite(n) && Math.abs(n) <= 30000);

function startTime(game: Decoded, duration: number) {
  if (Number.isSafeInteger(game.startedAt) && game.startedAt! >= Date.UTC(2015, 0, 1) &&
      game.startedAt! <= Date.now()) return game.startedAt!;
  // Older files have only a local save time, with no zone. Use the latest
  // possible UTC save instant to avoid using a future game as past evidence.
  const m = /^(20\d\d-\d\d-\d\d)[ :](\d\d)[:-](\d\d)[:-](\d\d)$/.exec(game.date);
  if (m && game.startedAt == null) {
    const iso = m[1] + "T" + m.slice(2).join(":") + ".000Z";
    const saved = Date.parse(iso);
    if (saved >= Date.UTC(2015, 0, 1) && saved <= Date.now() + 14 * 3600000 && new Date(saved).toISOString() === iso)
      return saved + 12 * 3600000 - duration;
  }
  throw new TrainingRejection("date", "Replay has no reliable match date.");
}

function validate(game: Decoded) {
  if (!game || game.version !== 1 || game.partial !== undefined && typeof game.partial !== "boolean" ||
    !validRoleSize(game.size) || typeof game.arena !== "string" || !standardArenas.has(game.arena.toLowerCase()))
    throw new TrainingRejection("arena", "Expected a standard Soccar match.");
  if (!Array.isArray(game.players) || game.players.length !== game.size * 2 ||
    [0, 1].some(side => game.players.filter(p => p?.team === side).length !== game.size) ||
    game.players.some(p => typeof p.id !== "string" || !p.id || p.id.length > 16))
    throw new TrainingRejection("lineup", "Incomplete training lineup.");
  const ids = new Set(game.players.map(p => p.id));
  if (ids.size !== game.players.length || !Array.isArray(game.frames) || game.frames.length > 21601 ||
    game.frames.length < 31 || game.frames.some((f, i) => !f || !stamp(f.t) || i && f.t <= game.frames[i - 1].t ||
      !vector(f.ball, 3) || !Array.isArray(f.cars) || f.cars.length !== ids.size ||
      f.cars.some(c => !c || !ids.has(c.id) || !vector(c.p, 3) || c.v !== undefined && !vector(c.v, 3) ||
        c.facing !== undefined && !vector(c.facing, 2) ||
        c.boost !== undefined && (!Number.isFinite(c.boost) || c.boost < 0 || c.boost > 100)) ||
      new Set(f.cars.map(c => c.id)).size !== ids.size))
    throw new TrainingRejection("positions", "Invalid or insufficient positions.");
  const labels = /^(Touch|Shot|Blue goal|Orange goal|Demolition|Kickoff|Pause|Play resumed|Countdown|Round start)$/i;
  if (!Array.isArray(game.events) || game.events.some(e => !e || !stamp(e.t) || !labels.test(e.label) ||
    e.playerId !== undefined && !ids.has(e.playerId)))
    throw new TrainingRejection("events", "Invalid training events.");
  if (game.matchId != null && typeof game.matchId !== "string")
    throw new TrainingRejection("match_id", "Invalid match identifier.");
}

// A partial recording may have events from outside the available tracking.
// Require moving, adjacent samples on both sides of each such event. Evaluate
// the goal itself as a phase boundary only after verifying that interval.
function measuredEvents(game: Decoded, ordered: Event[], roster: Map<string, Player>) {
  if (!game.partial) return ordered;
  const { frames, size } = game;
  const boundaries = ordered.filter(e => !/goal/i.test(e.label));
  const { playing } = measuredPlay(frames, boundaries, roster, size, 1000);
  let next = 1;
  return ordered.filter(e => {
    if (!/goal|touch|shot/i.test(e.label)) return true;
    while (next < frames.length && frames[next].t < e.t) next++;
    return e.t >= frames[0].t && playing[next];
  });
}

function verifiedFrames(game: Decoded, events: Event[], roster: Map<string, Player>) {
  const { linked, playing } = measuredPlay(game.frames, events, roster, game.size, 1000);
  // Freeze boundaries must apply to short outcomes as well as long sequences.
  const frames = game.frames.map((f, i) => linked[i] && !playing[i] ? { ...f, cut: true } : f);
  let coverage = 0, run = 0;
  // Count each uninterrupted run once. A single isolated step cannot
  // supply both the history and the movement target for a training sample.
  for (let i = 1; i <= frames.length; i++) {
    if (playing[i] && !frames[i - 1].cut) run += frames[i].t - frames[i - 1].t;
    else {
      if (run >= 2000) coverage += run;
      run = 0;
    }
  }
  if (coverage < 30000) throw new TrainingRejection("continuity", "Insufficient continuous match data.");
  return frames;
}

// Import locally using only temporary, match-local seats. The returned record
// has no roster, individual keys, scores, filenames, frame data or replay bytes.
export function prepareProReplay(decoded: unknown, fileHash: string): ProRecord {
  if (!/^[a-f0-9]{64}$/.test(fileHash)) throw new TrainingRejection("digest", "Invalid replay digest.");
  const game = decoded as Decoded;
  validate(game);
  const { size } = game;
  const players = game.players.map(({ id, team }) => ({ id, linked: true, team }));
  const ordered = [...game.events].sort((a, b) => a.t - b.t);
  const duration = Math.max(game.frames.at(-1)!.t, ordered.at(-1)?.t ?? 0);
  const at = startTime(game, duration);
  const roster = new Map(players.map(p => [p.id, p]));
  const events = measuredEvents(game, ordered, roster);
  const frames = verifiedFrames(game, events, roster);
  const touches: TouchReview[] = players.map(({ id }) => {
    const hits = events.filter(e => e.playerId === id && /^touch$/i.test(e.label))
      .map(e => ({ detail: "", score: null, t: e.t }));
    return { average: null, observed: hits.length, playerId: id, scored: 0, touches: hits };
  });
  const samples = learnMatch(players, frames, events, size, 1000, touches);
  attachDecisionStates(players, frames, size, samples, events, 1000);
  reviewSequences(players, frames, events, size, 1000, samples, [], true);
  const motion = learnMotion(players, frames, events, size, 1000);
  if (!motion || !samples.length) throw new TrainingRejection("examples", "No usable training examples.");
  const observations = samples.flatMap(s => s.observations.filter(o => o.state)).sort((a, b) => a.t - b.t);
  // The shared match GUID survives renames and multiple recordings. When an
  // older replay lacks it, the file hash still prevents exact duplicate imports.
  const match = game.matchId?.replaceAll("-", "").toLowerCase();
  const key = match && /^[a-f0-9]{32}$/.test(match) && !/^0+$/.test(match) ? "match/" + match : "file/" + fileHash;
  const gameKey = createHash("sha256").update(key).digest("hex");
  return { at, duration, fileHash, gameKey, motion, observations, size };
}
