import type {
  WalkthroughCoachEvent, WalkthroughCoachFrame as Frame, WalkthroughCoachPlayer as Player, WalkthroughSuggestion,
} from "./walkthroughCoaching";
import type { MatchSample } from "./walkthroughLearningSamples";
import { measuredPlay, phaseBoundary, validStep } from "./walkthroughMeasuredPlay";
import { contactDistance } from "./walkthroughPressure";
import { goalLaneOffset, nearGround, reviewContext, type ReplayRole, validRoleSize } from "./walkthroughRoles";

export type LongResult = {
  outcome: "positive" | "negative" | "neutral";
  kind: "goal" | "shot" | "pressure" | "settled";
  seconds: number;
};
type Step = { t: number; text: string };
export type Sequence = { playerId: string; start: number; end: number; title: string; steps: Step[]; lesson: string };
type Side = 0 | 1;
type Event = WalkthroughCoachEvent & { since?: number };
type Roster = ReadonlyMap<string, Player>;
type Marker = { t: number; side: Side; kind: "goal" | "shot" | "pressure"; since?: number };
type Phase = { frames: Frame[]; goal?: Marker; shots: Marker[]; unattributed: number[] };
type Read = {
  t: number;
  role?: ReplayRole;
  depth: number;
  gap: number;
  access: "you" | "mate" | "team" | "opponent" | "contested" | "loose" | "high";
  cover: "you" | "mate" | "none" | "wide";
};
const horizon = 15000;

// Each interval must have the same cars on both sides. A goal is a boundary,
// so it can close the preceding interval, never join two intervals together.
function phases(frames: Frame[], events: Event[], roster: Roster, size: number, sampleMs: number): Phase[] {
  const { linked } = measuredPlay(frames, events, roster, size, sampleMs);
  const runs: Frame[][] = [];
  let paused = false, cursor = 0, active = false;
  for (const [i, frame] of frames.entries()) {
    while (cursor < events.length && events[cursor].t <= frame.t) {
      const { label } = events[cursor++];
      if (/^pause$|countdown/i.test(label)) paused = true;
      if (/kickoff|round start|play resumed/i.test(label)) paused = false;
    }
    const prior = frames[i - 1];
    if (paused || !linked[i]) { active = false; continue; }
    const ball = frame.ball!, travel = contactDistance(prior.ball!, ball);
    if (travel < 20 && ((Math.hypot(ball[0], ball[1]) < 150 && ball[2]! < 130) ||
      frame.cars.every(c => contactDistance(c.p, prior.cars.find(p => p.id === c.id)!.p) < 2))) {
      active = false;
      continue;
    }
    if (!active) runs.push([prior]);
    runs.at(-1)!.push(frame);
    active = true;
  }
  const next = new Map(frames.map((f, i) => [f, frames[i + 1]]));
  return runs.filter(run => run.at(-1)!.t - run[0].t >= 3000).map(run => {
    const start = run[0], last = run.at(-1)!, following = next.get(last);
    const stops = events.filter(e => e.t > last.t && e.t - last.t <= sampleMs * 1.1 && phaseBoundary.test(e.label));
    const stop = stops[0];
    let goal: Marker | undefined;
    if (stop && /^(Blue|Orange) goal$/i.test(stop.label) && stops[1]?.t !== stop.t &&
        (!following || following.t > stop.t || following.t === stop.t && validStep(last, following, sampleMs))) {
      goal = { kind: "goal", side: /^Blue/i.test(stop.label) ? 0 : 1, t: stop.t };
    }
    const shots: Marker[] = [], unattributed: number[] = [];
    for (const e of events) {
      if (!/^shot$/i.test(e.label) || e.t < start.t || e.t > (goal?.t ?? last.t)) continue;
      const side = e.playerId ? roster.get(e.playerId)?.team : undefined;
      if (side == null || !start.cars.some(c => c.id === e.playerId)) {
        unattributed.push(e.t);
        continue;
      }
      if (e.since !== undefined && (e.since < start.t || e.since >= e.t || e.t - e.since > 1100 ||
          events.some(hit => hit.since === undefined && hit.playerId === e.playerId && /^shot$/i.test(hit.label) &&
            hit.t > e.since! && hit.t <= e.t))) continue;
      shots.push({ kind: "shot", side, since: e.since, t: e.t });
    }
    return { frames: run, goal, shots, unattributed };
  });
}

// Distances show access to a low ball, not who touched it or intended a pass.
function read(frame: Frame, roster: Roster, size: number, id: string, side: Side): Read {
  const ball = frame.ball!, sign = side === 0 ? 1 : -1;
  const me = frame.cars.find(c => c.id === id)!;
  const team = frame.cars.filter(c => roster.get(c.id)?.team === side);
  const gap = contactDistance(me.p, ball);
  const mate = Math.min(...team.filter(c => c !== me).map(c => contactDistance(c.p, ball)));
  const foe = Math.min(...frame.cars.filter(c => !team.includes(c)).map(c => contactDistance(c.p, ball)));
  const own = Math.min(gap, mate);
  let access: Read["access"] = "loose";
  if (!nearGround(ball)) access = "high";
  else if (foe < 550 && foe + 350 < own) access = "opponent";
  else if (own < 550 && own + 350 < foe) access = gap + 250 < mate ? "you" : mate + 250 < gap ? "mate" : "team";
  else if (Math.max(own, foe) < 750) access = "contested";
  const behind = team.filter(c => (ball[1] - c.p[1]) * sign >= 500);
  const middle = behind.filter(c => nearGround(c.p) && goalLaneOffset(c.p, ball, sign) < 1200);
  const cover = middle.includes(me) ? "you" : middle.length ? "mate" : behind.length ? "wide" : "none";
  return { access, cover, depth: sign * ball[1], gap, role: reviewContext(frame, roster, id, side, size)?.role,
    t: frame.t };
}

// Use the same dwell as the rotation report, but only inside this measured
// phase. A momentary change in the closest car is not a settled role change.
function stableRoles(reads: Read[], sampleMs: number) {
  let first = 0;
  for (let i = 1; i <= reads.length; i++) {
    if (i < reads.length && reads[i].role === reads[first].role) continue;
    if (reads[i - 1].t - reads[first].t < Math.max(700, 2 * sampleMs))
      for (let j = first; j < i; j++) reads[j].role = undefined;
    first = i;
  }
}

// Require two seconds of uninterrupted close access in the attacking third.
function pressure(reads: Read[], side: Side) {
  const markers: Marker[] = [];
  let first = 0, prior: Side | undefined;
  for (let i = 0; i <= reads.length; i++) {
    const r = reads[i];
    const pressing = r?.depth >= 1700 && ["you", "mate", "team"].includes(r.access) ? side
      : r?.depth <= -1700 && r.access === "opponent" ? (side === 0 ? 1 : 0) : undefined;
    if (prior === pressing) continue;
    if (prior !== undefined && reads[i - 1].t - reads[first].t >= 2000) {
      markers.push({ kind: "pressure", side: prior, since: reads[first].t, t: reads[i - 1].t });
    }
    first = i;
    prior = pressing;
  }
  return markers;
}

// Preserve the original three-second assessment. Only describe what came
// later, and never grade an incomplete follow-up as a neutral outcome.
function result(t: number, side: Side, phase: Phase, spells: Marker[]): LongResult | undefined {
  const from = t + 3000, end = t + horizon;
  const outcome = (team: Side) => team === side ? "positive" : "negative";
  const goal = phase.goal;
  if (goal && goal.t <= end) {
    if (goal.t <= from) return;
    return { kind: "goal", outcome: outcome(goal.side), seconds: (goal.t - t) / 1000 };
  }
  if (phase.frames.at(-1)!.t < end || phase.unattributed.some(at => at > from && at <= end)) return;
  const shots = phase.shots.filter(s => s.t > from && s.t <= end && (s.since === undefined || s.since >= from));
  if (shots.length) {
    const mixed = shots.some(s => s.side !== shots[0].side);
    return { kind: "shot", outcome: mixed ? "neutral" : outcome(shots[0].side), seconds: horizon / 1000 };
  }
  const last = phase.frames.findLast(f => f.t <= end)!.t;
  const closing = spells.find(s => s.since! <= last - 2000 && s.t >= last);
  if (closing) return { kind: "pressure", outcome: outcome(closing.side), seconds: horizon / 1000 };
  return { kind: "settled", outcome: "neutral", seconds: horizon / 1000 };
}

const accessText = {
  contested: "Both teams were within 8 m of the ball.",
  high: "The ball was in the air.",
  loose: "Neither side had a clear advantage near the ball.",
  mate: "A teammate was closest to the ball.",
  opponent: "An opponent was closest to the ball.",
  team: "Your side was closer to the ball.",
  you: "You were closest to the ball.",
};
function describe(r: Read, size: number) {
  const zone = Math.abs(r.depth) < 350 ? "near midfield"
    : `${Math.round(Math.abs(r.depth) / 100)} m into ${r.depth > 0 ? "their" : "your"} half`;
  const role = r.role === "first" ? "first in rotation" : r.role === "last" ? "last in rotation" :
    r.role === "support" ? "in support" : undefined;
  const position = r.cover === "you" ? `You were ${role ? role + " and " : ""}between the ball and goal.`
    : r.cover === "mate" ? role ? `You were ${role} with a teammate behind the ball.`
      : "A teammate was behind the ball in the middle."
      : r.cover === "none" && size > 1 ? "Nobody on your side was 5 m behind the ball."
        : `You were ${Math.round(r.gap / 100)} m away.`;
  return `The ball was ${zone}. ${accessText[r.access]} ${position}`;
}

function lesson(r: Read, size: number, run: Read[]) {
  if (r.access === "you" && run.some(s => s.t > r.t && s.access === "mate"))
    return "If a teammate moves in for the next touch, turn outside their path. Check who can cover the return.";
  if (r.access === "you") return size === 1
    ? "Check the defender before your next touch. Keep it close enough to block if they turn back in."
    : "Check where your cover is before the next touch. If nobody is behind you, keep the ball within reach.";
  if (r.access === "mate") return r.cover === "you"
    ? "Keep the ball and your teammate in view. Move up when you can still reach a blocked touch."
    : "Look behind the play. If there is no cover, get goal-side before moving up for a pass.";
  if (r.access === "high")
    return "Watch where the ball will land. If you cannot reach it first, get between the landing point and goal.";
  if (size > 1 && r.cover === "mate") return r.role === "support"
    ? "Move to the side of the challenge. Leave enough room to react if the ball comes back toward you."
    : "Check that your teammate can still cover the middle. If they can, close the gap as the ball comes free.";
  if (size > 1 && r.cover === "none")
    return "Look for the first car that can get back. If that is you, take the inside route toward your goal.";
  return "Stay between the ball and your goal. Close the gap when the attacker's touch runs ahead.";
}

function eventText(marker: Marker, side: Side, size: number) {
  const ours = marker.side === side;
  const subject = ours ? size === 1 ? "You" : "Your team" : size === 1 ? "Your opponent" : "The other team";
  if (marker.kind === "goal") return `${subject} scored.`;
  if (marker.kind === "shot") return marker.since === undefined ? `${subject} took a shot.`
    : `A shot for ${subject.toLowerCase()} was recorded by this point.`;
  return ours ? "Your side stayed closer to the ball in their end for at least two seconds."
    : "The other side stayed closer to the ball in your end for at least two seconds.";
}

function clip(reads: Read[], id: string, side: Side, size: number, shots: Marker[], end: number,
  marker?: Marker, focus?: number): Sequence | undefined {
  const run = reads.filter(r => r.t >= end - horizon && r.t <= end);
  if (run.length < 4 || end - run[0].t < 4000) return;
  const start = run[0].t;
  const selected: Step[] = [{ t: start, text: describe(run[0], size) }];
  const decision = run.find(r => r.t === focus);
  if (decision && decision.t !== start && decision.t < end)
    selected.push({ t: decision.t, text: describe(decision, size) });
  for (const team of [side, 1 - side]) {
    const shot = shots.findLast(s => s.side === team && (s.since ?? s.t) > start && s.t < end &&
      selected.every(p => p.t !== s.t));
    if (shot) selected.push({ t: shot.t, text: eventText(shot, side, size) });
  }
  const changes = run.slice(1).map((r, i) => {
    const prev = run[i];
    const score = 3 * Number(prev.access !== r.access) + 2 * Number(prev.cover !== r.cover) +
      Number(!!r.role && !!prev.role && prev.role !== r.role) + Number(Math.abs(prev.depth - r.depth) > 900);
    return { r, score };
  }).sort((a, b) => b.score - a.score);
  for (const { r, score } of changes) {
    if (selected.length >= 5 || !score) break;
    if (end - r.t < 700 || selected.some(p => Math.abs(p.t - r.t) < 1200)) continue;
    selected.push({ t: r.t, text: describe(r, size) });
  }
  if (selected.length < 2) {
    const middle = run[Math.floor(run.length / 2)];
    if (!marker && !changes[0]?.score) return;
    selected.push({ t: middle.t, text: describe(middle, size) });
  }
  const last = run.at(-1)!;
  selected.push({ t: end, text: marker ? eventText(marker, side, size) : describe(last, size) });
  const own = marker?.side === side;
  const title = !marker ? "How the play developed" : marker.kind === "goal"
    ? own ? "Before your side scored" : "Before the other side scored"
    : marker.kind === "shot" ? own ? "Building a shot" : "Facing a shot"
      : own ? "Keeping pressure up" : "Defending under pressure";
  return { end, lesson: lesson(decision ?? changes[0]?.r ?? run[0], size, run), playerId: id, start,
    steps: selected.sort((a, b) => a.t - b.t), title };
}

// The timeline owns these annotations. Never use an eventual score to
// reclassify the original choice, its short result, or the recommended route.
export function reviewSequences(players: Player[], frames: Frame[], events: Event[], size: number | null,
  sampleMs: number, samples: MatchSample[], suggestions: WalkthroughSuggestion[], historyOnly: boolean): Sequence[] {
  for (const sample of samples) for (const observation of sample.observations) delete observation.followUp;
  if (!historyOnly) for (const note of suggestions) delete note.sequence;
  if (!validRoleSize(size) || !(sampleMs > 0 && sampleMs <= 1000) || frames.length < 4) return [];
  const roster = new Map(players.map(p => [p.id, p]));
  if (roster.size !== players.length || frames.some((f, i) => i && f.t <= frames[i - 1].t)) return [];
  const runs = phases(frames, [...events].sort((a, b) => a.t - b.t), roster, size, sampleMs);
  const clips: Sequence[] = [];
  for (const { id, linked, team: side, tracked } of players) {
    if (!linked || tracked === false || side === null) continue;
    const observations = samples.find(s => s.playerId === id)?.observations ?? [];
    if (historyOnly && !observations.length) continue;
    const notes = suggestions.filter(s => s.playerId === id);
    const highlights: { clip: Sequence; priority: number }[] = [];
    for (const phase of runs) {
      if (!phase.frames[0].cars.some(c => c.id === id)) continue;
      const reads = phase.frames.map(f => read(f, roster, size, id, side));
      const times = new Set(reads.map(r => r.t));
      const spells = pressure(reads, side);
      for (const observation of observations) {
        if (!times.has(observation.t)) continue;
        const followUp = result(observation.t, side, phase, spells);
        if (followUp) observation.followUp = followUp;
      }
      if (historyOnly) continue;
      stableRoles(reads, sampleMs);
      const markers = [...(phase.goal ? [phase.goal] : []), ...phase.shots, ...spells];
      for (const marker of markers) {
        const sequence = clip(reads, id, side, size, phase.shots, marker.t, marker);
        if (sequence) highlights.push({ clip: sequence, priority: marker.kind === "goal" ? 3 :
          marker.kind === "shot" ? 2 : 1 });
      }
      for (const note of notes) {
        if (!times.has(note.t)) continue;
        const marker = markers.find(m => m.t > note.t && m.t <= note.t + horizon &&
          (m.kind !== "shot" || (m.since ?? m.t) >= note.t));
        const end = marker?.t ?? reads.find(r => r.t >= note.t + 8000)?.t ?? reads.at(-1)!.t;
        const sequence = clip(reads, id, side, size, phase.shots, end, marker, note.t);
        if (sequence) note.sequence = sequence;
      }
    }
    const chosen: Sequence[] = [];
    for (const item of highlights.sort((a, b) => b.priority - a.priority || a.clip.end - b.clip.end)) {
      if (chosen.length >= 6) break;
      if (chosen.some(c => c.start <= item.clip.end && item.clip.start <= c.end &&
          Math.abs(c.end - item.clip.end) < 5500)) continue;
      chosen.push(item.clip);
    }
    clips.push(...chosen);
  }
  return clips.sort((a, b) => a.start - b.start || a.end - b.end);
}
