import type {
  WalkthroughCoachEvent, WalkthroughCoachFrame as Frame, WalkthroughCoachPlayer as Player, WalkthroughSuggestion,
} from "./walkthroughCoaching";
import type { MatchSample } from "./walkthroughLearningSamples";
import { decisionWindowMs as horizon } from "./walkthroughBuildup";
import { measuredPlay, phaseBoundary, validStep } from "./walkthroughMeasuredPlay";
import { contactDistance } from "./walkthroughPressure";
import { goalLaneOffset, nearGround, reviewContext, type ReplayRole, validRoleSize } from "./walkthroughRoles";

export type LongResult = {
  outcome: "positive" | "negative" | "neutral";
  kind: "goal" | "shot" | "pressure" | "settled";
  seconds: number;
};
type Step = { t: number; text: string };
export type Sequence = {
  playerId: string; start: number; end: number; decisionAt?: number; title: string; steps: Step[]; lesson: string;
};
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

// Callers supply ordered frames and events. Each interval must have the same
// cars on both sides. A goal can close an interval, never join two intervals.
function phases(frames: Frame[], events: Event[], roster: Roster, size: number, sampleMs: number): Phase[] {
  const { playing } = measuredPlay(frames, events, roster, size, sampleMs);
  const runs: Frame[][] = [];
  for (const [i, frame] of frames.entries()) {
    if (!playing[i]) continue;
    if (!playing[i - 1]) runs.push([frames[i - 1]]);
    runs.at(-1)!.push(frame);
  }
  const next = new Map(frames.map((f, i) => [f, frames[i + 1]]));
  const stops = events.filter(e => phaseBoundary.test(e.label));
  const attempts = events.filter(e => /^shot$/i.test(e.label));
  let boundary = 0, shot = 0;
  return runs.map(run => {
    const start = run[0], last = run.at(-1)!, following = next.get(last);
    while (boundary < stops.length && stops[boundary].t <= last.t) boundary++;
    const stop = stops[boundary];
    let goal: Marker | undefined;
    if (stop && stop.t - last.t <= sampleMs * 1.1 && /^(Blue|Orange) goal$/i.test(stop.label) &&
        stops[boundary + 1]?.t !== stop.t &&
        (!following || following.t > stop.t || following.t === stop.t && validStep(last, following, sampleMs))) {
      goal = { kind: "goal", side: /^Blue/i.test(stop.label) ? 0 : 1, t: stop.t };
    }
    const shots: Marker[] = [], unattributed: number[] = [];
    while (shot < attempts.length && attempts[shot].t < start.t) shot++;
    for (let i = shot; i < attempts.length && attempts[i].t <= (goal?.t ?? last.t); i++) {
      const e = attempts[i];
      const side = e.playerId ? roster.get(e.playerId)?.team : undefined;
      if (side == null || !start.cars.some(c => c.id === e.playerId)) {
        unattributed.push(e.t);
        continue;
      }
      if (e.since !== undefined && (e.since < start.t || e.since >= e.t || e.t - e.since > 1100 ||
          attempts.some(hit => hit.since === undefined && hit.playerId === e.playerId &&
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

function lesson(r: Read, size: number) {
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

function transitions(run: Read[]) {
  return run.slice(1).map((r, i) => {
    const prev = run[i];
    const score = 3 * Number(prev.access !== r.access) + 2 * Number(prev.cover !== r.cover) +
      Number(!!r.role && !!prev.role && prev.role !== r.role) + Number(Math.abs(prev.depth - r.depth) > 900);
    return { r, score };
  }).sort((a, b) => b.score - a.score);
}

// A standalone highlight looks back from the event that made it noteworthy.
function clip(reads: Read[], id: string, side: Side, size: number, shots: Marker[],
  marker: Marker): Sequence | undefined {
  const end = marker.t;
  const run = reads.filter(r => r.t >= end - horizon && r.t <= end);
  if (run.length < 4 || end - run[0].t < 4000) return;
  const start = run[0].t;
  const selected: Step[] = [{ t: start, text: describe(run[0], size) }];
  for (const team of [side, 1 - side]) {
    const shot = shots.findLast(s => s.side === team && (s.since ?? s.t) > start && s.t < end &&
      selected.every(p => p.t !== s.t));
    if (shot) selected.push({ t: shot.t, text: eventText(shot, side, size) });
  }
  const changes = transitions(run);
  for (const { r, score } of changes) {
    if (selected.length >= 5 || !score) break;
    if (end - r.t < 700 || selected.some(p => Math.abs(p.t - r.t) < 1200)) continue;
    selected.push({ t: r.t, text: describe(r, size) });
  }
  if (selected.length < 2) {
    const middle = run[Math.floor(run.length / 2)];
    selected.push({ t: middle.t, text: describe(middle, size) });
  }
  selected.push({ t: end, text: eventText(marker, side, size) });
  const own = marker.side === side;
  const title = marker.kind === "goal"
    ? own ? "Before your side scored" : "Before the other side scored"
    : marker.kind === "shot" ? own ? "Building a shot" : "Facing a shot"
      : own ? "Keeping pressure up" : "Defending under pressure";
  return { end, lesson: lesson(changes[0]?.r ?? run[0], size), playerId: id, start,
    steps: selected.sort((a, b) => a.t - b.t), title };
}

// A decision has two independent windows. A shot or a change of pressure
// belongs in the timeline, but only a break in measured play ends the view.
function decisionClip(reads: Read[], index: number, phase: Phase, id: string, side: Side,
  size: number, sampleMs: number): Sequence {
  const decisionAt = reads[index].t;
  let first = index, last = index;
  while (first > 0 && decisionAt - reads[first - 1].t <= horizon) first--;
  while (last + 1 < reads.length && reads[last + 1].t - decisionAt <= horizon) last++;
  const start = reads[first].t;
  const goal = phase.goal && phase.goal.t - decisionAt <= horizon ? phase.goal : undefined;
  const end = goal?.t ?? reads[last].t;

  // Do not backdate a settled role to a moment when the player had only
  // just changed places. Even the decision itself uses past dwell only.
  const dwell = Math.max(700, 2 * sampleMs);
  let entered = start;
  const run = reads.slice(first, last + 1).map((r, i, raw) => {
    if (i && r.role !== raw[i - 1].role) entered = r.t;
    return r.t - entered >= dwell ? r : { ...r, role: undefined };
  });
  const pivot = index - first, decision = run[pivot];
  const selected = new Map<number, string>();
  const add = (t: number, text: string) => selected.set(t, [selected.get(t), text].filter(Boolean).join(" "));

  // Select each half separately so a busy finish cannot displace the
  // build-up. A delayed shot counter that straddles the decision cannot
  // tell us whether the shot came before or after it.
  function highlights(part: Read[], until: number, after: boolean) {
    const limit = selected.size + 3;
    for (const team of [side, 1 - side]) {
      const shot = phase.shots.findLast(s => s.side === team && (s.since ?? s.t) >= part[0].t &&
        s.t <= until && (!after || s.t > decisionAt));
      if (shot) add(shot.t, eventText(shot, side, size));
    }
    const spell = pressure(part, side).at(-1);
    if (spell) add(spell.t, eventText(spell, side, size));
    for (const { r, score } of transitions(part)) {
      if (!score || selected.size >= limit) break;
      if ([...selected.keys()].every(t => Math.abs(t - r.t) >= 1200)) add(r.t, describe(r, size));
    }
  }

  if (start < decisionAt) add(start, describe(run[0], size));
  add(decisionAt, describe(decision, size));
  highlights(run.slice(0, pivot + 1), decisionAt, false);
  if (end > decisionAt) {
    if (!goal) add(end, describe(run.at(-1)!, size));
    highlights(run.slice(pivot), end, true);
    if (goal) add(end, eventText(goal, side, size));
  }
  const steps = [...selected].sort(([a], [b]) => a - b).map(([t, text]) => ({
    t, text: (t < decisionAt ? "Build-up" : t === decisionAt ? "Decision" : "Afterward") + " · " + text,
  }));
  return { decisionAt, end, lesson: lesson(decision, size), playerId: id, start, steps,
    title: "The play around your decision" };
}

// Role and last-defender examples have a short evidence panel. Keep their
// measured immediate result intact and append one later observation, if any.
type Example = { playerId: string; t: number; evidence: NonNullable<WalkthroughSuggestion["evidence"]> };
function laterEvidence(example: Example, phase: Phase, reads: Read[], index: number, side: Side, size: number) {
  const from = example.t + 3000, until = example.t + horizon;
  const goal = phase.goal && phase.goal.t <= until ? phase.goal : undefined;
  const shot = phase.shots.find(s => (s.since ?? s.t) > from && s.t <= until);
  const event = goal ?? shot;
  let last = index;
  while (last + 1 < reads.length && reads[last + 1].t <= until) last++;
  const at = event?.t ?? reads[last].t;
  if (at <= from) return;
  const text = event ? eventText(event, side, size) : accessText[reads[last].access];
  const elapsed = Math.round((at - example.t) / 100) / 10;
  const later = `After ${elapsed} s, ${text[0].toLowerCase()}${text.slice(1)}`;
  example.evidence.after = [example.evidence.after, later].filter(Boolean).join(" ");
}

// The timeline owns these annotations. Never use an eventual score to
// reclassify the original choice, its short result, or the recommended route.
export function reviewSequences(players: Player[], frames: Frame[], events: Event[], size: number | null,
  sampleMs: number, samples: MatchSample[], suggestions: WalkthroughSuggestion[], historyOnly: boolean,
  examples: Example[] = []): Sequence[] {
  for (const sample of samples) for (const observation of sample.observations) delete observation.followUp;
  if (!historyOnly) for (const note of suggestions) delete note.sequence;
  if (!validRoleSize(size) || !(sampleMs > 0 && sampleMs <= 1000) || frames.length < 2) return [];
  const roster = new Map(players.map(p => [p.id, p]));
  if (roster.size !== players.length || frames.some((f, i) => i && f.t <= frames[i - 1].t)) return [];
  const runs = phases(frames, [...events].sort((a, b) => a.t - b.t), roster, size, sampleMs);
  const clips: Sequence[] = [];
  for (const { id, linked, team: side, tracked } of players) {
    if (!linked || tracked === false || side === null) continue;
    const observations = samples.find(s => s.playerId === id)?.observations ?? [];
    if (historyOnly && !observations.length) continue;
    const notes = suggestions.filter(s => s.playerId === id);
    const clipsForPlayer = examples.filter(e => e.playerId === id);
    const highlights: { clip: Sequence; priority: number }[] = [];
    for (const phase of runs) {
      if (!phase.frames[0].cars.some(c => c.id === id)) continue;
      const short = phase.frames.at(-1)!.t - phase.frames[0].t < 3000;
      if (short && (historyOnly || !notes.length)) continue;
      const reads = phase.frames.map(f => read(f, roster, size, id, side));
      const times = new Map(reads.map((r, i) => [r.t, i]));
      if (!historyOnly) for (const note of notes) {
        const index = times.get(note.t);
        if (index !== undefined) note.sequence = decisionClip(reads, index, phase, id, side, size, sampleMs);
      }
      if (short) continue;
      if (!historyOnly) for (const example of clipsForPlayer) {
        const index = times.get(example.t);
        if (index !== undefined) laterEvidence(example, phase, reads, index, side, size);
      }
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
        const sequence = clip(reads, id, side, size, phase.shots, marker);
        if (sequence) highlights.push({ clip: sequence, priority: marker.kind === "goal" ? 3 :
          marker.kind === "shot" ? 2 : 1 });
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
