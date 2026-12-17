import type { buildWalkthroughMatch } from "./walkthrough";
import type { WalkthroughCoachEvent, WalkthroughCoachFrame, WalkthroughSuggestion } from "./walkthroughCoaching";
import { decisionWindowMs } from "./walkthroughBuildup";
import { measuredPlay, phaseBoundary } from "./walkthroughMeasuredPlay";
import { explainRoles, type ReplayRole, reviewContext, validRoleSize } from "./walkthroughRoles";
import { reviewSequences, type Sequence } from "./walkthroughSequences";

type Report = NonNullable<Awaited<ReturnType<typeof buildWalkthroughMatch>>>;
type Review = Report["learning"][number];
type Clip = Report["roleAnalysis"][number]["groups"][number]["examples"][number];

const seconds = (ms: number) => ms / 1000;
const fits = (value: unknown) => Buffer.byteLength(JSON.stringify(value)) <= 6144;
const pattern = ({ title, detail, next }: Review["patterns"][number]) => ({ detail, next, title });

function learningSummary(review: Review, compact = false) {
  return {
    counterGames: review.counterGames,
    counterSummary: compact ? undefined : review.counterSummary,
    currentSummary: compact ? undefined : review.currentSummary,
    focus: compact ? undefined : review.focus,
    games: review.games,
    level: compact ? undefined : review.level,
    liveGames: review.liveGames,
    patterns: compact ? [] : review.patterns.slice(0, 2).map(pattern),
    pending: review.pending,
    progression: !compact && review.progression ? pattern(review.progression) : undefined,
    replayGames: review.replayGames,
    seriesGames: review.seriesGames,
    validation: compact ? undefined : review.validation,
  };
}

function timeline(sequence: Sequence, t: number) {
  type Step = { elapsedSeconds: number; text: string };
  const before: Step[] = [], decision: Step[] = [], after: Step[] = [];
  for (const step of sequence.steps) {
    if (Math.abs(step.t - t) > decisionWindowMs || step.t < sequence.start || step.t > sequence.end) continue;
    const part = step.t < t ? before : step.t === t ? decision : after;
    part.push({ elapsedSeconds: seconds(step.t), text: step.text.replace(/^(?:Build-up|Decision|Afterward) · /u, "") });
  }
  if (decision.length) return { after, before, decision };
}

function moment(note: WalkthroughSuggestion, role?: ReplayRole, clip?: Clip, sequence?: Sequence) {
  // Mirror the walkthrough's default role view. An adjustment to a teammate or a
  // simulated route takes precedence over generic advice for the same position.
  const tip = role && !note.options.some(o => !o.illustrated) && note.decision !== "adapt"
    ? note.roleWorkup?.[role] : undefined;
  const { insight, evidence } = note;
  const { forecast, reference } = insight ?? {};
  const options = insight?.alternatives?.map(({ action, detail }) => ({ action, detail })) ??
    note.options.map(({ label, outcome }) => ({ action: label, detail: outcome }));
  return {
    advanced: note.coach?.checkpoint ?? tip?.advanced ?? note.advanced,
    alternatives: options.length ? options.slice(0, 2) : undefined,
    basis: insight?.basis,
    compare: note.coach?.action ?? tip?.compare ?? note.compare,
    cue: note.coach?.why ?? tip?.cue ?? note.cue ?? note.detail,
    elapsedSeconds: seconds(note.t),
    evidence: evidence && { after: evidence.after, at: evidence.at, before: evidence.before },
    forecast: forecast === reference ? undefined : forecast,
    history: note.history,
    kind: note.kind,
    observedFollowUp: clip && { outcome: clip.outcome, seconds: seconds(clip.outcomeMs) },
    recordedChoice: note.recordedChoice ?? note.coach?.observed,
    reference,
    role,
    sequence: sequence && timeline(sequence, note.t),
    takeaway: insight?.takeaway,
    title: note.coach?.title ?? tip?.title ?? note.title,
    zone: note.context?.zone,
  };
}

function priority(note: WalkthroughSuggestion) {
  return Number(!!note.insight?.reference) * 8 + Number(note.decision === "adapt") * 4 +
    Number(!!note.history) * 2;
}

function rotationSummary(row: Report["roles"][number], durationMs: number) {
  const totals = new Map<ReplayRole, number>();
  for (const { role, t, end } of row.spans) {
    const duration = Math.min(durationMs, end) - t;
    if (duration > 0) totals.set(role, (totals.get(role) ?? 0) + duration);
  }
  if (!totals.size) return;
  const secondsByRole = Object.fromEntries([...totals].map(([role, ms]) => [role, seconds(ms)]));
  return { handoffs: row.rotations.length, secondsByRole };
}

// An explicit question can land between the highlights chosen for playback.
// Base the recommendation on active play leading up to the decision. A later
// touch, track cut or missing follow-through can only change the evidence.
function inspectMoment(report: Report, frames: WalkthroughCoachFrame[], events: WalkthroughCoachEvent[],
  player: Report["players"][number], target: number): WalkthroughSuggestion | undefined {
  const { sampleMs, teamSize } = report;
  if (player.team === null || !validRoleSize(teamSize) || sampleMs <= 0 || sampleMs > 1000) return;
  const index = frames.findLastIndex(f => f.t <= target && target - f.t <= sampleMs / 2);
  if (index < 1) return;
  const frame = frames[index];
  const roster = new Map(report.players.map(p => [p.id, p]));
  const context = reviewContext(frame, roster, player.id, player.team, teamSize);
  const instant = report.liveReads?.find(r => r.playerId === player.id)?.moments.find(m => m.t === frame.t);
  if (instant && !events.some(e => e.t > frame.t && e.t <= target && /touch|shot/i.test(e.label)) &&
    !report.touchQuality.some(row => row.touches.some(h => h.t > frame.t && h.t <= target))) {
    const { action, why, title, watch, forecast } = instant;
    return {
      coach: { action, checkpoint: watch, title, why }, context, detail: why,
      ...(forecast && { insight: { forecast: forecast.cue } }),
      kind: "decision", options: [], playerId: player.id, t: frame.t, title,
    };
  }
  const role = context?.role;
  if (!role) return;
  const play = measuredPlay(frames, events, roster, teamSize, sampleMs);
  let first = index;
  // A full-match rotation span may be confirmed by samples after this
  // moment. Check the position over the preceding observations directly.
  while (play.playing[first] && frame.t - frames[first].t < 800) {
    first--;
    if (reviewContext(frames[first], roster, player.id, player.team, teamSize)?.role !== role) return;
  }
  if (frame.t - frames[first].t < 800) return;
  const touches = report.touchQuality.find(t => t.playerId === player.id)?.touches;
  const read = play.at(index, player.id, player.team, touches, true);
  const tip = explainRoles(frame, roster, player.id, player.team, teamSize, read)?.[role] ?? read.adjustment;
  if (!tip) return;
  return {
    advanced: tip.advanced, compare: tip.compare, context, detail: tip.cue,
    evidence: read.evidence,
    kind: "decision", options: [], playerId: player.id, recordedChoice: read.adjustment?.recordedChoice,
    t: frame.t, title: tip.title,
  };
}

// Project one authorized walkthrough handle. Nothing from the roster, raw
// tracks, simulated paths, or identifiers belongs in the model conversation.
export function coachingDigest(report: Report, playerId: string, atSeconds?: number,
  frames: WalkthroughCoachFrame[] = report.frames, events: WalkthroughCoachEvent[] = report.events) {
  const player = report.players.find(p => p.id === playerId);
  if (!player?.linked) return;
  const target = atSeconds === undefined ? undefined : atSeconds * 1000;
  const measured = report.standardPitch && player.tracked;
  const review = report.learning.find(r => r.playerId === playerId);
  const roles = measured ? report.roles.find(r => r.playerId === playerId) : undefined;
  const last = measured ? report.lastBack.find(r => r.playerId === playerId) : undefined;
  const stableRole = (t: number) => roles?.spans.find(s => s.t <= t && t < s.end && t <= report.durationMs)?.role;
  const inspected = measured && target !== undefined && target >= 0 && target <= report.durationMs
    ? inspectMoment(report, frames, events, player, target) : undefined;
  const roleAtRequestedSecond = target === undefined ? undefined : inspected?.context?.role ?? stableRole(target);

  function nearby(t: number, role = stableRole(t)) {
    if (target === undefined) return true;
    if (!(target >= 0 && target <= report.durationMs) || Math.abs(t - target) > 1000) return false;
    if (roleAtRequestedSecond && role && roleAtRequestedSecond !== role) return false;
    const between = (time: number) => Math.min(t, target) < time && time <= Math.max(t, target);
    return !events.some(e => between(e.t) && phaseBoundary.test(e.label)) &&
      !frames.some(f => f.cut && between(f.t));
  }
  const notes = measured ? report.suggestions.filter(n => n.playerId === playerId && nearby(n.t, n.context?.role)) : [];
  notes.sort((a, b) => target === undefined ? priority(b) - priority(a) :
    Math.abs(a.t - target) - Math.abs(b.t - target));
  const moments: ReturnType<typeof moment>[] = [];
  const summary = {
    durationSeconds: seconds(report.durationMs),
    lastBack: last && last.observedSeconds > 0 ? {
      challenge: last.challenge,
      observedSeconds: last.observedSeconds,
      opportunities: last.opportunities,
      shadow: last.shadow,
      unclear: last.unclear,
    } : undefined,
    learning: review && learningSummary(review),
    moments,
    requestedSecond: atSeconds,
    roleAtRequestedSecond,
    rotations: roles && rotationSummary(roles, report.durationMs),
    source: report.source,
    standardPitch: report.standardPitch,
    startedAt: report.startedAt,
    team: player.team === 0 ? "blue" : player.team === 1 ? "orange" : undefined,
    teamSize: report.teamSize,
  };
  if (review && !fits(summary)) summary.learning = learningSummary(review, true);

  // Budget each decision with its entire measured window. A busy finish or a
  // lower-priority highlight must never crowd out what led to this decision.
  function add(note: WalkthroughSuggestion, role?: ReplayRole, clip?: Clip) {
    let sequence = note.sequence;
    if (sequence?.playerId !== playerId || sequence.decisionAt !== note.t) {
      const synthetic = { ...note };
      const window = frames.filter(f => Math.abs(f.t - note.t) <= decisionWindowMs);
      reviewSequences(report.players, window, events, report.teamSize, report.sampleMs, [], [synthetic], false);
      sequence = synthetic.sequence;
    }
    const item = moment(note, role, clip, sequence);
    if (moments.some(m => m.title === item.title && m.role === role)) return;
    if (item.reference && moments.some(m => m.reference === item.reference)) item.reference = undefined;
    moments.push(item);
    if (fits(summary)) return;
    if (moments.length === 1) {
      const learning = summary.learning;
      if (review) summary.learning = learningSummary(review, true);
      if (fits(summary)) return;
      item.advanced = item.history = undefined;
      if (fits(summary)) return;
      summary.learning = learning;
    }
    moments.pop();
  }

  // Prefer a reliable sample at the requested instant over a nearby highlight.
  // Preserve an exact highlight's richer comparisons and reviewed alternatives.
  if (target !== undefined && inspected && nearby(inspected.t, roleAtRequestedSecond) &&
      (!notes.length || Math.abs(notes[0].t - target) > target - inspected.t)) add(inspected, roleAtRequestedSecond);
  for (const note of notes) {
    if (moments.length >= (target === undefined ? 3 : 1)) break;
    add(note, note.context?.role ?? (note.decision === "adapt" ? undefined : stableRole(note.t)));
  }
  if (measured && !moments.length) {
    const groups = report.roleAnalysis.find(r => r.playerId === playerId)?.groups ?? [];
    const examples = groups.flatMap(({ role, examples }) => examples.flatMap(clip => {
      const tip = clip.roleWorkup?.[role];
      return tip && nearby(clip.t, role) ? [{ clip, role, tip }] : [];
    }));
    if (target !== undefined) examples.sort((a, b) => Math.abs(a.clip.t - target) - Math.abs(b.clip.t - target));
    if (examples.length) {
      const { clip, role, tip } = examples[0];
      add({
        detail: tip.cue, evidence: clip.evidence, kind: "decision", options: [], playerId,
        recordedChoice: clip.choice, roleWorkup: clip.roleWorkup, t: clip.t, title: tip.title,
      }, role, clip);
    }
  }
  const relevant = (s: Report["sequences"][number]) =>
    measured && s.playerId === playerId && (target === undefined || (s.start <= target && target <= s.end));
  const attached = notes.find(n => n.sequence && n.sequence.decisionAt === undefined && relevant(n.sequence) &&
    moments.some(m => !m.sequence && m.elapsedSeconds === seconds(n.t)))?.sequence;
  const play = moments.length ? attached : report.sequences.find(relevant);
  const sequence = play && {
    lesson: attached ? undefined : play.lesson,
    steps: play.steps.map(({ t, text }) => ({ elapsedSeconds: seconds(t), text })),
    title: play.title,
  };
  return { ...summary, sequence: sequence && fits({ ...summary, sequence }) ? sequence : undefined };
}
