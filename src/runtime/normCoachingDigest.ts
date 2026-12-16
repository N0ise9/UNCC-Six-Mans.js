import type { buildWalkthroughMatch } from "./walkthrough";
import type { WalkthroughCoachFrame, WalkthroughSuggestion } from "./walkthroughCoaching";
import { measuredPlay, phaseBoundary } from "./walkthroughMeasuredPlay";
import { explainRoles, type ReplayRole, reviewContext, validRoleSize } from "./walkthroughRoles";

type Report = NonNullable<Awaited<ReturnType<typeof buildWalkthroughMatch>>>;
type Review = Report["learning"][number];
type Clip = Report["roleAnalysis"][number]["groups"][number]["examples"][number];

const seconds = (ms: number) => ms / 1000;
const fits = (value: unknown) => Buffer.byteLength(JSON.stringify(value)) <= 6144;
const pattern = ({ title, detail, next }: Review["patterns"][number]) => ({ detail, next, title });

function learningSummary(review: Review) {
  return {
    counterGames: review.counterGames,
    counterSummary: review.counterSummary,
    currentSummary: review.currentSummary,
    focus: review.focus,
    games: review.games,
    level: review.level,
    liveGames: review.liveGames,
    patterns: review.patterns.slice(0, 2).map(pattern),
    pending: review.pending,
    progression: review.progression && pattern(review.progression),
    replayGames: review.replayGames,
    seriesGames: review.seriesGames,
    validation: review.validation,
  };
}

function moment(note: WalkthroughSuggestion, role?: ReplayRole, clip?: Clip) {
  // Mirror the walkthrough's default role view. An adjustment to a teammate or a
  // simulated route takes precedence over generic advice for the same position.
  const tip = role && !note.options.length && note.decision !== "adapt" ? note.roleWorkup?.[role] : undefined;
  const { insight, evidence } = note;
  const { forecast, reference } = insight ?? {};
  const options = insight?.alternatives?.map(({ action, detail }) => ({ action, detail })) ??
    note.options.map(({ label, outcome }) => ({ action: label, detail: outcome }));
  return {
    advanced: tip?.advanced ?? note.advanced,
    alternatives: options.length ? options.slice(0, 2) : undefined,
    basis: insight?.basis,
    compare: tip?.compare ?? note.compare,
    cue: tip?.cue ?? note.cue ?? note.detail,
    elapsedSeconds: seconds(note.t),
    evidence: evidence && { after: evidence.after, at: evidence.at, before: evidence.before },
    forecast,
    history: note.history,
    kind: note.kind,
    observedFollowUp: clip && { outcome: clip.outcome, seconds: seconds(clip.outcomeMs) },
    recordedChoice: note.recordedChoice,
    reference,
    role,
    takeaway: insight?.takeaway,
    title: tip?.title ?? note.title,
    zone: note.context?.zone,
  };
}

function priority(note: WalkthroughSuggestion) {
  return Number(!!note.insight?.reference) * 8 + Number(note.decision === "adapt") * 4 +
    Number(!!note.history) * 2 + Number(!!note.evidence?.after);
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
// Require continuous observations on both sides of the requested sample before
// using the same field read and role advice as the walkthrough.
function inspectMoment(report: Report, frames: WalkthroughCoachFrame[], player: Report["players"][number],
  target: number, role: ReplayRole) {
  const { sampleMs, teamSize } = report;
  if (player.team === null || !validRoleSize(teamSize) || sampleMs <= 0 || sampleMs > 1000) return;
  const index = frames.findIndex(f => Math.abs(f.t - target) <= sampleMs / 2);
  if (index < 1) return;
  const frame = frames[index];
  const roster = new Map(report.players.map(p => [p.id, p]));
  const context = reviewContext(frame, roster, player.id, player.team, teamSize);
  if (context?.role !== role) return;
  const play = measuredPlay(frames, report.events, roster, teamSize, sampleMs);
  let first = index, last = index;
  while (play.linked[first] && frame.t - frames[first].t < 800) first--;
  while (play.linked[last + 1] && frames[last].t - frame.t < 1000) last++;
  if (frame.t - frames[first].t < 800 || frames[last].t - frame.t < 1000) return;
  const touches = report.touchQuality.find(t => t.playerId === player.id)?.touches;
  const read = play.at(index, player.id, player.team, touches);
  const tip = explainRoles(frame, roster, player.id, player.team, teamSize, read)?.[role];
  if (!tip) return;
  return moment({
    advanced: tip.advanced, compare: tip.compare, context, detail: tip.cue, evidence: read.evidence,
    kind: "decision", options: [], playerId: player.id, recordedChoice: read.adjustment?.recordedChoice,
    t: frame.t, title: tip.title,
  }, role);
}

// Project one authorized walkthrough handle. Nothing from the roster, raw
// tracks, simulated paths, or identifiers belongs in the model conversation.
export function coachingDigest(report: Report, playerId: string, atSeconds?: number,
  frames: WalkthroughCoachFrame[] = report.frames) {
  const player = report.players.find(p => p.id === playerId);
  if (!player?.linked) return;
  const target = atSeconds === undefined ? undefined : atSeconds * 1000;
  const measured = report.standardPitch && player.tracked;
  const review = report.learning.find(r => r.playerId === playerId);
  const roles = measured ? report.roles.find(r => r.playerId === playerId) : undefined;
  const last = measured ? report.lastBack.find(r => r.playerId === playerId) : undefined;
  const stableRole = (t: number) => roles?.spans.find(s => s.t <= t && t < s.end && t <= report.durationMs)?.role;
  const roleAtRequestedSecond = target === undefined ? undefined : stableRole(target);

  function nearby(t: number, role = stableRole(t)) {
    if (target === undefined) return true;
    if (!(target >= 0 && target <= report.durationMs) || Math.abs(t - target) > 1000) return false;
    if (roleAtRequestedSecond && role && roleAtRequestedSecond !== role) return false;
    const between = (time: number) => Math.min(t, target) < time && time <= Math.max(t, target);
    return !report.events.some(e => between(e.t) && phaseBoundary.test(e.label)) &&
      !report.frames.some(f => f.cut && between(f.t));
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
  // Keep complete decisions and their qualifications together. Avoid sending
  // unrelated highlights when the user asked about a particular second.
  for (const note of notes) {
    const role = note.context?.role ?? (note.decision === "adapt" ? undefined : stableRole(note.t));
    const item = moment(note, role);
    if (moments.some(m => m.title === item.title && m.role === role)) continue;
    moments.push(item);
    if (!fits(summary)) moments.pop();
    if (moments.length >= (target === undefined ? 3 : 1)) break;
  }
  if (target !== undefined && roleAtRequestedSecond && !moments.length) {
    const item = inspectMoment(report, frames, player, target, roleAtRequestedSecond);
    if (item && nearby(item.elapsedSeconds * 1000, item.role)) {
      moments.push(item);
      if (!fits(summary)) moments.pop();
    }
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
      moments.push(moment({
        detail: tip.cue, evidence: clip.evidence, kind: "decision", options: [], playerId,
        recordedChoice: clip.choice, roleWorkup: clip.roleWorkup, t: clip.t, title: tip.title,
      }, role, clip));
      if (!fits(summary)) moments.pop();
    }
  }
  const relevant = (s: Report["sequences"][number]) =>
    measured && s.playerId === playerId && (target === undefined || (s.start <= target && target <= s.end));
  const attached = notes.find(n => n.sequence && relevant(n.sequence) &&
    moments.some(m => m.elapsedSeconds === seconds(n.t)))?.sequence;
  const play = attached ?? report.sequences.find(relevant);
  const sequence = play && {
    lesson: attached ? undefined : play.lesson,
    steps: play.steps.map(({ t, text }) => ({ elapsedSeconds: seconds(t), text })),
    title: play.title,
  };
  return { ...summary, sequence: sequence && fits({ ...summary, sequence }) ? sequence : undefined };
}
