import { isSide, type CoachEvent, type Side } from "./analyticsCoachIndex";

type Phase = { t: number; kind: "kickoff" | "goal"; team?: Side };

export function matchPhases(events: CoachEvent[], origin: number, replay: boolean): Phase[] {
  const phases: Phase[] = [];
  let scored = false;
  for (const e of events.sort((a, b) => a.at - b.at || a.seq - b.seq)) {
    const t = e.at - origin;
    if (replay) {
      if (e.event === "goal" && isSide(e.side)) phases.push({ kind: "goal", t, team: e.side });
      if (e.event === "kickoff") phases.push({ kind: "kickoff", t });
    } else if (e.kind === "RoundStarted") {
      phases.push({ kind: "kickoff", t });
      scored = false;
    } else if (e.kind === "GoalScored" && !scored && isSide(e.team)) {
      // The feed can repeat a goal with a different team during the cinematic.
      phases.push({ kind: "goal", t, team: e.team });
      scored = true;
    }
  }
  return phases;
}

// Both clocks already share a match identity and an approximate origin. Accept a
// constant offset only when distinct, unambiguous events independently support it.
export function liveClockOffset(replay: Phase[], live: Phase[]): number | null {
  const nearby = (a: Phase, b: Phase) => a.kind === b.kind && a.team === b.team && Math.abs(a.t - b.t) <= 30000;
  const offsets: { t: number; kind: Phase["kind"]; delta: number }[] = [];
  for (const actual of live) {
    const matches = replay.filter(expected => nearby(actual, expected));
    if (matches.length !== 1 || live.some(other => other !== actual && nearby(other, matches[0]))) continue;
    offsets.push({ delta: actual.t - matches[0].t, kind: actual.kind, t: actual.t });
  }
  if (offsets.length < 2 || offsets.at(-1)!.t - offsets[0].t < 5000) return null;
  // A replay kickoff is measured from the start of the decoded segment; a
  // live RoundStarted packet measures the whistle. Goals use the same instant.
  const goals = offsets.filter(a => a.kind === "goal");
  const deltas = (goals.length ? goals : offsets).map(a => a.delta).sort((a, b) => a - b);
  const mid = Math.floor(deltas.length / 2);
  const median = Math.round((deltas[mid] + deltas[Math.floor((deltas.length - 1) / 2)]) / 2);
  return offsets.every(a => Math.abs(a.delta - median) <= (a.kind === "goal" ? 1500 : 3500)) ? median : null;
}
