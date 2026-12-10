import type { CoachEvent, CoachFrame } from "./analyticsCoachIndex";

type Minute = { observations: { frames: Record<string, CoachFrame>; events: Record<string, CoachEvent> } };
const replayLimitMs = 6 * 60 * 60 * 1000;

function activeStarts(times: number[]) {
  // Both readers resume on the first active tick after kickoff or a goal replay.
  // A gap longer than two clock updates distinguishes that restart from normal sampling.
  return times.filter((t, i) => i === 0 || t - times[i - 1] > 2500);
}

function matchesPickupTicks(frames: CoachFrame[], pickups: CoachEvent[], offset: number) {
  // An uninterrupted game offers only one restart. Independently confirm the
  // owner's position on the exact tick of three pickups at different pads.
  const byTime = new Map(frames.map((f) => [f.at - offset, f]));
  const pads = new Set<string>();
  for (const e of pickups) {
    if (!e.xy || (e.pad !== "big" && e.pad !== "small")) continue;
    const f = byTime.get(e.at) ?? byTime.get(e.at - 1) ?? byTime.get(e.at + 1)
      ?? byTime.get(e.at - 2) ?? byTime.get(e.at + 2);
    if (!f?.car) continue;
    // The companion identifies the pickup using a radius of 200 or 250 field units.
    if (f.side !== e.side || Math.hypot(f.car[0] - e.xy[0], f.car[1] - e.xy[1]) > (e.pad === "big" ? 250 : 200) + 1)
      return false;
    pads.add(e.xy.join(","));
  }
  return pads.size >= 3;
}

/** Some archives combine engine-timed positions from an older reader with elapsed-time coaching. */
export function replayPositionOffset(minutes: Minute[], start: number, duration: number): number {
  if (!Number.isFinite(start) || !(duration > 0 && duration <= replayLimitMs)) return 0;
  const frames: CoachFrame[] = [], clocks: number[] = [], pickups: CoachEvent[] = [];
  for (const { observations } of minutes) {
    for (const f of Object.values(observations.frames)) {
      if (f.source === "replay") frames.push(f);
    }
    for (const e of Object.values(observations.events)) {
      if (e.kind !== "replayCoach" || (e.event !== "clock" && e.event !== "pickup")) continue;
      if (e.ms === undefined || e.ms < 0 || e.ms > duration || e.at !== start + e.ms) return 0;
      if (e.event === "pickup") pickups.push(e);
      else clocks.push(e.at);
    }
    // These are also the companion encoder limits for a single replay.
    if (frames.length > 20000 || clocks.length + pickups.length > 16000) return 0;
  }
  if (frames.length < 2 || clocks.length < 2) return 0;
  frames.sort((a, b) => a.at - b.at);
  clocks.sort((a, b) => a - b);
  const offset = frames[0].at - clocks[0];
  if (frames[0].seq !== 0 || offset <= 2 || offset > replayLimitMs) return 0;
  // Overlapping generations or an incomplete first position block cannot establish one shift.
  if (frames.some((f, i) => i > 0 && f.seq <= frames[i - 1].seq)) return 0;
  if (frames[frames.length - 1].at - offset > start + duration + 2) return 0;
  const frameStarts = activeStarts(frames.map((f) => f.at)), clockStarts = activeStarts(clocks);
  if (frameStarts.length !== clockStarts.length) return 0;
  if (frameStarts.length === 1) return matchesPickupTicks(frames, pickups, offset) ? offset : 0;
  // Require the same offset at every restart. Float-to-millisecond conversion in
  // the two reader versions can round either timestamp to an adjacent millisecond.
  return frameStarts.every((t, i) => Math.abs(t - clockStarts[i] - offset) <= 2) ? offset : 0;
}
