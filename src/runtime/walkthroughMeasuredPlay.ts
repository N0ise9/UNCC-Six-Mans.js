import type {
  Point, WalkthroughCoachEvent, WalkthroughCoachFrame, WalkthroughCoachPlayer,
} from "./walkthroughCoaching";
import { contactDistance } from "./walkthroughPressure";
import { readSituation } from "./walkthroughSituation";
import type { TouchReview } from "./walkthroughTouches";

type Roster = ReadonlyMap<string, WalkthroughCoachPlayer>;
export const phaseBoundary = /goal|kickoff|demo|countdown|pause|respawn|round start|play resumed/i;
export const fieldPoint = (p: Point | null): p is Point =>
  !!p && Math.abs(p[0]) <= 4296 && Math.abs(p[1]) <= 5320 && p[2] !== null && p[2] >= -30 && p[2] <= 2150;

export function fullRoster(frame: WalkthroughCoachFrame, roster: Roster, size: number) {
  const ids = new Set<string>();
  const counts = [0, 0];
  for (const car of frame.cars) {
    const p = roster.get(car.id);
    if (!p || p.team === null || p.tracked === false || ids.has(car.id) || !fieldPoint(car.p)) return false;
    ids.add(car.id);
    counts[p.team]++;
  }
  return counts[0] === size && counts[1] === size;
}

// Only compare complete, distinct rosters from the same phase. A substitution
// or a jump in any car's track invalidates motion inferred across this step.
export function validStep(prior: WalkthroughCoachFrame, frame: WalkthroughCoachFrame, sampleMs: number) {
  const dt = frame.t - prior.t;
  return dt > 0 && dt <= Math.min(1100, sampleMs * 1.5) && !frame.cut && !prior.cut &&
    fieldPoint(frame.ball) && fieldPoint(prior.ball) &&
    contactDistance(frame.ball, prior.ball) <= 350 + dt * 6.2 &&
    frame.cars.length === prior.cars.length && frame.cars.every(car => {
      const prev = prior.cars.find(c => c.id === car.id);
      return prev && contactDistance(car.p, prev.p) <= 270 + dt * 2.65;
    });
}

// linked[i] describes the step from i-1 to i. A valid point can have no
// measured history, no follow-through, or neither, even inside a long game.
export function measuredPlay(frames: WalkthroughCoachFrame[], events: WalkthroughCoachEvent[], roster: Roster,
  size: number, sampleMs: number) {
  const stops = events.filter(e => phaseBoundary.test(e.label)).map(e => e.t).sort((a, b) => a - b);
  const valid = frames.map(f => fullRoster(f, roster, size));
  let stop = 0;
  const linked = frames.map((frame, i) => {
    const prior = frames[i - 1];
    if (!prior || !valid[i] || !valid[i - 1]) return false;
    while (stop < stops.length && stops[stop] <= prior.t) stop++;
    return (stop === stops.length || stops[stop] > frame.t) && validStep(prior, frame, sampleMs);
  });
  function at(i: number, id: string, side: 0 | 1, touches: TouchReview["touches"] = []) {
    const t = frames[i].t;
    let start = i, end = i;
    while (linked[start] && t - frames[start - 1].t <= 2200) start--;
    while (linked[end + 1] && frames[end + 1].t - t <= 2200) end++;
    const hits = touches.filter(h => h.t >= frames[start].t && h.t <= frames[end].t);
    return readSituation(frames.slice(start, end + 1), t, roster, id, side, size, hits);
  }
  return { at, linked, stops };
}
