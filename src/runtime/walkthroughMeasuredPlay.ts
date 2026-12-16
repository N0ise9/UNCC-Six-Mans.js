import type {
  Point, WalkthroughCoachEvent, WalkthroughCoachFrame, WalkthroughCoachPlayer,
} from "./walkthroughCoaching";
import { contactDistance } from "./walkthroughPressure";
import { readBuildup } from "./walkthroughBuildup";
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
  // A valid track may still show a countdown, pause or frozen picture. Build
  // the active steps once for both the lookback and the consequence window.
  const ordered = events.filter(e => phaseBoundary.test(e.label)).sort((a, b) => a.t - b.t);
  const stops = ordered.map(e => e.t);
  let marker = 0, paused = false;
  const inactive = frames.map(frame => {
    while (marker < ordered.length && ordered[marker].t <= frame.t) {
      const { label } = ordered[marker++];
      if (/pause|countdown/i.test(label)) paused = true;
      if (/kickoff|round start|play resumed|unpause/i.test(label)) paused = false;
    }
    return paused;
  });
  const valid = frames.map((f, i) => !inactive[i] && fullRoster(f, roster, size));
  let stop = 0;
  const linked = frames.map((frame, i) => {
    const prior = frames[i - 1];
    if (!prior || !valid[i] || !valid[i - 1]) return false;
    while (stop < stops.length && stops[stop] <= prior.t) stop++;
    return (stop === stops.length || stops[stop] > frame.t) && validStep(prior, frame, sampleMs);
  });
  const playing = frames.map((frame, i) => {
    if (!linked[i]) return false;
    const prior = frames[i - 1], ball = frame.ball!;
    if (contactDistance(prior.ball!, ball) >= 20) return true;
    if (Math.hypot(ball[0], ball[1]) < 150 && ball[2]! < 130) return false;
    return frame.cars.some(car => contactDistance(car.p, prior.cars.find(c => c.id === car.id)!.p) >= 2);
  });
  const buildup = (i: number, id: string, side: 0 | 1) => readBuildup(frames, playing, roster, i, id, side);
  function at(i: number, id: string, side: 0 | 1, touches: TouchReview["touches"] = [], activeOnly = false) {
    const t = frames[i].t;
    const steps = activeOnly ? playing : linked;
    let start = i, end = i;
    while (steps[start] && t - frames[start - 1].t <= 2200) start--;
    while (steps[end + 1] && frames[end + 1].t - t <= 2200) end++;
    const hits = touches.filter(h => h.t >= frames[start].t && h.t <= frames[end].t);
    const scene = readSituation(frames.slice(start, end + 1), t, roster, id, side, size, hits);
    scene.buildup = buildup(i, id, side);
    if (scene.buildup?.evidence) {
      scene.evidence.before = [scene.buildup.evidence, scene.evidence.before].filter(Boolean).join(" ");
    }
    return scene;
  }
  return { at, buildup, inactive, linked, playing, stops };
}
