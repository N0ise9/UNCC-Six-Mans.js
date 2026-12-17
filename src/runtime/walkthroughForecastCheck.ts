import { predictBallFlight } from "./walkthroughBallFlight";
import type { Point, WalkthroughCoachEvent as Event, WalkthroughCoachFrame as Frame,
  WalkthroughCoachPlayer as Player } from "./walkthroughCoaching";
import { driver, estimatePosition, flat, onCourse } from "./walkthroughIntercept";
import { measuredPlay } from "./walkthroughMeasuredPlay";
import type { LiveRead } from "./walkthroughPlayForecast";
import { validRoleSize } from "./walkthroughRoles";
import type { TouchReview } from "./walkthroughTouches";

type Contact = { t: number; id?: string };

// A shot counter or approximate touch can interrupt the flight, but cannot
// identify the instant of contact. Collapse coincident reports across feeds.
function markers(events: Event[], touches: TouchReview[]) {
  const hits = new Map<number, Contact>();
  function add(t: number, id?: string) {
    if (!Number.isFinite(t)) return;
    const hit = hits.get(t);
    if (!hit) hits.set(t, { id, t });
    else if (hit.id !== id) hit.id = undefined;
  }
  for (const { playerId, touches: ledger } of touches)
    for (const hit of ledger) add(hit.t, hit.approximate ? undefined : playerId);
  for (const e of events)
    if (/^(touch|ball ?hit)$/i.test(e.label)) add(e.t, e.playerId);
  for (const e of events)
    if (/touch|shot|save/i.test(e.label) && !hits.has(e.t)) add(e.t);
  return [...hits.values()].sort((a, b) => a.t - b.t);
}

function firstAt(rows: { t: number }[], t: number, strict = false) {
  let lo = 0, hi = rows.length;
  while (lo < hi) {
    const i = (lo + hi) >>> 1;
    if (rows[i].t < t || strict && rows[i].t === t) lo = i + 1;
    else hi = i;
  }
  return lo;
}

const round = (x: number) => Math.round(x * 1000) / 1000;
function quantiles(values: number[]) {
  const sorted = values.slice().sort((a, b) => a - b), n = sorted.length, middle = Math.floor(n / 2);
  return {
    median: n ? round((sorted[middle] + sorted[Math.floor((n - 1) / 2)]) / 2) : null,
    p90: n ? round(sorted[Math.ceil(0.9 * n) - 1]) : null,
  };
}

const metres = (a: Point, b: Point) => Math.hypot(flat(a, b), a[2]! - b[2]!) / 100;

// The baseline knows the same velocity measurement or last displacement as
// the physics forecast. It has no gravity, spin, drag or bounce correction.
function linear(prior: Frame, now: Frame, dt: number): Point {
  let from = prior.t, p = prior.ball!;
  for (const r of now.ballLeadIn ?? []) {
    if (r.t > from && now.t - r.t >= 140 && now.t - r.t <= 500 && r.ball.every(Number.isFinite)) {
      from = r.t;
      p = r.ball;
    }
  }
  return now.ball!.map((x, i) => x! + dt * (now.ballVelocity ?
    now.ballVelocity[i] / 1000 : (x! - p[i]!) / (now.t - from))) as Point;
}

function motionCheck() {
  const errors: number[] = [], estimates: number[] = [];
  const commits = { falseNegative: 0, falsePositive: 0, trueNegative: 0, truePositive: 0 };
  let headingSamples = 0, continued = 0, adjustedSamples = 0, improved = 0;
  function observe(before: Frame, now: Frame, next: Frame, target: Point, roster: Map<string, Player>) {
    const t = next.t - now.t, dt = t / 1000;
    for (const car of now.cars) {
      if (!roster.get(car.id)?.linked) continue;
      const d = driver(car, before, now.t), end = next.cars.find(c => c.id === car.id);
      if (!d || !end) continue;
      const dx = end.p[0] - car.p[0], dy = end.p[1] - car.p[1], [vx, vy] = d.v;
      const { linear, adjusted, p } = estimatePosition(d, t);
      const baseline = flat(linear, end.p), projected = flat(p, end.p);
      errors.push(baseline / 100);
      estimates.push(projected / 100);
      if (adjusted) adjustedSamples++;
      if (projected < baseline) improved++;
      const speed = Math.hypot(vx, vy), distance = Math.hypot(dx, dy);
      if (speed >= 180 && distance >= 180 * dt) {
        headingSamples++;
        if (dx * vx + dy * vy >= speed * distance * Math.cos(Math.PI / 6)) continued++;
      }
      // Test the same horizontal reach corridor as onCourse. A car already
      // inside it has no approach to judge. Never infer a player's intent.
      const radius = 250 + dt * 190;
      if (flat(car.p, target) <= radius || target[2]! > 340 || car.p[2]! > 180) continue;
      const predicted = onCourse(d, { p: target, t }), reached = flat(end.p, target) <= radius;
      if (predicted) commits[reached ? "truePositive" : "falsePositive"]++;
      else commits[reached ? "falseNegative" : "trueNegative"]++;
    }
  }
  function result(horizonMs: number) {
    const { median, p90 } = quantiles(errors), projected = quantiles(estimates);
    return { adjustedSamples, commits, continued, headingSamples, horizonMs, improved, medianM: median, p90M: p90,
      projectedMedianM: projected.median, projectedP90M: projected.p90, samples: errors.length };
  }
  return { observe, result };
}

function contactCheck(reads: LiveRead[], roster: Map<string, Player>, frames: Frame[], hits: Contact[],
  continuous: (i: number, j: number) => boolean) {
  const excluded = { contested: 0, discontinuity: 0, duplicate: 0, unlabeled: 0, unobserved: 0 };
  const errors: number[] = [], leads: number[] = [], counted = new Set<number>();
  let correct = 0;
  // Evaluate the earliest eligible forecast, never the one closest to the
  // result. Break ties by viewer ID so the order of readers doesn't matter.
  const races = reads.flatMap(({ playerId, moments }) => moments.filter(m => m.forecast?.meet)
    .map(({ t, forecast }) => ({ forecast: forecast!, playerId, t })))
    .sort((a, b) => a.t - b.t || (a.playerId < b.playerId ? -1 : a.playerId === b.playerId ? 0 : 1));
  for (const { t, forecast, playerId } of races) {
    const meet = forecast.meet!, origin = firstAt(frames, t);
    if (meet.who === "contested") { excluded.contested++; continue; }
    const hit = hits[firstAt(hits, t, true)], limit = forecast.path.at(-1)?.t ?? 0;
    if (!hit || !(meet.t > 0 && meet.t <= limit) || hit.t - t > limit) { excluded.unobserved++; continue; }
    const viewer = roster.get(playerId), actor = hit.id ? roster.get(hit.id) : undefined;
    if (!viewer?.linked || viewer.tracked === false || viewer.team == null || actor?.team == null ||
      actor.tracked === false) {
      excluded.unlabeled++;
      continue;
    }
    const j = firstAt(frames, hit.t);
    if (j === frames.length || frames[origin]?.t !== t) { excluded.unobserved++; continue; }
    if (!continuous(origin, j) || !frames[origin].cars.some(c => c.id === actor.id) ||
      !frames[origin].cars.some(c => c.id === viewer.id)) {
      excluded.discontinuity++;
      continue;
    }
    if (counted.has(hit.t)) { excluded.duplicate++; continue; }
    counted.add(hit.t);
    const who = actor.id === viewer.id ? "you" : viewer.team === actor.team ? "teammate" : "opponent";
    if (meet.who === who) correct++;
    leads.push(hit.t - t);
    errors.push(Math.abs(meet.t - (hit.t - t)));
  }
  const { median, p90 } = quantiles(errors);
  return { correct, excluded, medianErrorMs: median, medianLeadMs: quantiles(leads).median,
    p90ErrorMs: p90, samples: errors.length };
}

// Offline scoring only. Supply original measured frames (never interpolated
// map samples). A ball-only stream uses empty car lists and a null team size.
export function checkForecasts(players: Player[], frames: Frame[], events: Event[], size: number | null,
  sampleMs: number, touches: TouchReview[], reads: LiveRead[]) {
  const roster = new Map(players.map(p => [p.id, p]));
  const ballOnly = size === null && frames.every(f => !f.cars.length);
  const valid = (validRoleSize(size) || ballOnly) && sampleMs > 0 && sampleMs <= 1000 &&
    players.length === roster.size && frames.every((f, i) =>
      Number.isSafeInteger(f.t) && (!i || f.t > frames[i - 1].t));
  const { playing } = measuredPlay(frames, events, roster, size ?? 0, sampleMs);
  const breaks: number[] = [];
  for (let i = 0; i < frames.length; i++) {
    const dt = i ? frames[i].t - frames[i - 1].t : 0;
    const ok = valid && playing[i] && metres(frames[i - 1].ball!, frames[i].ball!) <= 0.06 * dt + 0.25;
    breaks.push(ok ? breaks[i - 1] : i);
  }
  const continuous = (i: number, j: number) => i > 0 && j >= i && breaks[j] < i;
  const hits = markers(events, touches);
  const toleranceMs = valid ? Math.min(75, Math.floor(sampleMs / 2)) : 0;
  const results = [250, 500, 1000].map(horizonMs => {
    const excluded = { contact: 0, discontinuity: 0, noPrediction: 0, unobserved: 0 };
    const errors: number[] = [], baseline: number[] = [], leads: number[] = [];
    const withSpin: number[] = [], withoutSpin: number[] = [];
    let better = 0, exact = 0, maxOffsetMs = 0;
    const motion = motionCheck();
    for (let i = 1; i < frames.length; i++) {
      const before = frames[i - 1], now = frames[i];
      if (!continuous(i, i)) { excluded.discontinuity++; continue; }
      const target = now.t + horizonMs;
      let j = firstAt(frames, target);
      if (j === frames.length || target - frames[j - 1].t < frames[j].t - target) j--;
      const next = frames[j], offset = Math.abs(next.t - target), lead = next.t - now.t;
      if (offset > toleranceMs) { excluded.unobserved++; continue; }
      if (!continuous(i, j)) { excluded.discontinuity++; continue; }
      const k = firstAt(hits, now.t, true);
      if (hits[k]?.t <= next.t) { excluded.contact++; continue; }
      // Only the observation time selects the horizon. Neither the future
      // coordinates nor a future touch are passed into the simulator.
      const last = hits[k - 1];
      const recent = last && last.t > before.t ? [{ label: "Touch", t: last.t }] : [];
      const flight = predictBallFlight([before, now], recent, lead);
      const end = flight?.path.at(-1);
      if (!end || end.t !== lead) { excluded.noPrediction++; continue; }
      const error = metres(end.p, next.ball!), straight = metres(linear(before, now, lead), next.ball!);
      if (now.ballSpin) {
        const plain = predictBallFlight([before, { ...now, ballSpin: undefined }], recent, lead)?.path.at(-1);
        if (plain?.t === lead) {
          withSpin.push(error);
          withoutSpin.push(metres(plain.p, next.ball!));
        }
      }
      if (error < straight) better++;
      if (offset === 0) exact++;
      maxOffsetMs = Math.max(maxOffsetMs, offset);
      leads.push(lead);
      errors.push(error);
      baseline.push(straight);
      motion.observe(before, now, next, end.p, roster);
    }
    const gravity = quantiles(errors), line = quantiles(baseline);
    return { ball: { better, exact, excluded, horizonMs, linearMedianM: line.median, linearP90M: line.p90,
      maxOffsetMs: leads.length ? maxOffsetMs : null, medianLeadMs: quantiles(leads).median,
      medianM: gravity.median, p90M: gravity.p90, samples: errors.length, toleranceMs },
    motion: motion.result(horizonMs),
    spin: { estimatedM: quantiles(withoutSpin).median, horizonMs,
      measuredM: quantiles(withSpin).median, samples: withSpin.length } };
  });
  return {
    ball: results.map(r => r.ball),
    contacts: contactCheck(reads, roster, frames, hits, continuous),
    methodology: [
      "Each forecast starts with two active frames. The nearest recorded target within tolerance sets the actual lead.",
      "Ball errors use 3D metres against constant velocity on the same windows. Recorded contacts stop a window.",
      "Unrecorded touches can change the result. Overlapping observations are not independent trials.",
      "Car errors compare constant velocity and fading turn and acceleration on the same planar observations.",
      "Heading counts moving linked cars continuing within 30 degrees of their initial direction of travel.",
      "Commit counts measure entry into a projected ground-ball corridor. They do not identify intent.",
      "Race timing compares earliest possible reach with the next recorded named touch once per event.",
      "Contested races and uncertain contacts are unscored. These metrics cannot measure another system’s thinking.",
    ],
    motion: results.map(r => r.motion),
    spin: results.map(r => r.spin),
  };
}
