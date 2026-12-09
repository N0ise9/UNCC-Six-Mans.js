import { type CoachEvent, type CoachFrame, type Side, type XY } from "./analyticsCoachIndex";

type Role = "taker" | "cheat" | "boost" | "unknown";
type Route = "corner" | "small";
type Kind = "recovery" | "clearance" | "boost" | "kickoff" | "shot";
type Clip = {
  kind: Kind;
  outcome: string;
  at: string;
  elapsedMs: number | null;
  clock: number | null;
  ot: boolean | null;
  seconds: number | null;
  trackedMs: number;
  description: string;
  path: XY[];
  ballPath: XY[];
};
type Clearance = {
  direction: "wall" | "middle";
  count: number;
  exited: number;
  tracked: number;
  returned: number;
  retained: number;
  opponent: number;
};
type Kickoff = {
  role: Role;
  count: number;
  ourNext: number;
  theirNext: number;
  ourShot: number;
  theirShot: number;
  endOwn: number;
  endMid: number;
  endAttack: number;
};
type BoostRoute = {
  route: Route;
  start: "wide" | "central";
  count: number;
  medianSeconds: number;
  seconds: number[];
  meanGain: number | null;
  gainSamples: number;
};
type Shot = { x: number; y: number; goal: boolean | null };
export type CoachGame = {
  at: string;
  arena: string | null;
  format: number | null;
  source: "live" | "replay" | "both";
  truncated: boolean;
  recovery: { opportunities: number; completed: number; seconds: number[] };
  boostRoutes: BoostRoute[];
  clearances: Clearance[];
  kickoffs: Kickoff[];
  shots: Shot[];
  shotsOmitted: number;
  unlocatedShots: number;
  review: Clip[];
};
const defensiveThird = -5120 / 3;
const sign = (side: Side) => (side === 0 ? 1 : -1);
const round = (n: number) => Math.round(n * 10) / 10;
const median = (ns: number[]) => {
  const sorted = [...ns].sort((a, b) => a - b),
    half = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[half] : (sorted[half] + sorted[half - 1]) / 2;
};
function pitch(xy: XY, side: Side): XY {
  const normalize = (v: number) => Math.round(1000 * Math.max(0, Math.min(1, v))) / 1000;
  return [normalize((1 - (sign(side) * xy[0]) / 4096) / 2), normalize((1 + (sign(side) * xy[1]) / 5120) / 2)];
}
function lower<T extends { at: number }>(items: T[], at: number) {
  let lo = 0,
    hi = items.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (items[mid].at < at) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}
function range<T extends { at: number }>(items: T[], from: number, to: number) {
  return items.slice(lower(items, from), lower(items, to + 1));
}
function near<T extends { at: number }>(items: T[], at: number, age: number): T | undefined {
  const i = lower(items, at),
    a = items[i - 1],
    b = items[i];
  const v = !a || (b && b.at - at < at - a.at) ? b : a;
  if (v && Math.abs(v.at - at) <= age) return v;
}
const stops = new Set(["CountdownBegin", "RoundStarted", "GoalScored", "MatchPaused", "MatchUnpaused", "end", "start"]);
type Frame = CoachFrame & { side: Side };
type Segment = { at: number; end: number; frames: Frame[] };
function segmentsOf(frames: CoachFrame[], events: CoachEvent[]) {
  const cuts = events.filter((e) => stops.has(e.kind) || e.event === "goal" || e.event === "kickoff");
  const segments: Segment[] = [];
  let current: Segment | undefined,
    i = 0;
  for (const f of frames) {
    while (i < cuts.length && cuts[i].at <= f.at) {
      current = undefined;
      i++;
    }
    if (f.barrier || f.side === undefined) {
      current = undefined;
      continue;
    }
    const last = current?.frames[current.frames.length - 1];
    if (
      !last ||
      last.side !== f.side ||
      last.segment !== f.segment ||
      last.arena !== f.arena ||
      f.at - last.at > (f.source === "replay" ? 800 : 1600) ||
      f.at <= last.at ||
      (last.car && f.car && Math.hypot(f.car[0] - last.car[0], f.car[1] - last.car[1]) > 350 + 2.8 * (f.at - last.at))
    )
      current = undefined;
    if (!current) {
      current = { at: f.at, end: f.at, frames: [] };
      segments.push(current);
    }
    current.frames.push(f as Frame);
    current.end = f.at;
  }
  return segments;
}
function segmentAt(segments: Segment[], at: number, leeway = 400) {
  const i = lower(segments, at + 1);
  const before = segments[i - 1],
    after = segments[i];
  if (before && at <= before.end + leeway && (!after || at - before.end <= after.at - at)) return before;
  if (after && after.at - at <= leeway) return after;
}
const roleOf = (role: string | undefined): Role =>
  role === "boost" || role === "taker" || role === "cheat" ? role : "unknown";
function chooseClips(clips: Clip[], counts: Map<string, number>): Clip[] {
  const chosen: Clip[] = [];
  for (const kind of ["recovery", "boost", "clearance", "kickoff", "shot"] as Kind[]) {
    const values = clips.filter((v) => v.kind === kind);
    if (kind === "recovery") {
      values.sort((a, b) => (b.seconds ?? 0) - (a.seconds ?? 0));
      chosen.push(...new Set([...values.slice(0, 2), ...values.slice(-1)]));
    } else {
      const primary = [...new Set(values.map((v) => v.outcome))].sort(
        (a, b) => (counts.get(kind + b) ?? 0) - (counts.get(kind + a) ?? 0)
      )[0];
      const main = values.filter((v) => v.outcome === primary),
        other = values.find((v) => v.outcome !== primary);
      chosen.push(...main.slice(0, other ? 2 : 3));
      if (other) chosen.push(other);
    }
  }
  return chosen;
}

export function analyzeCoachCapture(frames: CoachFrame[], events: CoachEvent[], startedAt: number | null): CoachGame {
  frames.sort((a, b) => a.at - b.at);
  events.sort((a, b) => a.at - b.at || a.seq - b.seq);
  const source =
    frames.some((f) => f.source === "replay") || events.some((e) => e.kind === "replayCoach") ? "replay" : "live";
  const timed = events.find((e) => e.kind === "replayCoach" && e.ms !== undefined);
  const replayAnchor = timed?.ms === undefined ? null : timed.at - timed.ms;
  const anchor = replayAnchor ?? startedAt ?? events.find((e) => e.kind === "start")?.at ?? null;
  const initial = anchor ?? Math.min(frames[0]?.at ?? Infinity, events[0]?.at ?? Infinity);
  const formats = new Map<number, number>();
  for (const f of frames) if (!f.barrier && f.format) formats.set(f.format, 1 + (formats.get(f.format) ?? 0));
  const ranked = [...formats].sort((a, b) => b[1] - a[1]);
  const game: CoachGame = {
    arena: frames.find((f) => !f.barrier && f.arena)?.arena ?? null,
    at: new Date(initial).toISOString(),
    boostRoutes: [],
    clearances: [],
    format: ranked[0] && ranked[0][1] > (ranked[1]?.[1] ?? 0) ? ranked[0][0] : null,
    kickoffs: [],
    recovery: { completed: 0, opportunities: 0, seconds: [] },
    review: [],
    shots: [],
    shotsOmitted: 0,
    source,
    truncated: false,
    unlocatedShots: 0,
  };
  const segments = segmentsOf(frames, events),
    clips: Clip[] = [];
  const clipCounts = new Map<string, number>();
  const markers = events.filter((e) => e.event === "clock"),
    pads = events.filter((e) => e.event === "pickup" || e.kind === "BoostPickup");
  function clip(
    kind: Kind,
    outcome: string,
    t: number,
    end: number,
    seg: Segment | undefined,
    description: string,
    seconds: number | null = null
  ) {
    const key = kind + outcome,
      seen = (clipCounts.get(key) ?? 0) + 1;
    clipCounts.set(key, seen);
    if (kind !== "recovery" && seen > 3) return;
    const points = seg ? range(seg.frames, t - 500, end) : [],
      owner: XY[] = [],
      ball: XY[] = [];
    const step = Math.max(1, Math.ceil((points.length - 1) / 11));
    for (let i = 0; i < points.length; i++) {
      if (i % step !== 0 && i !== points.length - 1) continue;
      const f = points[i];
      if (f.car) owner.push(pitch(f.car, f.side));
      if (f.ball) ball.push(pitch(f.ball, f.side));
    }
    const frame = seg && near(seg.frames, t, 1100);
    const closest = near(markers, t, 1100);
    const marker = closest && (!seg || (closest.at >= seg.at && closest.at <= seg.end)) ? closest : undefined;
    clips.push({
      at: new Date(t).toISOString(),
      ballPath: ball,
      clock: frame?.clock ?? marker?.clock ?? null,
      description,
      elapsedMs: anchor === null || t < anchor ? null : t - anchor,
      kind,
      ot: frame?.ot ?? marker?.ot ?? null,
      outcome,
      path: owner,
      seconds,
      trackedMs: Math.max(0, end - t),
    });
  }
  const routes = new Map<string, { route: Route; start: "wide" | "central"; times: number[]; gains: number[] }>();
  function boostAt(f: Frame) {
    return f.boost ?? near(markers, f.at, 900)?.boost;
  }
  // A transition begins after the ball travels at least 400 units into attack, then crosses midfield
  // toward our goal with the car still upfield. Two consecutive goal-side samples complete the recovery.
  for (const seg of segments) {
    let attackAt = -Infinity,
      start: Frame | undefined,
      goalSide: Frame | undefined,
      prev: Frame | undefined;
    for (const f of seg.frames) {
      if (!f.car || !f.ball) {
        start = goalSide = prev = undefined;
        attackAt = -Infinity;
        continue;
      }
      const dir = sign(f.side),
        y = f.ball[1] * dir,
        carY = f.car[1] * dir;
      if (y >= 400) {
        attackAt = f.at;
        start = goalSide = undefined;
      }
      if (!start && prev?.ball && f.at - attackAt < 8000 && y <= 0 && prev.ball[1] * dir > 0 && carY > 100) {
        start = f;
        goalSide = undefined;
        attackAt = -Infinity;
        game.recovery.opportunities++;
      }
      if (start && f.at - start.at > 20000) start = goalSide = undefined;
      if (start) {
        if (carY > y - 100) goalSide = undefined;
        else if (!goalSide) goalSide = f;
        else {
          const stop = goalSide,
            secs = round((stop.at - start.at) / 1000);
          game.recovery.seconds.push(secs);
          game.recovery.completed++;
          clip(
            "recovery",
            "goal-side",
            start.at,
            stop.at,
            seg,
            "Back between the ball and own goal along the length of the pitch.",
            secs
          );
          const during = range(pads, start.at, stop.at),
            corner = during.some(
              (p) =>
                p.xy &&
                Math.abs(p.xy[0]) >= 2700 &&
                p.xy[1] * dir <= -3500 &&
                (p.pad === "big" ||
                  (p.kind === "BoostPickup" &&
                    Math.abs(Math.abs(p.xy[0]) - 3072) < 120 &&
                    Math.abs(p.xy[1] * dir + 4096) < 120))
            );
          const route: Route | undefined = corner
            ? "corner"
            : during.length && during.every((p) => p.pad === "small")
              ? "small"
              : undefined;
          if (route) {
            const origin = Math.abs(start.car![0]) >= 2048 ? "wide" : "central",
              key = route + origin;
            const bucket = routes.get(key) ?? { gains: [], route, start: origin, times: [] };
            bucket.times.push(secs);
            const initialBoost = boostAt(start),
              finalBoost = boostAt(stop);
            if (initialBoost !== undefined && finalBoost !== undefined) bucket.gains.push(finalBoost - initialBoost);
            routes.set(key, bucket);
            clip(
              "boost",
              route,
              start.at,
              stop.at,
              seg,
              route === "corner"
                ? "Picked up a defensive corner pad during recovery."
                : "Only observed small pads during recovery.",
              secs
            );
          }
          start = goalSide = undefined;
        }
      }
      prev = f;
    }
  }
  for (const v of routes.values())
    game.boostRoutes.push({
      count: v.times.length,
      gainSamples: v.gains.length,
      meanGain: v.gains.length ? round(v.gains.reduce((a, b) => a + b, 0) / v.gains.length) : null,
      medianSeconds: median(v.times),
      route: v.route,
      seconds: v.times,
      start: v.start,
    });
  const touches = events.filter((e) => e.event === "touch" || e.kind === "BallHit");
  const kickoffStats = new Map<Role, Kickoff>(),
    clears = new Map<Clearance["direction"], Clearance>();
  for (const event of events) {
    const seg = segmentAt(segments, event.at),
      f = seg && near(seg.frames, event.at, 800),
      ownSide = f?.side;
    if (event.event === "kickoff" || event.stat === "FirstTouch") {
      const role = event.stat === "FirstTouch" ? "taker" : roleOf(event.role);
      const row = kickoffStats.get(role) ?? {
        count: 0,
        endAttack: 0,
        endMid: 0,
        endOwn: 0,
        ourNext: 0,
        ourShot: 0,
        role,
        theirNext: 0,
        theirShot: 0,
      };
      row.count++;
      const playerSide = ownSide ?? event.side;
      if (playerSide !== undefined && event.nextTeam !== undefined)
        row[playerSide === event.nextTeam ? "ourNext" : "theirNext"]++;
      if (playerSide !== undefined && event.nextShotTeam !== undefined)
        row[playerSide === event.nextShotTeam ? "ourShot" : "theirShot"]++;
      const end = seg && near(seg.frames, event.at + 5000, 350);
      if (end?.ball && seg && range(seg.frames, event.at, end.at).every((p) => !!p.ball)) {
        const y = end.ball[1] * sign(end.side);
        row[y < defensiveThird ? "endOwn" : y > -defensiveThird ? "endAttack" : "endMid"]++;
      }
      kickoffStats.set(role, row);
      const outcome =
        event.nextTeam === undefined || playerSide === undefined
          ? "unknown"
          : playerSide === event.nextTeam
            ? "ourNext"
            : "theirNext";
      clip(
        "kickoff",
        outcome,
        event.at,
        Math.max(event.at, Math.min(seg?.end ?? event.at, event.at + 8000)),
        seg,
        outcome === "unknown"
          ? "Kickoff contact recorded."
          : outcome === "ourNext"
            ? "Your team got the next touch."
            : "The other team got the next touch."
      );
    }
    if (ownSide === undefined || !seg) continue;
    if (event.event === "shot" || event.stat === "Shot") {
      // A live Shot message has no shot origin. Accept exactly one owner contact immediately before the credit.
      const prior = event.stat === "Shot" ? range(touches, Math.max(seg.at, event.at - 700), event.at) : [];
      const xy = event.xy ?? (prior.length === 1 ? prior[0].xy : undefined);
      if (xy) {
        const [x, y] = pitch(xy, ownSide),
          goal = event.scored ?? null;
        if (game.shots.length < 256) game.shots.push({ goal, x, y });
        else game.shotsOmitted++;
        clip(
          "shot",
          goal === true ? "goal" : goal === false ? "miss" : "unknown",
          event.at,
          Math.max(event.at, Math.min(seg.end, event.at + 2500)),
          seg,
          goal === true
            ? "This credited shot scored."
            : goal === false
              ? "This credited shot was stopped."
              : "The outcome of this credited shot is unknown."
        );
      }
    }
    if (
      (event.event !== "touch" && event.kind !== "BallHit") ||
      !event.xy ||
      event.xy[1] * sign(ownSide) > defensiveThird
    )
      continue;
    // Classify the lane the ball actually went into after the touch. Missing ball position gives no direction.
    const later = near(seg.frames, event.at + 1000, 350);
    if (!later?.ball || later.at <= event.at) continue;
    const direction = Math.abs(later.ball[0]) >= 2048 ? "wall" : "middle";
    const row = clears.get(direction) ?? {
      count: 0,
      direction,
      exited: 0,
      opponent: 0,
      retained: 0,
      returned: 0,
      tracked: 0,
    };
    row.count++;
    if (event.nextTeam !== undefined) row[event.nextTeam === ownSide ? "retained" : "opponent"]++;
    const follow = range(seg.frames, event.at, event.at + 5000);
    let left = false,
      returned = false,
      outcome = "unknown";
    const last = follow[follow.length - 1];
    const covered = last && last.at - event.at >= 4750 && follow.every((point) => !!point.ball);
    if (covered) {
      row.tracked++;
      for (const p of follow) {
        const ballY = p.ball![1] * sign(ownSide);
        if (ballY > defensiveThird + 80) left = true;
        if (left && ballY < defensiveThird - 80) returned = true;
      }
      if (left) row.exited++;
      if (returned) row.returned++;
      outcome = returned ? "returned" : left ? "exited" : "stayed";
    } else if (event.nextTeam !== undefined) outcome = event.nextTeam === ownSide ? "retained" : "opponent";
    clears.set(direction, row);
    clip(
      "clearance",
      outcome,
      event.at,
      Math.max(event.at, Math.min(seg.end, event.at + 5000)),
      seg,
      outcome === "returned"
        ? "The ball left your third and came back within five seconds."
        : outcome === "exited"
          ? "The ball left your defensive third."
          : outcome === "stayed"
            ? "The ball stayed in your defensive third."
            : "Defensive touch toward the " + (direction === "wall" ? "sidewall." : "middle.")
    );
  }
  game.kickoffs = [...kickoffStats.values()];
  game.clearances = [...clears.values()];
  game.review = chooseClips(clips, clipCounts);
  game.unlocatedShots =
    events.filter((e) => e.event === "shot" || e.stat === "Shot").length - game.shots.length - game.shotsOmitted;
  return game;
}
