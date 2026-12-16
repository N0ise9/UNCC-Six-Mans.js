import type { Point, WalkthroughCoachFrame as Frame } from "./walkthroughCoaching";
import { contactDistance } from "./walkthroughPressure";

type Car = Frame["cars"][number];
export type TeamRead = {
  title: string;
  cue: string;
  compare: string;
  advanced: string;
  recordedChoice?: string;
  evidence: { before: string; at: string; after?: string };
};

const get = (frame: Frame, id: string) => frame.cars.find(c => c.id === id)!;
const metres = (value: number) => Math.round(value / 100);
const grounded = (car: Car) => car.p[2] !== null && car.p[2] < 240;
const gap = (car: Car, ball: Point) => contactDistance(car.p, ball);
const seconds = (ms: number) => Number((ms / 1000).toFixed(2));

// At the observed velocity, would this car enter the same challenge lane
// within a second? Treat it as a risk, never as the car's actual next move.
function projectedGap(car: Car, prior: Car, ball: Point, was: Point, dt: number) {
  const dx = car.p[0] - ball[0], dy = car.p[1] - ball[1];
  const vx = (car.v?.[0] ?? (car.p[0] - prior.p[0]) / dt) - (ball[0] - was[0]) / dt;
  const vy = (car.v?.[1] ?? (car.p[1] - prior.p[1]) / dt) - (ball[1] - was[1]) / dt;
  const t = Math.max(0, Math.min(1, -(dx * vx + dy * vy) / Math.max(1, vx * vx + vy * vy)));
  return Math.hypot(dx + vx * t, dy + vy * t);
}

// Only called on complete, continuous lineups. A teammate can start joining a
// challenge and turn out later. Give the same conditional advice in both cases.
export function readTeamPlay(before: Frame, now: Frame, after: Frame | undefined, me: Car, team: Car[],
  opponents: Car[], sign: number, touched: boolean): TeamRead | undefined {
  const b = before.ball!, ball = now.ball!;
  if (!team.length || !grounded(me) || ball[2] == null || ball[2] > 370 ||
      sign * ball[1] < -3550 || Math.abs(ball[0]) > 3850) return;
  const dt = (now.t - before.t) / 1000;
  const prior = get(before, me.id);
  const mine = gap(me, ball);
  const enemy = Math.min(...opponents.map(c => gap(c, ball)));
  const partner = team.length === 1 ? "Your partner" : "A teammate";
  const depth = (p: Point) => sign * p[1];
  const behind = (car: Car, p: Point, line = 650) =>
    grounded(car) && depth(p) - depth(car.p) >= line && Math.abs(car.p[0]) < 2450;
  const distanceNow = `You were ${metres(mine)} m from the ball. The nearest opponent was ${metres(enemy)} m away.`;

  for (const mate of team) {
    const start = get(before, mate.id);
    if (!grounded(start) || !grounded(mate)) continue;
    const was = gap(start, b), current = gap(mate, ball);
    const push = depth(mate.p) - depth(start.p);
    const toward = gap(start, ball) - current;
    const others = team.filter(c => c !== mate);
    const covered = others.some(c => behind(c, ball));
    const speed = mate.v ? sign * mate.v[1] : push / dt;
    const pursuing = toward > 300 && current < was - 250 && speed > 160 &&
      projectedGap(mate, start, ball, b, dt) < 850;
    const threat = enemy < 1350;
    // These observations only describe what happened after the decision.
    const observed = followThrough(after, now.t, me, mate, depth, behind);

    if (pursuing && threat && !covered && push > 450 &&
        behind(start, b, 1000) && depth(prior.p) > depth(start.p) + 600 &&
        mine < 1650 && current < 1750 && Math.abs(mate.p[0] - me.p[0]) < 1450 &&
        !others.some(c => depth(c.p) < depth(ball) - 650)) {
      const firstAccess = (touched || mine < 500 && mine + 300 < enemy) && current > mine + 350;
      const advanced = me.boost != null && me.boost < 15
        ? "Take the small pads on your way back. A turn toward the corner boost would leave the middle open."
        : "Turn outside your teammate's path. Keep the opponent and the direct route to goal in view.";
      const cue = firstAccess
        ? `${partner} could have held behind you while you had the first play. If they keep going, cover may open up.`
        : `${partner} pushed up from behind you. If you both go, a single touch can beat the whole team.`;
      return {
        advanced,
        compare: firstAccess
          ? "Play the ball away from the middle. Once your teammate takes over, turn back behind them."
          : "If your teammate keeps coming, let them challenge. Turn toward your goal and cover the next touch.",
        cue,
        evidence: {
          after: observed?.mateGap,
          at: `${partner} had moved ${metres(push)} m upfield toward the play. ${distanceNow}`,
          before: `${partner} was ${metres(depth(b) - depth(start.p))} m behind the ball, covering the middle.`,
        },
        recordedChoice: observed?.response,
        title: "Who covers when your teammate goes?",
      };
    }

    // A separate rebound lane does not carry the same risk as two cars
    // already headed for the same challenge.
    if (!touched && threat && pursuing && current + 400 < mine && current < 950 &&
        gap(prior, ball) - mine > 300 && mine < 2000 && gap(prior, b) > mine &&
        contactDistance(me.p, mate.p) > 850 && depth(ball) - depth(me.p) > 300 &&
        projectedGap(me, prior, ball, b, dt) < 850 && projectedGap(mate, start, ball, b, dt) < 600) {
      return {
        advanced: "Match the challenge from a different angle so one block cannot take both cars out of the play.",
        compare: covered ? "Wait to the side of the challenge and play the rebound."
          : "Stay between the ball and your goal. Move in when the ball breaks free.",
        cue: `${partner} was closer and already driving at the ball. Following into the same space limits your exits.`,
        evidence: {
          after: observed?.separation,
          at: `${partner} was ${metres(current)} m from the ball. You were ${metres(mine)} m away.`,
          before: `You were ${metres(contactDistance(prior.p, start.p))} m apart before both cars moved in.`,
        },
        recordedChoice: observed?.paired ? "Both cars finished close to the same challenge." : observed?.response,
        title: "Leave room for the next touch",
      };
    }

    // A teammate peeling away is not yet cover. Wait for the actual handoff
    // before encouraging the next player to apply pressure.
    if (touched || !threat || was > 800 || gap(prior, b) < was + 550 ||
        push > -500 || speed > -160 || current < was + 350 || !behind(me, ball, 350) ||
        mine > 2300 || mine < 700 || others.some(c => gap(c, ball) < mine + 350)) continue;
    const ready = behind(mate, ball) && depth(me.p) - depth(mate.p) > 350;
    return {
      advanced: "Approach from the middle to force play wide. If the opponent keeps it close, stay on your wheels.",
      compare: ready ? "Close the gap while your teammate covers. Challenge when the ball gets away from the opponent."
        : "Delay the opponent until your teammate is behind you. Then move up to narrow the angle.",
      cue: ready ? `${partner} rotated behind you. That gives you room to pressure the ball.`
        : `${partner} started rotating out. Turning back takes time, so check where they are before committing.`,
      evidence: {
        after: observed?.handoff,
        at: distanceNow,
        before: `${partner} was ${metres(was)} m from the ball before turning back.`,
      },
      recordedChoice: observed?.mine,
      title: "Time the handoff",
    };
  }
}

function followThrough(after: Frame | undefined, t: number, me: Car, mate: Car, depth: (p: Point) => number,
  behind: (car: Car, p: Point) => boolean) {
  const ball = after?.ball;
  if (!after || !ball || after.t - t < 450) return;
  const later = after.cars.find(c => c.id === me.id), end = after.cars.find(c => c.id === mate.id);
  if (!later || !end) return;
  const elapsed = seconds(after.t - t);
  const myGap = gap(later, ball), then = gap(end, ball);
  const distance = contactDistance(later.p, end.p);
  const deeper = depth(later.p) - depth(end.p);
  const mine = `You were ${metres(myGap)} m from the ball at the next observation.`;
  return {
    handoff: `${elapsed} s later, that teammate was ${metres(Math.abs(deeper))} m ` +
      (deeper > 0 ? "deeper than you." : "farther upfield than you."),
    mateGap: `${elapsed} s later, that teammate was ${metres(then)} m from the ball.`,
    mine,
    paired: distance < 660 && myGap < 720 && then < 650,
    response: behind(later, ball) && myGap > then + 400
      ? "You were behind the ball as your teammate moved in."
      : myGap < 750 && then < 750 ? "Both of you ended up within 8 m of the ball." : mine,
    separation: `${elapsed} s later, the two cars were ${metres(distance)} m apart.`,
  };
}
