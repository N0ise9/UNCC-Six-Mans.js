import type { Point, WalkthroughCoachFrame as Frame } from "./walkthroughCoaching";
import { contactDistance } from "./walkthroughPressure";

type Car = Frame["cars"][number];
export type TeamRead = {
  title: string;
  cue: string;
  compare: string;
  advanced: string;
  recordedChoice: string;
  evidence: { before: string; at: string; after: string };
};

const get = (frame: Frame, id: string) => frame.cars.find(c => c.id === id)!;
const metres = (value: number) => Math.round(value / 100);
const grounded = (car: Car) => car.p[2] !== null && car.p[2] < 240;
const gap = (car: Car, ball: Point) => contactDistance(car.p, ball);
const seconds = (ms: number) => Number((ms / 1000).toFixed(2));

// Only called on complete, continuous lineups. Establish what the teammate
// had already started doing at the decision, then check the follow-through.
// A ball arriving at a stationary car is not evidence of a teammate pushing.
export function readTeamPlay(before: Frame, now: Frame, after: Frame, me: Car, team: Car[],
  opponents: Car[], sign: number, touched: boolean): TeamRead | undefined {
  const b = before.ball!, ball = now.ball!, next = after.ball!;
  if (!team.length || !grounded(me) || ball[2]! > 370 || next[2]! > 540 ||
      sign * ball[1] < -3550 || Math.abs(ball[0]) > 3850) return;
  const prior = get(before, me.id), later = get(after, me.id);
  const mine = gap(me, ball);
  const enemy = Math.min(...opponents.map(c => gap(c, ball)));
  const nextEnemy = Math.min(...opponents.map(c => gap(get(after, c.id), next)));
  const elapsed = seconds(after.t - now.t);
  const partner = team.length === 1 ? "Your partner" : "A teammate";
  const depth = (p: Point) => sign * p[1];
  const behind = (car: Car, p: Point, line = 650) =>
    grounded(car) && depth(p) - depth(car.p) >= line && Math.abs(car.p[0]) < 2450;
  const distanceNow = `You were ${metres(mine)} m from the ball. The nearest opponent was ${metres(enemy)} m away.`;

  for (const mate of team) {
    const start = get(before, mate.id), end = get(after, mate.id);
    if (!grounded(start) || !grounded(mate) || !grounded(end)) continue;
    const was = gap(start, b), current = gap(mate, ball), then = gap(end, next);
    const push = depth(mate.p) - depth(start.p);
    const continued = depth(end.p) - depth(mate.p);
    const toward = gap(start, ball) - current;
    const others = team.filter(c => c !== mate);
    const covered = others.some(c => behind(c, ball) || behind(get(after, c.id), next));
    const pursuing = toward > 300 && current < was - 250 &&
      (mate.v ? sign * mate.v[1] > 160 : continued > 180);
    const threat = Math.min(enemy, nextEnemy) < 1350;

    // The only deeper player has started joining the same challenge.
    // Require both a live opponent and a real loss of cover. A staggered
    // support run, a cross-field passing option or a third car holding back
    // does not create this responsibility for the player on the ball.
    if (pursuing && threat && !covered && push > 450 && continued > 100 &&
        behind(start, b, 1000) && depth(prior.p) > depth(start.p) + 600 &&
        mine < 1650 && current < 1750 && then < 900 &&
        depth(next) - depth(end.p) < 520 && Math.abs(mate.p[0] - me.p[0]) < 1450 &&
        !others.some(c => depth(c.p) < depth(ball) - 650 || depth(get(after, c.id).p) < depth(next) - 650)) {
      const firstAccess = (touched || mine < 500 && mine + 300 < enemy) && current > mine + 350;
      const recovered = behind(later, next) && gap(later, next) > then + 400;
      const joined = !recovered && gap(later, next) < 750 && then < 750;
      const advanced = me.boost != null && me.boost < 15
        ? "Take the small pads on your way back. A turn toward the corner boost would leave the middle open."
        : "Turn outside your teammate's path. Keep the opponent and the direct route to goal in view.";
      const cue = firstAccess
        ? `${partner} could have held behind you while you had the first play. Their push left no other cover.`
        : `${partner} pushed up from behind you. If you both go, a single touch can beat the whole team.`;
      return {
        advanced,
        compare: firstAccess
          ? "Play the ball away from the middle. Once your teammate takes over, turn back behind them."
          : recovered
            ? "Keep that separation. Let your teammate challenge and be ready for the ball that gets past them."
            : "Let your teammate take the challenge. Turn toward your goal and cover the next touch.",
        cue,
        evidence: {
          after: `${elapsed} s later, that teammate was ${metres(then)} m from the ball.`,
          at: `${partner} had moved ${metres(push)} m upfield toward the play. ${distanceNow}`,
          before: `${partner} was ${metres(depth(b) - depth(start.p))} m behind the ball, covering the middle.`,
        },
        recordedChoice: recovered ? "You were behind the ball as your teammate moved in."
          : joined ? "Both of you ended up within 8 m of the ball."
            : `You were ${metres(gap(later, next))} m from the ball at the next observation.`,
        title: recovered ? "Good adjustment when cover moved up" : "Who covers when your teammate goes?",
      };
    }

    // Another player already has the challenge. Two approaches can be
    // sensible when covering different exits, so require converging paths.
    const paired = contactDistance(later.p, end.p) < 660 && gap(later, next) < 720 && then < 650;
    if (!touched && threat && pursuing && paired && current + 400 < mine && current < 950 &&
        gap(prior, ball) - mine > 300 && mine < 2000 && gap(prior, b) > mine &&
        contactDistance(me.p, mate.p) > 850 && depth(ball) - depth(me.p) > 300) {
      return {
        advanced: "Match the challenge from a different angle so one block cannot take both cars out of the play.",
        compare: covered ? "Wait to the side of the challenge and play the rebound."
          : "Stay between the ball and your goal. Move in when the ball breaks free.",
        cue: `${partner} was closer and already driving at the ball. Following into the same space limits your exits.`,
        evidence: {
          after: `${elapsed} s later, the two cars were ${metres(contactDistance(later.p, end.p))} m apart.`,
          at: `${partner} was ${metres(current)} m from the ball. You were ${metres(mine)} m away.`,
          before: `You were ${metres(contactDistance(prior.p, start.p))} m apart before both cars moved in.`,
        },
        recordedChoice: "Both cars finished close to the same challenge.",
        title: "Leave room for the next touch",
      };
    }

    // A teammate peeling away is not yet cover. Wait for the actual handoff
    // before encouraging the next player to apply pressure.
    if (touched || !threat || was > 800 || gap(prior, b) < was + 550 ||
        push > -500 || current < was + 350 || !behind(me, ball, 350) || mine > 2300 || mine < 700 ||
        enemy > 1500 || others.some(c => gap(c, ball) < mine + 350) ||
        !behind(end, next, 850) || depth(end.p) > depth(later.p) - 350 ||
        depth(end.p) > depth(start.p) - 850 || depth(next) - depth(ball) > 500) continue;
    const ready = behind(mate, ball) && depth(me.p) - depth(mate.p) > 350;
    return {
      advanced: "Approach from the middle to force play wide. If the opponent keeps it close, stay on your wheels.",
      compare: ready ? "Close the gap while your teammate covers. Challenge when the ball gets away from the opponent."
        : "Delay the opponent until your teammate is behind you. Then move up to narrow the angle.",
      cue: ready ? `${partner} rotated behind you. That gives you room to pressure the ball.`
        : `${partner} started rotating out. Turning back takes time, so check where they are before committing.`,
      evidence: {
        after: `${elapsed} s later, that teammate was ${metres(depth(later.p) - depth(end.p))} m deeper than you.`,
        at: distanceNow,
        before: `${partner} was ${metres(was)} m from the ball before turning back.`,
      },
      recordedChoice: `Your distance to the ball changed from ${metres(mine)} m to ${metres(gap(later, next))} m.`,
      title: "Time the handoff",
    };
  }
}
