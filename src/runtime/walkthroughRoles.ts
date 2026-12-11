import type {
  Point, WalkthroughCoachEvent, WalkthroughCoachFrame, WalkthroughCoachPlayer,
} from "./walkthroughCoaching";
import { holdForNextTouch, outletLaneOpen, readPressure } from "./walkthroughPressure";

export type ReplayRole = "first" | "support" | "last" | "solo";
type Roster = ReadonlyMap<string, WalkthroughCoachPlayer>;
type Sample = { t: number; role: ReplayRole };
type Rotation = Sample & { from: ReplayRole; settleMs: number };
type RoleSpan = Sample & { end: number };
const distance = (a: Point, b: Point) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const home = (side: 0 | 1): Point => [0, side === 0 ? -5120 : 5120, 0];

export function reviewContext(frame: WalkthroughCoachFrame, roster: Roster, id: string, side: 0 | 1,
  teamSize: number | null): { role?: ReplayRole; zone: string } | undefined {
  if (!frame.ball) return undefined;
  const ball = frame.ball;
  const depth = (side === 0 ? 1 : -1) * ball[1];
  const zone = depth < -1000 ? "defensive end" : depth > 1000 ? "attacking end" : "midfield";
  const team = frame.cars.filter(car => roster.get(car.id)?.team === side);
  const me = team.find(car => car.id === id);
  if (!teamSize || !me || team.length !== teamSize || new Set(team.map(car => car.id)).size !== teamSize) {
    return { zone };
  }
  if (teamSize === 1) return { role: "solo", zone };
  const goal = home(side);
  const others = team.filter(car => car.id !== id);
  const first = others.every(car => distance(car.p, ball) - distance(me.p, ball) > 500);
  const covered = others.some(car => distance(me.p, goal) - distance(car.p, goal) > 650);
  const deepest = others.every(car => distance(car.p, goal) - distance(me.p, goal) > 650);
  const ahead = others.some(car => distance(me.p, ball) - distance(car.p, ball) > 500);
  const role = first && !deepest ? "first" : deepest && !first ? "last" : ahead && covered ? "support" : undefined;
  return { role, zone };
}

// A new role must persist over several continuous samples. Never bridge a cut, goal,
// kickoff, or missing frame. Transition time is from the last clear old role to the
// first clear new role, not a measurement of when the player chose to rotate.
export function reviewRotations(players: WalkthroughCoachPlayer[], frames: WalkthroughCoachFrame[],
  events: WalkthroughCoachEvent[], size: number | null, sampleMs: number) {
  if (!size || size < 2 || sampleMs <= 0) return [];
  const roster = new Map(players.map(player => [player.id, player]));
  const breaks = events.filter(e => /goal|kickoff|demo|countdown|pause|respawn|round start|play resumed/i.test(e.label))
    .map(e => e.t).sort((a, b) => a - b);
  return players.filter(p => p.linked && p.team !== null).map(player => {
    const spans: RoleSpan[] = [], rotations: Rotation[] = [];
    let previous: Sample | undefined, pending: Sample | undefined, lastTime: number | undefined;
    let active: RoleSpan | undefined, stop = 0;
    const dwell = Math.max(sampleMs * 2, 700);
    for (const frame of frames) {
      let reset = frame.cut || lastTime === undefined || frame.t - lastTime > sampleMs * 1.6;
      while (stop < breaks.length && breaks[stop] <= frame.t) {
        if (lastTime === undefined || breaks[stop] >= lastTime) reset = true;
        stop++;
      }
      lastTime = frame.t;
      if (reset) { previous = undefined; pending = undefined; active = undefined; }
      if (frame.cut || !frame.ball || !frame.cars.some(car => car.id === player.id)) {
        previous = undefined;
        pending = undefined;
        active = undefined;
        continue;
      }
      const teamCount = new Set(frame.cars.filter(car => roster.get(car.id)?.team === player.team)
        .map(car => car.id)).size;
      if (teamCount !== size) { previous = undefined; pending = undefined; active = undefined; continue; }
      const role = reviewContext(frame, roster, player.id, player.team!, size)?.role;
      if (!role) { pending = undefined; active = undefined; continue; }
      if (active?.role === role) {
        active.end = frame.t + sampleMs;
        previous = { role, t: frame.t };
        continue;
      }
      if (active) active.end = Math.min(active.end, frame.t);
      active = undefined;
      if (pending?.role !== role) pending = { role, t: frame.t };
      if (frame.t - pending.t < dwell) continue;
      if (previous && previous.role !== role && pending.t - previous.t <= 3000) {
        rotations.push({ from: previous.role, role, settleMs: pending.t - previous.t, t: pending.t });
      }
      active = { end: frame.t + sampleMs, role, t: pending.t };
      spans.push(active);
      previous = { role, t: frame.t };
    }
    return { playerId: player.id, rotations, spans };
  });
}

export type RoleTip = { title: string; cue: string; compare: string; guide?: ReturnType<typeof holdForNextTouch> };
export type RoleWorkup = Partial<Record<ReplayRole, RoleTip>>;
const onGround = (p: Point) => p[2] !== null && p[2] < 220;

// Evaluate the same recorded geometry for each perspective so changing the role
// changes the analysis, not the coordinates or the feasibility checks.
export function explainRoles(frame: WalkthroughCoachFrame, roster: Roster, id: string, side: 0 | 1,
  size: number | null): RoleWorkup | undefined {
  const ball = frame.ball;
  const me = frame.cars.find(car => car.id === id);
  if (!size || size < 2 || !ball || !me) return undefined;
  const team = frame.cars.filter(car => roster.get(car.id)?.team === side && car.id !== id);
  const enemy = frame.cars.filter(car => roster.get(car.id)?.team === 1 - side);
  if (team.length !== size - 1 || enemy.length !== size) return undefined;
  const goal = home(side), target = home(side === 0 ? 1 : 0);
  const myBall = distance(me.p, ball), myHome = distance(me.p, goal);
  const support = team.some(car =>
    distance(car.p, ball) >= 420 && distance(car.p, ball) < 2300 && Math.abs(car.p[0] - ball[0]) > 400);
  const cover = team.some(car => distance(car.p, goal) < myHome - 700);
  const teammateNear = team.some(car => distance(car.p, ball) < myBall - 500);
  const attacking = side === 0 ? ball[1] > 1100 : ball[1] < -1100;
  const shotTarget: Point = [0,target[1]*0.93,20];
  const shot = attacking && myBall < 480 && onGround(ball) && onGround(me.p) &&
    distance(ball, target) < 4100 && outletLaneOpen(ball,shotTarget,enemy);
  const nearEnemy = Math.min(...enemy.map(car => distance(car.p, ball)));
  const nearTeammate = Math.min(...team.map(car => distance(car.p, ball)));
  const enemyOnBall = onGround(ball) && nearEnemy < 430 && nearEnemy + 360 < Math.min(myBall, nearTeammate);
  const teammateOnBall = onGround(ball) && nearTeammate < 430 && nearTeammate + 350 < Math.min(myBall, nearEnemy);
  const closeControl = onGround(ball) && myBall < 430 && myBall + 300 < nearEnemy;
  const highBall = ball[2] !== null && ball[2] > 480;
  const loose = Math.min(myBall, nearEnemy, nearTeammate) > 550 && onGround(ball);
  const pressure = readPressure(frame,roster,id,side,size);
  const contested = pressure?.contested===true;
  const openOutlet = pressure?.room===true && outletLaneOpen(ball,me.p,enemy);
  const layout = holdForNextTouch(frame,id,side);
  const first: RoleTip = shot && nearEnemy>900 ? {
    compare: "Compare shooting now with carrying into traffic. A shot can force a response, not a goal.",
    cue: support && cover ? "The ball is close, the lane looks open, and teammates can follow and cover."
      : "The ball is close and the shot lane looks open, but follow-up and cover are not both clear.",
    guide: { label:"Open shot lane", p:shotTarget },
    title: "Shoot now or keep possession?",
  } : enemyOnBall ? {
    compare: cover ? "Challenge if reachable, or steer the carrier wide for the next defender."
      : "Shadow or fake the challenge if diving would leave no help behind you.",
    cue: "An opponent is closest. Your approach can deny a lane without winning the ball.",
    title: "Pressure the carrier or contain?",
  } : highBall ? {
    compare: "Check aerial reach first. If you cannot get there, cover the landing or next touch.",
    cue: "The ball is high. Position alone does not prove you can win an aerial.",
    title: "Challenge in the air or play the landing?",
  } : closeControl ? {
    compare: support && team.some(car=>outletLaneOpen(ball,car.p,enemy) && distance(car.p,ball)<2300)
      ? "Compare carrying with the visible outlet. Confirm the defender cannot intercept first."
      : "Protect the ball or clear it if pressured. A blind pass can give possession back.",
    cue: "You are visibly closest to the grounded ball, but the direct shot lane was not confirmed.",
    title: "Carry, pass, or clear?",
  } : contested ? {
    compare: "Give your teammate room to finish the contest. Take over only when their approach clears.",
    cue: "A teammate and opponent are both in immediate range of the ball.",
    guide: holdForNextTouch(frame,id,side),
    title: "Wait for the contest to resolve?",
  } : teammateOnBall ? {
    compare: openOutlet ? "Show an open outlet without crossing in front of your teammate."
      : "Wait for the first player to peel off; a receive lane has not been established.",
    cue: "A teammate is closer to the ball even if you see yourself as the first player here.",
    title: "Hand off or take over?",
  } : loose ? {
    compare: cover ? "Compare a direct claim with keeping the touch away from traffic so a teammate can follow."
      : "Claim it only if you can arrive first; otherwise contain and protect the exit.",
    cue: "No car is close enough to treat the ball as controlled in this sample.",
    title: "Claim the loose ball or hold?",
  } : {
    compare: cover ? "Compare a reachable challenge with containing the play until the next touch."
      : "Compare a direct challenge with slowing the play. A miss can expose the space behind you.",
    cue: cover ? "A teammate is visibly deeper. That can reduce the cost of a challenge, not remove it."
      : "No teammate is clearly positioned deeper than you.",
    title: "Commit first or delay?",
  };
  const last: RoleTip = attacking && teammateOnBall ? {
      compare: "Offer a recycle without giving up the counter lane. Move up once someone covers.",
      cue: "A teammate is nearest the ball in the attacking end; the opponent can still clear behind the play.",
      title: "Support sustained pressure or protect the counter?",
    } : highBall ? {
      compare: "Keep the goal-side landing covered unless you can reach the aerial and a teammate can take over.",
      cue: "A high ball can pass over the first two players. The next touch still needs coverage.",
      title: "Protect the landing or cover in the air?",
    } : loose && attacking ? {
      compare: "Choose a boost route that keeps the clear in front of you. Step up only if the next touch is covered.",
      cue: "No car has the grounded ball nearby. The next touch can turn pressure into a counter.",
      title: "Hold the counter lane or move up?",
    } : {
      compare: "Compare stepping into the challenge with staying between the ball and goal until cover arrives.",
      cue: cover ? "There is visible help behind this position; check who can take over."
        : "A missed challenge can leave the direct route to goal open.",
      title: "Step out or hold the goal side?",
    };
  const second: RoleTip = contested ? {
      compare: "Hold goal-side for the loose touch. Move up only when your team has control and a lane opens.",
      cue: "Your teammate and an opponent are both close enough to challenge the ball. A pass is not established.",
      guide: holdForNextTouch(frame,id,side),
      title: "Cover the next touch, not a pass",
    } : enemyOnBall ? {
      compare: "Cover the lane your first player gives up. Be ready for the loose ball without lunging beside them.",
      cue: "An opponent is closest. Doubling the challenge can leave the next touch undefended.",
      title: "Cover the challenge or step in?",
    } : highBall ? {
      compare: "Prepare for the rebound or landing. Go up only if the first player pulls off and you can reach it.",
      cue: "The ball is high. A second jump can leave the landing and the counter uncovered.",
      title: "Cover the aerial follow-up or take over?",
    } : loose ? {
      compare: "Read who has the better approach. If your teammate commits, cover their next touch.",
      cue: "The grounded ball looks loose. Two players going for it can waste the advantage.",
      title: "Take the loose ball or support the pickup?",
    } : teammateNear ? {
      compare: cover && openOutlet ? "Offer the open outlet. Take over if the first player leaves."
        : "Stay connected but don't commit both players. Leave a route back if the challenge is lost.",
      cue: "A teammate is closer to the ball. Your spacing determines which next touch you can cover.",
      title: "Support the next touch or commit now?",
    } : {
      compare: openOutlet ? "Hold the open outlet until the first player leaves the lane."
        : "Cover the next touch. Take over only when the first player leaves the lane.",
      cue: "Nobody is clearly closer to the ball. The handoff is less certain here.",
      title: "Take over or hold support?",
    };
  const positioned = (tip: RoleTip): RoleTip => ({ ...tip, guide: tip.guide ?? layout });
  return { first: positioned(first), last: positioned(last), support: positioned(second) };
}
