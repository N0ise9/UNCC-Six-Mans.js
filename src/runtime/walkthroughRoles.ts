import type {
  Point, WalkthroughCoachEvent, WalkthroughCoachFrame, WalkthroughCoachPlayer,
} from "./walkthroughCoaching";
import { contactDistance, holdForNextTouch, outletLaneOpen, readPressure } from "./walkthroughPressure";
import type { Situation } from "./walkthroughSituation";

export type ReplayRole = "first" | "support" | "last" | "solo";
type Roster = ReadonlyMap<string, WalkthroughCoachPlayer>;
type Sample = { t: number; role: ReplayRole };
type Rotation = Sample & { from: ReplayRole; settleMs: number };
type RoleSpan = Sample & { end: number };
const distance = (a: Point, b: Point) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const home = (side: 0 | 1): Point => [0, side === 0 ? -5120 : 5120, 0];
export const validRoleSize = (size: number | null): size is number =>
  size !== null && Number.isInteger(size) && size >= 1 && size <= 4;
const onPitch = (p: Point) => Math.abs(p[0]) <= 4296 && Math.abs(p[1]) <= 5320 &&
  (p[2] === null || p[2] >= -30 && p[2] <= 2150);

// A positional role needs the whole friendly side. Tactical comparisons also
// need every opponent and measured heights to judge pressure and possible touches.
export function roleSituation(frame: WalkthroughCoachFrame, roster: Roster, id: string, side: 0 | 1,
  size: number | null) {
  if (!validRoleSize(size) || frame.cut || !frame.ball || frame.ball[2] === null || !onPitch(frame.ball) ||
    roster.get(id)?.team !== side || frame.cars.length !== size * 2 ||
    new Set(frame.cars.map(c => c.id)).size !== size * 2 ||
    frame.cars.some(c => c.p[2] === null || !onPitch(c.p))) return;
  const me = frame.cars.find(c => c.id === id);
  const team = frame.cars.filter(c => c.id !== id && roster.get(c.id)?.team === side);
  const opponents = frame.cars.filter(c => roster.get(c.id)?.team === 1 - side);
  if (!me || team.length !== size - 1 || opponents.length !== size) return;
  return { ball: frame.ball, me, opponents, team };
}

function teamPositions(frame: WalkthroughCoachFrame, roster: Roster, side: 0 | 1, size: number) {
  if (frame.cut || !frame.ball || !onPitch(frame.ball)) return;
  const team = frame.cars.filter(c => roster.get(c.id)?.team === side);
  if (team.length !== size || new Set(team.map(c => c.id)).size !== size || team.some(c => !onPitch(c.p))) return;
  return team;
}

export const goalLaneOffset = (p: Point, b: Point, sign: number) =>
  Math.abs(p[0] - b[0] * (sign * p[1] + 5120) / Math.max(200, sign * b[1] + 5120));
export const nearGround = (p: Point) => p[2] !== null && p[2] >= -30 && p[2] <= 340;

// A recovering player can be farther from the ball than the only defender
// between the attacker and goal. Use the same test as the last-back report.
export function uncoveredDefender(frame: WalkthroughCoachFrame, roster: Roster, side: 0 | 1, size: number) {
  const b = frame.ball, sign = side === 0 ? 1 : -1;
  if (size < 2 || !b || !nearGround(b) || sign * b[1] > -450 || sign * b[1] < -4300) return;
  const opponents = frame.cars.filter(c => roster.get(c.id)?.team === 1 - side);
  if (opponents.length !== size || new Set(opponents.map(c => c.id)).size !== size ||
    !opponents.some(c => nearGround(c.p) && contactDistance(c.p, b) <= 650)) return;
  const team = frame.cars.filter(c => roster.get(c.id)?.team === side);
  if (team.length !== size) return;
  return team.find(actor => {
    const p = actor.p, separation = distance(p, b);
    if (!nearGround(p) || sign * p[1] < -5120 || sign * (b[1] - p[1]) < 300 ||
      separation < 850 || separation > 2400 || goalLaneOffset(p, b, sign) > 950) return false;
    return !team.some(c => c !== actor && (sign * (c.p[1] - p[1]) <= 200 ||
      sign * (b[1] - c.p[1]) >= 550 && goalLaneOffset(c.p, b, sign) <= 780));
  })?.id;
}

function positionRole(team: WalkthroughCoachFrame["cars"], ball: Point, id: string, side: 0 | 1,
  defender?: string): ReplayRole | undefined {
  const me = team.find(c => c.id === id);
  if (!me) return;
  if (team.length === 1) return "solo";
  if (id === defender) return "last";
  const first = team.find(c => team.every(other =>
    other === c || contactDistance(other.p, ball) > contactDistance(c.p, ball) + 500))?.id;
  // In doubles the off-ball player is also the last line of defense, even
  // while recovering from ahead of the play. A close race has no clear order.
  if (team.length === 2) {
    if (first === id) return "first";
    return !defender && first ? "last" : undefined;
  }
  const goal = home(side);
  const last = defender ?? team.find(c => team.every(other =>
    other === c || distance(other.p, goal) > distance(c.p, goal) + 650))?.id;
  // Assign the whole team's order consistently. If one car is nearest to
  // both ball and goal there is no separate first player and cover.
  if (first === last) return;
  if (id === first) return "first";
  if (id === last) return "last";
  if (first && last) return "support";
}

export function reviewContext(frame: WalkthroughCoachFrame, roster: Roster, id: string, side: 0 | 1,
  teamSize: number | null): { role?: ReplayRole; zone: string } | undefined {
  if (!frame.ball) return undefined;
  const ball = frame.ball;
  const depth = (side === 0 ? 1 : -1) * ball[1];
  const zone = depth < -1000 ? "defensive end" : depth > 1000 ? "attacking end" : "midfield";
  const team = validRoleSize(teamSize) && teamPositions(frame, roster, side, teamSize);
  if (!team) return { zone };
  return { role: positionRole(team, ball, id, side, uncoveredDefender(frame, roster, side, team.length)), zone };
}

// A new role must persist over several continuous samples. Never bridge a cut, goal,
// kickoff, or missing frame. Transition time is from the last clear old role to the
// first clear new role, not a measurement of when the player chose to rotate.
export function reviewRotations(players: WalkthroughCoachPlayer[], frames: WalkthroughCoachFrame[],
  events: WalkthroughCoachEvent[], size: number | null, sampleMs: number) {
  if (!validRoleSize(size) || sampleMs <= 0) return [];
  const roster = new Map(players.map(player => [player.id, player]));
  const breaks = events.filter(e => /goal|kickoff|demo|countdown|pause|respawn|round start|play resumed/i.test(e.label))
    .map(e => e.t).sort((a, b) => a - b);
  return players.filter(p => p.linked && p.team !== null).map(player => {
    const spans: RoleSpan[] = [], rotations: Rotation[] = [];
    let previous: Sample | undefined, pending: Sample | undefined, lastTime: number | undefined;
    let active: RoleSpan | undefined, stop = 0, previousTeam: string | undefined;
    const dwell = Math.max(sampleMs * 2, 700);
    for (const frame of frames) {
      const team = teamPositions(frame, roster, player.team!, size);
      const lineup = team?.map(c => c.id).sort().join("/");
      let reset = lineup !== previousTeam || lastTime === undefined || frame.t <= lastTime ||
        frame.t - lastTime > sampleMs * 1.6;
      previousTeam = lineup;
      while (stop < breaks.length && breaks[stop] <= frame.t) {
        if (active) active.end = Math.min(active.end, breaks[stop]);
        if (lastTime === undefined || breaks[stop] >= lastTime) reset = true;
        stop++;
      }
      if (active && lastTime !== undefined && frame.t > lastTime) active.end = Math.min(active.end, frame.t);
      lastTime = frame.t;
      if (reset) { previous = undefined; pending = undefined; active = undefined; }
      if (!team || !frame.ball) continue;
      const defender = uncoveredDefender(frame, roster, player.team!, size);
      const role = positionRole(team, frame.ball, player.id, player.team!, defender);
      if (!role) { pending = undefined; active = undefined; continue; }
      if (active?.role === role) {
        active.end = frame.t + sampleMs;
        previous = { role, t: frame.t };
        continue;
      }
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

export type RoleTip = {
  title: string;
  cue: string;
  compare: string;
  advanced?: string;
  decision?: "shot" | "contain" | "contest" | "outlet" | "control" | "adapt";
  guide?: ReturnType<typeof holdForNextTouch>;
};
export type RoleWorkup = Partial<Record<ReplayRole, RoleTip>>;
const onGround = (p: Point) => p[2] !== null && p[2] < 220;

// All perspectives refer to the same play. Once the player has room to take
// the ball forward, even a last defender should reassess the old cover lane.
function inContext(tip: RoleTip, role: ReplayRole, scene: Situation | undefined, closeControl: boolean): RoleTip {
  const read = tacticalRead(tip, role, scene, closeControl);
  const caution = scene?.buildup?.caution;
  if (!caution || read.advanced?.includes(caution)) return read;
  return { ...read, advanced: [caution, read.advanced].filter(Boolean).join(" ") };
}

function tacticalRead(tip: RoleTip, role: ReplayRole, scene: Situation | undefined, closeControl: boolean): RoleTip {
  if (!scene) return tip;
  if (scene.adjustment) {
    const { advanced, compare, cue, title } = scene.adjustment;
    return { advanced, compare, cue, decision: "adapt", title };
  }
  if (scene.threat) {
    if (role !== "support") return tip;
    return {
      advanced: "Watch which side of the goal your teammate can cover. Leave their route clear.",
      compare: "Block the shot if you are closest. If a teammate can reach it, be ready for the rebound.",
      cue: "The ball was on a line toward your goal.",
      title: "Cover the shot or the rebound?",
    };
  }
  if (scene.space) {
    if (tip.decision === "shot") return tip;
    const advanced = role === "last" ? "Keep your next touch short enough to block a counter until help gets back."
      : role === "support" ? "Check where the first player is recovering and carry into a different lane."
      : role === "solo" ? "Shorten your next touch when the defender turns back so you can block the challenge."
      : "Angle the next touch away from the second defender. Shorten it if the first challenger turns back.";
    return {
      advanced,
      compare: "Follow the ball upfield while you have space. Check where the next challenge can come from.",
      cue: scene.opponentRetreat ? "The nearest challenger backed off as you reached the ball."
        : "You were close to the ball and the nearest opponent left you room.",
      decision: "control",
      title: "Take the space with the ball",
    };
  }
  if (scene.closing && (closeControl || tip.decision === "control" || tip.decision === "outlet" ||
    scene.secondChallenge && scene.intervention)) {
    const receiver = tip.decision === "outlet";
    return {
      advanced: receiver ? "Angle your approach so the same block cannot beat you and your teammate."
        : "Read the approach angle. A touch across the defender's line can leave you close enough to block.",
      compare: receiver ? "Be ready for a block before moving into the passing lane."
        : "Take your next touch away from the challenge. If there is no room, stay low and block through the ball.",
      cue: scene.secondChallenge && scene.opponentRetreat
        ? "The first challenger moved away, but a second opponent was closing the gap."
        : "An opponent was closing the gap to the ball.",
      decision: receiver ? undefined : "control",
      title: receiver ? "Prepare for the block" : "Play before the gap closes",
    };
  }
  if (scene.intervention && tip.decision !== "shot") {
    return {
      advanced: "Read the next challenge. Turn so you can follow the ball or recover if it gets past you.",
      compare: "Follow up if you can reach it again. If an opponent gets there first, turn to protect the middle.",
      cue: "The ball came within reach as the play changed.",
      decision: tip.decision === "control" ? "control" : undefined,
      title: "Who can reach the next touch?",
    };
  }
  if (scene.teammateControl && tip.decision !== "outlet") {
    return {
      advanced: role === "last" ? "Leave room to turn with a clear if the challenge goes against you."
        : "Check the defender's angle. Move into a passing lane only while it stays open.",
      compare: "Give your teammate a clear route forward. Stay close enough to play a loose touch.",
      cue: "Your teammate stayed near the ball with room to play it.",
      title: "Stay connected as the play moves up",
    };
  }
  if ((scene.opponentRetreat || scene.relieved) && (tip.decision === "contain" || tip.decision === "contest")) {
    return {
      advanced: "Watch the first challenger. A gap can disappear as soon as they turn back toward the ball.",
      compare: "Check who can reach the ball first. If it is yours, take a touch you can follow.",
      cue: scene.opponentRetreat ? "The nearest challenger moved away from the ball."
        : "The ball moved away from the direct route to your goal.",
      title: "Recheck the race to the ball",
    };
  }
  return tip;
}

// Evaluate the same recorded geometry for each perspective. Changing the role
// never creates an extra player, a passing lane, or cover that was missing.
export function explainRoles(frame: WalkthroughCoachFrame, roster: Roster, id: string, side: 0 | 1,
  size: number | null, scene?: Situation): RoleWorkup | undefined {
  const situation = roleSituation(frame, roster, id, side, size);
  if (!situation) return;
  const { ball, me, team, opponents } = situation;
  const dir = side === 0 ? 1 : -1;
  const target = home(side === 0 ? 1 : 0);
  const myBall = contactDistance(me.p, ball);
  const nearEnemy = Math.min(...opponents.map(c => contactDistance(c.p, ball)));
  const nearTeammate = Math.min(...team.map(c => contactDistance(c.p, ball)));
  const attacking = dir * ball[1] > 1100;
  const low = onGround(ball);
  const enemyOnBall = low && nearEnemy < 430 && nearEnemy + 360 < Math.min(myBall, nearTeammate);
  const teammateOnBall = low && nearTeammate < 430 && nearTeammate + 350 < Math.min(myBall, nearEnemy);
  const closeControl = low && onGround(me.p) && myBall < 430 && myBall + 300 < Math.min(nearEnemy, nearTeammate);
  const highBall = ball[2]! > 480;
  const loose = low && Math.min(myBall, nearEnemy, nearTeammate) > 550;
  const pressure = readPressure(frame, roster, id, side, size);
  const contested = pressure?.contested === true;
  const gap = `You were about ${Math.round(myBall / 100)} m from the ball. `;
  const cover = team.find(c => onGround(c.p) && Math.abs(c.p[0]) < 2000 &&
    dir * c.p[1] < Math.min(dir * ball[1], dir * me.p[1]) - 700);
  const candidate = holdForNextTouch(frame, id, side);
  const guide = candidate && dir * candidate.p[1] < dir * ball[1] &&
    !frame.cars.some(c => c.id !== id && contactDistance(c.p, candidate.p) < 300) ? candidate : undefined;

  // A clear line in front of the ball says little if the player is coming
  // from the wrong side or another car is already contesting the touch.
  const shotTarget: Point = [0, target[1], 20];
  const approach = (ball[0] - me.p[0]) * (target[0] - ball[0]) +
    (ball[1] - me.p[1]) * (target[1] - ball[1]);
  const shot = closeControl && attacking && dir * (target[1] - ball[1]) > 300 &&
    nearEnemy > 900 && distance(ball, target) < 4100 &&
    approach > 0.45 * distance(me.p, ball) * distance(ball, target) &&
    outletLaneOpen(ball, shotTarget, [...opponents, ...team]);

  const immediateThreat = scene?.threat || enemyOnBall && dir * ball[1] < -3400 && Math.abs(ball[0]) < 1400;
  const contain = enemyOnBall && !contested && onGround(me.p) && myBall <= 2450 &&
    dir * ball[1] < -450 && dir * (ball[1] - me.p[1]) > 300;
  const defendShot: RoleTip = {
    advanced: "Match the angle of the ball. Keep your wheels down for a low block until the touch forces a jump.",
    compare: "Get between the ball and the open part of your net. If a shot is coming, block it now.",
    cue: scene?.threat ? "The ball was on a line toward your goal."
      : "The ball is close to the middle of your goal and an opponent is within reach.",
    decision: contested ? "contest" : contain ? "contain" : undefined,
    title: "Can you block the shot?",
  };

  // The solo player shares the on-ball reads but has no passing or recovery cover.
  let first: RoleTip;
  if (shot) {
    first = {
      advanced: `The nearest opponent is about ${Math.round(nearEnemy / 100)} m from the ball. ` +
        (size === 1 ? "Check where a block would send you. Stay on your wheels if a miss leaves an open net."
          : cover ? "Check the defender's momentum and aim away from their recovery line."
          : "A block could start a counter. Avoid a follow-through that takes you out of the play."),
      compare: "Shoot if you can hit cleanly. If a defender closes the gap, keep the next touch close.",
      cue: "The ball is close and the line to the middle of the goal looks clear.",
      decision: "shot",
      guide: { label: "Open shot lane", p: shotTarget },
      title: "Shoot now or keep possession?",
    };
  } else if (immediateThreat) {
    first = defendShot;
  } else if (enemyOnBall) {
    first = {
      advanced: cover ? "Check which side your cover can reach. Angle the challenge so a loss goes toward that side."
        : "Match their speed. A short fake challenge can draw a heavy touch while you keep a recovery turn available.",
      compare: cover ? "Approach from the middle to force the ball wide. Challenge if the ball gets away from them."
        : "Stay between the ball and your goal. Close the gap when the ball rolls beyond their reach.",
      cue: "An opponent is closest to the low ball.",
      decision: contain ? "contain" : undefined,
      guide,
      title: "Pressure the carrier or contain?",
    };
  } else if (highBall) {
    first = {
      advanced: cover ? "Check the opponent's takeoff and your landing route before spending boost to beat them."
        : "Without clear cover, compare where a lost aerial leaves you with the shot you can block from the ground.",
      compare: "If you can reach it first, meet it in the air. Otherwise get ready for the bounce or the next shot.",
      cue: `The ball is about ${Math.round(ball[2]! / 100)} m high.`,
      guide,
      title: "Challenge in the air or play the landing?",
    };
  } else if (closeControl) {
    const outlet = nearEnemy >= 950 && cover && team.some(c => c !== cover && onGround(c.p) &&
      Math.abs(c.p[0] - ball[0]) > 400 && distance(c.p, ball) < 2300 && outletLaneOpen(ball, c.p, opponents));
    first = {
      advanced: outlet ? "Read the defender's turn. If they cut across the lane, carry behind them."
        : "Watch the nearest defender. A small touch across their line can help you block a challenge.",
      compare: outlet ? "Look for the teammate out wide. Pass only if they can get there before a defender."
        : "Keep the next touch within reach if you have space. Under pressure near your goal, clear toward the side.",
      cue: `You were closest to the low ball. The nearest opponent was about ${Math.round(nearEnemy / 100)} m away.`,
      decision: !outlet && nearEnemy > 1300 && dir * ball[1] >= -1200 ? "control" : undefined,
      title: outlet ? "Carry or use the passing lane?" : "Keep the ball close or clear it?",
    };
  } else if (contested || teammateOnBall) {
    first = {
      advanced: "Wait outside their exit path. If the ball spills toward your goal, turn back before chasing it.",
      compare: "Give them room to finish the play. Step in when they turn away and you can reach the next touch.",
      cue: contested ? "Your teammate and an opponent are close to the ball." : "Your teammate is closer to the ball.",
      guide,
      title: "Hand off or take over?",
    };
  } else if (loose) {
    first = {
      advanced: "Check which car is moving toward the ball. If arrival looks even, line up to block a direct clear.",
      compare: "Take it if you can get there first. In a close race, keep yourself between the ball and your goal.",
      cue: "No one is close to the low ball yet.",
      guide,
      title: "Claim the loose ball or hold?",
    };
  } else {
    first = {
      advanced: "Stay low in a close contest. Try to send the ball toward the side where you can recover first.",
      compare: "Challenge a touch you can reach. If the opponent gets there first, slow down and protect the middle.",
      cue: cover ? "A teammate is deeper and near the middle." : "A missed challenge could open a route to goal.",
      guide,
      title: "Commit first or delay?",
    };
  }
  if (size === 1) return { solo: inContext(first, "solo", scene, closeControl) };
  first = inContext(first, "first", scene, closeControl);

  let last: RoleTip;
  if (immediateThreat) {
    last = defendShot;
  } else if (contested) {
    last = {
      advanced: gap + "Angle your car to turn with a lost challenge. Keep the direct clear in view as you close in.",
      compare: "Get between the ball and your goal. Move in when the ball breaks free and you can reach it first.",
      cue: size === 2 ? "Your partner and an opponent are both near the ball. You are the only other defender."
        : "A teammate and opponent are both near the ball. A hard bounce could beat the players in front of you.",
      decision: "contest",
      guide,
      title: "Cover the next touch",
    };
  } else if (contain) {
    last = {
      advanced: size === 2 ? "Until your partner can cover, turn with the attacker and leave room to react to a flick."
        : "Check for a pass across goal. Keep the ball and receiver in view until the attacker commits.",
      compare: "Protect the middle while matching their speed. Step in for a loose touch or a shot you need to block.",
      cue: "An opponent is near the ball in your half and you are closer to your own goal line.",
      decision: "contain",
      guide,
      title: "Close the gap or protect the shot?",
    };
  } else if (highBall) {
    last = {
      advanced: "Check for a second touch off the backboard. Leave room to turn and defend the rebound.",
      compare: "Cover the landing from the goal side. Go up if you need to block a shot or can clearly win the ball.",
      cue: "The ball is high enough to pass over the challenge.",
      guide,
      title: "Protect the landing or cover in the air?",
    };
  } else if (attacking && (teammateOnBall || loose)) {
    last = {
      advanced: size === 2 ? "If a defender can clear over you, turn early and collect small pads on the way back."
        : "Close in on a weak clear and turn away early if the defender can hit through the ball.",
      compare: size === 2 ? "Stay close enough to follow your partner while keeping a clear path back to goal."
        : "Keep the next clear in front of you. Move up when a teammate is ready to cover behind you.",
      cue: teammateOnBall ? "A teammate is closest to the ball in the attacking end."
        : "The ball is loose in the attacking end.",
      guide,
      title: "Stay close or protect the counter?",
    };
  } else {
    last = {
      advanced: "Watch for a teammate turning back. Delay a risky challenge until they can cover the space you leave.",
      compare: "Protect the line to goal. Step in for a loose touch or a shot you need to block.",
      cue: size === 2 ? "In doubles, following the play also means protecting your goal."
        : "A missed challenge can leave the direct route to goal open.",
      guide,
      title: "Step out or hold the goal side?",
    };
  }
  last = inContext(last, "last", scene, closeControl);
  if (size === 2) return { first, last };

  let support: RoleTip;
  if (contested) {
    support = {
      advanced: gap + "Read both cars' angles. Leave room for a sideways bounce and a route back if it goes over you.",
      compare: "Wait behind the challenge for the loose ball. Move up once your team has control and a lane opens.",
      cue: "Your teammate and an opponent are both close enough to challenge the ball.",
      decision: "contest",
      guide,
      title: "Cover the next touch, not a pass",
    };
  } else if (enemyOnBall) {
    support = {
      advanced: "Offset your approach from the first player so the same touch cannot beat you both.",
      compare: "Cover the lane your teammate leaves. Take over if they turn away or the ball gets past them.",
      cue: "An opponent is closest. Two players challenging together can leave the next touch open.",
      guide,
      title: "Cover the challenge or step in?",
    };
  } else if (highBall) {
    support = {
      advanced: "Check the backboard angle and leave turning space outside the first player's landing path.",
      compare: "Prepare for the rebound. Go up if the first player pulls off and you can reach the ball.",
      cue: "The ball is high. A second jump can leave the landing uncovered.",
      guide,
      title: "Cover the aerial follow-up or take over?",
    };
  } else if (loose) {
    support = {
      advanced: "Check the opponent's speed. Hold behind a likely block and move wider if the pickup looks clean.",
      compare: "Watch who has the better approach. If your teammate goes, stay ready for the next touch.",
      cue: "The low ball looks loose. A teammate could also go for it.",
      guide,
      title: "Take the loose ball or support the pickup?",
    };
  } else if (nearTeammate < myBall - 500) {
    const openOutlet = cover && pressure?.room && onGround(me.p) && myBall < 2700 &&
      Math.abs(ball[0] - me.p[0]) > 400 && outletLaneOpen(ball, me.p, opponents);
    support = {
      advanced: openOutlet ? "Check your angle from the ball. Turn toward the next play before the pass arrives."
        : "Wait for a clear passing lane or a loose touch. Stay ready to retreat if the first player loses the ball.",
      compare: openOutlet ? "Offer the open outlet. Stay visible to your teammate and watch for a defender cutting in."
        : "Give the player on the ball space. Stay close enough to collect a loose touch without blocking their way.",
      cue: "A teammate is closer to the ball. Your spacing affects what you can reach next.",
      decision: openOutlet ? "outlet" : undefined,
      guide: openOutlet ? undefined : guide,
      title: "Support the next touch or commit now?",
    };
  } else {
    support = {
      advanced: "Look for the first player's recovery path and enter from a different angle to avoid crossing it.",
      compare: "Watch who turns toward the ball. Take over when the first player leaves the lane.",
      cue: "No teammate is clearly closer to the ball.",
      guide,
      title: "Take over or hold support?",
    };
  }
  support = inContext(support, "support", scene, closeControl);
  if (size === 4) support.advanced += " Check the other support player's lane before crossing into it.";
  return { first, last, support };
}
