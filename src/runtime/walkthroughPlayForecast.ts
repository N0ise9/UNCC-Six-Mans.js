import { predictBallFlight, type BallFlight } from "./walkthroughBallFlight";
import type { Point, WalkthroughCoachEvent as Event, WalkthroughCoachFrame as Frame,
  WalkthroughCoachPlayer as Player } from "./walkthroughCoaching";
import type { fitMotion } from "./walkthroughForecast";
import {
  arrival, attitude, driver, flat, offGround, onCourse, type Arrival, type Driver, type Step,
} from "./walkthroughIntercept";
import { measuredPlay } from "./walkthroughMeasuredPlay";
import { decisionState } from "./walkthroughOutcomes";
import { situation } from "./walkthroughLearningSamples";
import type { LearnedGame } from "./walkthroughLearning";
import { practiceRead } from "./walkthroughPracticeRead";
import { createPlayerReads, type PlayerRead } from "./walkthroughPlayerReads";
import { contactDistance, outletLaneOpen } from "./walkthroughPressure";
import { goalLaneOffset, reviewContext, roleSituation, validRoleSize } from "./walkthroughRoles";
import { tryCatch, tryCover, tryFollow, tryTouch, type Branch } from "./walkthroughSimulatedPlay";
import { readSituation, type Situation } from "./walkthroughSituation";
import type { TouchReview } from "./walkthroughTouches";

type Side = 0 | 1;
type Who = "you" | "teammate" | "opponent" | "contested";
export type PlayForecast = {
  source: "measured" | "estimated";
  path: Step[];
  bounces: BallFlight["bounces"];
  goal?: BallFlight["goal"];
  meet?: Step & { who: Who };
  play?: Branch;
  cue: string;
};
export type Moment = {
  t: number; title: string; action: string; why: string; watch: string; forecast?: PlayForecast;
  approach?: "carry" | "strike" | "block" | "cover" | "wide" | "follow";
};
export type LiveRead = { playerId: string; moments: Moment[] };
export type MotionPredictor = ReturnType<typeof fitMotion>["predict"];
type Scene = NonNullable<ReturnType<typeof roleSituation>>;
type Field = {
  flight?: BallFlight; drivers: Driver[]; arrivals: Arrival[]; roster: Map<string, Player>; t: number;
  interrupted: boolean;
};
const seconds = (ms: number) => ms < 100 ? "now" : "in about " + Number((ms / 1000).toFixed(1)) + " s";
const height = (p: Point) => Number((p[2]! / 100).toFixed(1)) + " m";
const distance = (p: Point, q: Point) => Number((flat(p, q) / 100).toFixed(1)) + " m";
const nearer = (cars: Frame["cars"], b: Point) =>
  cars.reduce((a, c) => contactDistance(a.p, b) <= contactDistance(c.p, b) ? a : c);

// Keep exact event samples even in the compact per-frame wire format.
function compact(path: Step[], retain: number[] = []) {
  const stride = Math.max(1, Math.ceil((path.length - 1) / 9));
  return path.filter((s, i) => i % stride === 0 || i === path.length - 1 || retain.includes(s.t));
}

function race(field: Field, id: string, side: Side) {
  const { flight, arrivals, drivers, roster } = field;
  const first = arrivals[0], me = arrivals.find(a => a.driver.car.id === id);
  const mine = (a: Arrival) => roster.get(a.driver.car.id)?.team === side;
  const mate = arrivals.find(a => mine(a) && a !== me), enemy = arrivals.find(a => !mine(a));
  const margin = flight?.source === "measured" ? 180 : 300;
  if (!first) return { enemy, mate, me };
  const rival = mine(first) ? enemy : arrivals.find(mine);
  const crossing = drivers.some(d => {
    if (roster.get(d.car.id)?.team === roster.get(first.driver.car.id)?.team) return false;
    if (onCourse(d, first) && Math.abs(d.car.p[2]! - first.p[2]!) < 300) return true;
    // Never declare a free aerial just because a rival's boost is unknown.
    const dt = first.t / 1000;
    return (d.car.boost == null || d.uncertain || d.car.p[2]! > 75) &&
      contactDistance(d.car.p, first.p) <= 220 + Math.min(2300 * dt,
        Math.hypot(...d.v) * dt + 1400 * dt * dt);
  });
  const tied = crossing || rival && rival.t - first.t <= margin;
  const who: Who = tied ? "contested" : first === me ? "you" : first === mate ? "teammate" : "opponent";
  return { enemy, first, mate, me, who };
}

function predict(field: Field, r: ReturnType<typeof race>): PlayForecast | undefined {
  const { flight } = field;
  if (!flight || flight.source === "simulated" || flight.path.length < 2) return;
  const { goal, bounces, source } = flight;
  const meet = r.first && r.who ? { p: r.first.p, t: r.first.t, who: r.who } : undefined;
  const bounce = bounces[0];
  const turn = bounce?.surface === "ground" ? "First bounce" : "Rebound off the " + bounce?.surface;
  const subject = { contested: "Both teams could get there", opponent: "An opponent could reach it",
    teammate: "A teammate could reach it", you: "You could reach it" };
  const cue = meet && (!bounce || meet.t <= bounce.t) ? subject[meet.who] + " " + seconds(meet.t) + "."
    : bounce ? turn + " " + seconds(bounce.t) + "."
      : goal ? "Untouched, it crosses the line " + seconds(goal.t) + "."
        : "Follow the ball for the next " + Number((flight.path.at(-1)!.t / 1000).toFixed(1)) + " s.";
  return { bounces, cue, goal, meet, path: compact(flight.path, [...bounces.map(b => b.t), meet?.t ?? -1]), source };
}

function choose(field: Field, now: Scene, read: Situation, side: Side, habit?: PlayerRead): Moment {
  const { t, drivers, flight } = field;
  const { me, ball, opponents, team } = now;
  const sign = side ? -1 : 1, enemy = nearer(opponents, ball);
  const pilot = drivers.find(d => d.car === me), others = drivers.filter(d => d !== pilot);
  const r = race(field, me.id, side), forecast = predict(field, r);
  const ours = r.me, partner = r.mate;
  const covering = team.filter(c => c.p[2]! < 190 && sign * (ball[1] - c.p[1]) > 530 &&
    goalLaneOffset(c.p, ball, sign) < 1150);
  const backup = covering.some(c => c !== partner?.driver.car || !onCourse(partner.driver, partner));
  const inside = sign * (ball[1] - me.p[1]) > 280 && goalLaneOffset(me.p, ball, sign) < 900;
  const clean = r.who === "you" && ours && !ours.driver.uncertain &&
    (!partner || partner.t > ours.t + 220 || !onCourse(partner.driver, partner));
  const toNet = flight?.goal?.side === side && flight.goal.t <= 2600;
  const defender = "The closest opponent is " + distance(enemy.p, ball) + " from the ball.";
  const low = me.boost != null && me.boost < 15;
  const giveRoom = "Go when the ball spills past them or they turn away.";
  const free = "If the defender turns in, get behind the ball and block their touch.";
  const cover = "Stay between the ball and your goal. Turn with the attacker and wait for a heavy touch.";
  type Timed = string | ((when: string) => string);
  function finish(title: string, instruction: Timed, reason: Timed, watch: string,
    move?: Moment["approach"], trend?: PlayerRead, route?: Branch): Moment {
    if (forecast && flight && pilot && move) {
      const branch = route ?? (move === "follow" ? tryFollow(pilot, flight, others, sign) :
        move === "cover" || move === "wide"
        ? tryCover(pilot, r.first?.p ?? ball, flight, others, sign, move === "wide")
        : clean && ours ? tryTouch(ours, flight, others, sign, move,
          Math.min(partner?.t ?? Infinity, r.enemy?.t ?? Infinity)) : undefined);
      if (branch) {
        forecast.play = { ...branch, car: compact(branch.car, [branch.launchAt ?? -1]),
          path: compact(branch.path, [...(branch.bounces ?? []).map(b => b.t), branch.contactAt ?? -1]) };
        if (branch.contactAt != null) forecast.play.cue = branch.label + " " + seconds(branch.contactAt) + ".";
      }
    }
    const branch = forecast?.play;
    const when = seconds(branch?.contactAt ?? ours?.t ?? 0);
    const why = typeof reason === "string" ? reason : reason(when);
    const step = typeof instruction === "string" ? instruction : instruction(when);
    const action = branch?.firstInput ? branch.firstInput + " " + step : step;
    return { action, approach: move, forecast, t, title, watch: trend?.cue ?? watch,
      why: trend ? why + " " + trend.evidence : why };
  }
  const depth = sign * ball[1], behind = sign * (ball[1] - me.p[1]);
  const mate = team.length ? nearer(team, ball) : undefined;
  const alone = !team.length, mine = contactDistance(ball, me.p);
  const theirGap = contactDistance(enemy.p, ball);
  const highest = !mate || mine + 260 < contactDistance(mate.p, ball);
  const towards = sign * (flight?.velocity[1] ?? 0);
  const pose = attitude(me);
  const onPitch = Math.abs(me.p[0]) < 3650 && Math.abs(me.p[1]) < 4650 &&
    Math.abs(me.p[0]) + Math.abs(me.p[1]) < 7420;
  if (pose && onPitch && pose.up < 0 && me.p[2]! < 65 && me.v && Math.abs(me.v[2]) < 100)
    return finish("Recover onto your wheels", "Right the car, then turn your nose along your path before boosting.",
      "Your roof is facing the ground. You need grip before you can turn.",
      toNet ? "Cover the goal as soon as your wheels catch." : "Recheck who can reach the ball after you recover.");
  if (toNet || !flight && !field.interrupted && read.threat && !read.intervention) {
    const reason = toNet ? "Untouched, the ball reaches your net " + seconds(flight!.goal!.t) + "." :
      "The last two readings put the ball on a line toward your net.";
    if (partner && r.who === "teammate" && onCourse(partner.driver, partner) &&
        (!ours || partner.t + 200 < ours.t))
      return finish("Cover the second shot", "Let your teammate take the first block. Face out from the far post.",
        reason, "Step in if the shot gets past their car.");
    if (ours && clean && !offGround(me)) {
      const launch = ours.mode === "drive" ? "Drive across the shot" :
        (ours.mode === "jump" ? "Jump " : "Jump and boost upward ") + seconds(ours.launch);
      return finish("Cut off the shot", when => launch + ". Meet the ball " + when + " and turn the block wide.",
        reason, "If the shooter touches it again, follow the new line.", "block");
    }
    return finish("Protect the open net", "Take the shortest line across the shot. Face out and block toward a corner.",
      reason, "Track the next touch. A deflection can change which post to cover.");
  }
  if (pose && onPitch && me.v && me.p[2]! > 75 && pilot && pose.up < 0.55 && me.v[2] < -100 &&
    !(ours && ours.mode === "aerial" && ours.t < 650)) {
    const [vx, vy, vz] = me.v;
    const dt = (vz + Math.sqrt(vz * vz + 1300 * (me.p[2]! - 17))) / 650;
    const x = Math.abs(me.p[0] + vx * dt), y = Math.abs(me.p[1] + vy * dt);
    if (dt > 0.16 && dt <= 1.15 && x < 3650 && y < 4650 && x + y < 7420)
      return finish("Set up the landing",
        "Rotate your wheels toward the floor. Point your nose along your momentum before landing.",
        "Your car is tilted " + pose.tilt + "° from upright. Without boost you could land " +
          seconds(Math.round(dt * 1000)) + ".",
        "If you land sideways, tap powerslide to keep your speed while you straighten up.");
  }
  if (onPitch && offGround(me) && me.p[2]! <= 180 && (me.v?.[2] ?? 0) > 240 &&
    ball[2]! > 340 && ball[2]! - me.p[2]! > 180 && flat(me.p, ball) < 2200) {
    if (read.teammateControl || r.who === "teammate" || r.who === "opponent")
      return finish("Check the next touch", "Ease off boost. Face the next touch and get your wheels ready to land.",
        "You are rising, but another car looks closer to the next touch.",
        "Follow the new path once the ball changes direction.");
    return finish("Line up the takeoff", "Point your nose toward the ball’s path as you rise.",
      "Your car is already lifting and the ball is " + height(ball) + " high.",
      low ? "Save your remaining boost for a small correction." :
        "Add boost only once you are lined up and still have a clear path.");
  }
  if (read.adjustment) return finish(read.adjustment.title, read.adjustment.compare, read.adjustment.evidence.at,
    giveRoom, "cover", habit?.kind === "join" ? habit : undefined);
  const rebound = flight?.bounces.find(b => b.surface === "back wall" && sign * b.p[1] > 0);
  if (pilot && rebound && rebound.t < 1150 && depth > 2500 && Math.abs(rebound.p[0]) < 2000 &&
    sign * me.p[1] > 2000 && sign * pilot.v[1] > 1250 && me.p[2]! < 230 &&
    (!offGround(me) || pilot.v[2] < -50) && mine < 1250 &&
    (!r.first || r.first.t > rebound.t + 100) && !read.closing && !read.teammateControl) {
    const landing = me.p[2]! > 75;
    return finish(landing ? "Land for the rebound" : "Turn for the rebound",
      (landing ? "Land on your wheels. " : "") +
      "Ease off and turn across the goal so the rebound stays in front of you.",
      "You are moving toward their net at " + Math.round(sign * pilot.v[1] / 100) +
        " m/s. The ball could come back off the wall " + seconds(rebound.t) + ".",
      "If the defender clears first, turn back toward midfield.");
  }
  const escaping = flight && Math.hypot(...flight.velocity) > 1500 && (!ours || ours.t > 800);
  // A fast ball does not by itself mean a turnover. After a successful
  // touch, the next decision can be how to follow it into an empty lane.
  if (flight && pilot && escaping && !r.who && !read.threat && !read.closing && !read.teammateControl &&
    !flight.goal && highest && towards >= -300 && ball[2]! <= 210 && me.p[2]! <= 240 &&
    (read.space || mine < 1650 && theirGap > mine + 600)) {
    const [vx, vy] = flight.velocity, speed = Math.hypot(vx, vy);
    const along = (p: Point) => ((p[0] - ball[0]) * vx + (p[1] - ball[1]) * vy) / speed;
    const line = flight.path.find(s => s.t >= 1000) ?? flight.path.at(-1)!;
    const traffic = [...opponents, ...team].filter(c =>
      c !== enemy || !read.opponentRetreat || along(c.p) > -350);
    if (speed > 1500 && along(me.p) < -80 && (pilot.v[0] * vx + pilot.v[1] * vy) / speed > 250 &&
        outletLaneOpen(ball, line.p, traffic)) {
      const wide = Math.abs(vx) > Math.abs(vy);
      const wall = wide && flight.path.find(s => Math.sign(vx) * s.p[0] >= 3800);
      const reason = read.opponentRetreat ? "The closest defender is moving away." : defender;
      const start = offGround(me) ? "Land facing the ball. " : "";
      return finish("Follow the ball into space", start + (wide ?
        "Follow it toward the side wall. Come up behind it so your next touch can go upfield." :
        "Drive up behind the ball. Stay close enough to play the next bounce."),
      reason + (wall ? " The ball could reach the wall " + seconds(wall.t) + "." :
        " The next stretch of the ball’s path is clear."),
      "If the next defender cuts across, stay on the goal side and block their return.", "follow");
    }
  }
  if (read.space && !read.closing && !escaping && (!r.who || r.who === "you")) {
    const net: Point = [0, sign * 5120, 93];
    if (depth > 1300 && depth < 4700 && behind > 75 && ball[2]! < 200 && Math.abs(ball[0]) < 2500 &&
      outletLaneOpen(ball, net, [...opponents, ...team]) && theirGap > 1100 &&
      (!r.enemy || r.enemy.t > 600) && Math.abs(flight?.velocity[0] ?? 0) < 1100)
      return finish("Use the open shot", "Line up behind the ball. Hit through its center toward the open net.",
        "The goal is " + distance(ball, net) + " away with nobody in the shooting lane.",
        "If a defender crosses the lane, keep the ball close and go around them.", "strike");
    const vulnerable = !backup && team.length > 0;
    const room = read.opponentRetreat ? "The nearest defender is turning away, " +
      distance(enemy.p, ball) + " from the ball." : defender;
    const trend = habit && ["press", "drop", "join", "cover"].includes(habit.kind) ? habit : undefined;
    const action = low ? "Match the ball with throttle and use pads on your line. Keep boost for a challenge." :
      habit?.kind === "press" ? "Keep the first touch short. Put your car behind it to block the early challenge." :
        vulnerable ? "Keep the ball within a car length. Carry up the side so you can block a counter." :
          "Ease off before contact. Take a short touch upfield and follow it for a second touch.";
    return finish(read.opponentRetreat ? "Carry into the open space" : "Keep possession", action,
      room + (vulnerable ? " Nobody is covering the middle behind you." : ""), free, "carry", trend);
  }
  if (read.teammateControl || partner && (r.who === "teammate" && (partner.t < 1600 ||
    onCourse(partner.driver, partner)) ||
    (!ours || partner.t <= ours.t + 120) && onCourse(partner.driver, partner) && partner.t < 950)) {
    const reason = partner && r.who === "teammate" ?
      "Your teammate could reach the ball " + seconds(partner.t) + "." : "Your teammate has the closer line.";
    const spare = covering.some(c => c !== (read.teammateControl ? mate : partner?.driver.car));
    const trend = habit?.kind === "commit" ? habit : undefined;
    return spare ? finish("Offer a pass", "Move into the open side and face the ball. Keep space for the turn back.",
      reason, "If the defender gets in the passing lane, turn back inside.", "wide", trend) :
      finish("Cover your teammate", "Stay a turn behind the play and face the middle. Leave the first touch to them.",
        reason + " You have no other cover.", giveRoom, "cover", trend);
  }
  if (read.closing && contactDistance(me.p, ball) < 650 || r.who === "contested" && r.first && r.first.t < 1200) {
    if (partner && (!ours || partner.t < ours.t) && onCourse(partner.driver, partner))
      return finish("Wait for the block", "Turn in behind your teammate and be ready for the loose ball.",
        "Your teammate is already moving into the challenge.", giveRoom, "cover");
    return finish("Stay behind the ball", "Approach from your goal side. Keep the ball between you and the challenger.",
      read.secondChallenge ? "A second defender is coming in." : forecast?.meet?.who === "contested"
        ? "Both teams could reach the ball " + seconds(forecast.meet.t) + "." : defender,
      "If they slow down, take a small touch away from their nose.", undefined,
      habit?.kind === "join" || habit?.kind === "press" ? habit : undefined);
  }
  // Beating everyone to a ball travelling toward our own end does not
  // make a forward hit safe. Recover with it instead of giving it up.
  if (clean && ours && ours.mode === "drive" && !read.closing && !read.threat && behind < -150 &&
    towards < -250 && !toNet && ball[2]! <= 200 && ours.t <= 1250 && me.p[2]! < 80 &&
    sign * ours.p[1] > -3600 && sign * ours.driver.v[1] < -250) {
    return finish("Recover alongside the ball",
      "Catch up on the inside. Get between the ball and your net before turning it toward the side wall.",
      "You can get there first " + seconds(ours.t) + ", but a straight hit would push it toward your own end.",
      "If the next attacker closes in, keep your car between them and the middle.", "follow");
  }
  // A jump can win the race on paper while a grounded catch leaves more
  // options. Check the later drop separately, including traffic by then.
  const drop = flight?.bounces[0];
  if (clean && ours && !offGround(me) && !read.closing && !read.threat && !read.teammateControl &&
    flight?.source === "measured" && ball[2]! > 340 && flight.velocity[2] < -550 &&
    drop?.surface === "ground" && drop.t <= 1100 && drop.t >= ours.t && drop.t - ours.t < 300 &&
    sign * drop.p[1] > -2700 && onCourse(ours.driver, drop) &&
    Math.min(partner?.t ?? Infinity, r.enemy?.t ?? Infinity) > drop.t + 200 &&
    !others.some(d => onCourse(d, drop))) {
    const catchRoute = tryCatch(ours.driver, drop, flight, others);
    if (catchRoute)
      return finish("Stay down for the catch",
        "Keep driving toward the drop. Ease off just before the ball lands to keep the first touch close.",
        "You can reach the bounce " + seconds(drop.t) + " without jumping. The lane is clear for now.",
        "If a challenger cuts in, put your car between them and the ball.", "carry", undefined, catchRoute);
  }
  if (clean && ours && !read.closing && (inside || backup || sign * (ball[1] - me.p[1]) > 0)) {
    const z = ours.p[2]!;
    const reason = (when: string) => "You could reach the ball " + when + " at " + height(ours.p) + " high.";
    const bounce = flight?.bounces.find(b => b.t < ours.t);
    if (bounce?.surface === "ground" && ours.mode === "jump" && z <= 285 && me.p[2]! < 55 &&
      ours.launch >= bounce.t && sign * (ours.p[1] - me.p[1]) > 180 &&
      (backup || alone || sign * ours.p[1] > 800 && theirGap > 1200))
      return finish("Meet the rising ball", when => "Drive to the bounce. Jump " + seconds(ours.launch) +
        " to meet it " + when + " as it rises.",
      "The ball could bounce " + seconds(bounce.t) + ". You have the first clear route.",
      "If another car reaches the bounce, stay down and turn with the new path.", "strike");
    if (ours.mode !== "drive" && z > 210 && !offGround(me) && (backup || sign * ball[1] < -1700) &&
      (ours.mode !== "aerial" || !low && me.boost != null && me.boost >= 22 && flight!.source === "measured"))
      return finish(ours.mode === "aerial" ? "Meet it in the air" : "Jump into its path",
        "Line up under the flight. Jump " + seconds(ours.launch) +
        (ours.mode === "aerial" ? " and boost up toward the ball." : " and meet it before it drops."),
        reason, "If the defender jumps first, stay down and cover their landing.", "strike");
    if (ours.mode === "drive" && bounce) {
      const landing = bounce.surface === "ground" ? "bounce" : bounce.surface + " rebound";
      return finish("Read the " + landing, when => "Turn toward the ball’s path after the " + landing +
        ". Aim to meet it " + when + ".", "The ball changes direction " + seconds(bounce.t) + ".",
      "If someone gets there before the bounce, turn with their touch.", "strike");
    }
    if (ours.mode === "drive" && (backup || alone || highest && theirGap > 1700) &&
      sign * (ours.p[1] - me.p[1]) > 80)
      return finish("Take the first touch", when => "Meet the ball " + when + ". Ease off to keep it close.",
        "You have the shorter route to the ball. " + defender, free, "carry",
        habit?.kind === "press" ? habit : undefined);
  }
  if (ball[2]! > 340 && (flight || !read.threat)) {
    const above = "The ball is " + height(ball) + " high.";
    const board = flight?.bounces.find(b => b.surface === "back wall");
    const wing = Math.abs(ball[0]) > 3050;
    if (me.p[2]! > 180 && (Math.abs(me.p[0]) > 3800 || Math.abs(me.p[1]) > 4850))
      return finish("Read the wall", "Drive along the wall while the ball stays close. Turn down if it comes away.",
        "You are high beside the wall. " + above, "Check the middle before jumping off the wall.");
    if (me.p[2]! > 180 && clean && ours && ours.mode === "aerial") {
      const delta = ours.p.map((v, i) => v! - me.p[i]!);
      const reach = Math.hypot(...delta);
      const offAxis = pose && reach > 200 &&
        pose.nose.reduce((sum, n, i) => sum + n * delta[i], 0) / reach < 0.75;
      const aim = offAxis ? "Your momentum can carry you into the ball. Save boost while your nose points away." :
        "Keep your nose on the ball. Make a small adjustment toward its path.";
      return finish("Finish the aerial", aim, when => "Your current flight could meet it " + when + ".",
        "If you miss, land facing the next play.", "strike");
    }
    if (me.p[2]! > 180) return finish("Line up the landing",
      "Point your wheels down and land facing the play. Keep enough boost to turn back.",
      "You are already airborne. " + above, "Check the nearest car before you land.");
    if (board && sign * board.p[1] < 0 && (inside || !backup))
      return finish("Protect the backboard rebound",
        "Come across the goal from the far post. Face the rebound and clear toward the side.",
        "The ball could come off your back wall " + seconds(board.t) + ".",
        "If your teammate takes the wall, cover the shot below them.", "cover");
    if (mate && mate.p[2]! > 245 && contactDistance(mate.p, ball) + 300 < mine)
      return finish("Let your teammate finish the aerial",
        backup ? "Wait outside the challenge for their pass or the rebound." :
          "Stay behind their flight. Turn back inside to cover a blocked shot.",
        "Your teammate is airborne and closer to the ball.", giveRoom, backup ? "wide" : "cover");
    if (depth > 1250 && (wing || board) && backup)
      return finish("Wait for the center", "Hold outside the goal area. Turn in as the ball comes off the wall.",
        board ? "The ball could come off their back wall " + seconds(board.t) + "." :
          "The ball is high on the wing and you have cover.", "If a defender wins the wall, turn back.", "wide");
    if (r.who === "opponent" && r.enemy && r.enemy.t < 1400)
      return finish("Cover the aerial touch", "Face their flight from your goal side. Stay down for the block.",
        "They could reach the high ball " + seconds(r.enemy.t) + ".",
        "Follow their touch if they redirect it. Move in if they miss.", "cover");
    if (depth < -1200 && !backup && !highest)
      return finish("Guard the far post", "Turn out from the far post so you can see both the ball and the next shot.",
        "The ball is above your end and nobody else is covering the middle.",
        "Leave the post when the shot or a loose ball gives you a clear line.", "cover");
    const bounce = flight?.bounces[0];
    return finish("Cover the drop", "Turn toward the landing area from your goal side. Save boost for the next touch.",
      bounce ? "The ball could hit the " + bounce.surface + " " + seconds(bounce.t) + "." :
        "The ball is " + height(ball) + " high." + (low ? " You have " + me.boost + " boost." : ""),
      "Go up only if you can beat the next challenger.", "cover");
  }
  if (highest && behind > 0 && !read.closing && !read.threat && !escaping && theirGap > mine + 500 &&
    (towards >= -450 || mine < 650) && r.who !== "opponent" && r.who !== "contested") {
    const chasing = towards > 1100;
    return finish(chasing ? "Follow the ball upfield" : "Close the gap under control",
      chasing ? "Follow the same line. Save your last boost for the next turn." :
        "Drive up behind the ball. Ease off as you get close enough to take a touch.",
      "You are " + distance(me.p, ball) + " away. " + defender, free, "carry");
  }
  if (r.who === "opponent" || !backup || read.closing || read.threat || habit?.kind === "follow")
    return finish(inside ? "Delay the attack" : "Recover through the middle",
      inside ? cover : "Turn back inside the ball’s path. Face the attacker once you are between them and goal.",
      r.enemy && r.who === "opponent" ? "An opponent could reach it first " + seconds(r.enemy.t) + "." :
        read.buildup?.lostCover ? "Your cover just moved up." : defender,
      "Close the gap when the ball gets away from the attacker.", "cover",
      habit?.kind === "follow" ? habit : undefined);
  return finish("Stay available", "Keep a passing angle and leave room for your teammate to turn.",
    "You have cover behind the ball. " + defender, "Move in when the ball comes loose.", "wide");
}

type Prior = { history: LearnedGame[]; identities: ReadonlyMap<string, string> };

export function livePlayReads(players: Player[], frames: Frame[], events: Event[], size: number | null,
  sampleMs: number, touches: TouchReview[], predictMotion?: MotionPredictor, prior?: Prior): LiveRead[] {
  if (!validRoleSize(size) || !(sampleMs > 0 && sampleMs <= 1000) || frames.length < 2) return [];
  const roster = new Map(players.map(p => [p.id, p]));
  if (roster.size !== players.length) return [];
  const readers = players.filter(p => p.linked && p.tracked !== false && p.team != null)
    .map(p => ({ moments: [] as Moment[], playerId: p.id,
      practice: prior?.identities.has(p.id)
        ? practiceRead(prior.history, prior.identities.get(p.id)!, size) : undefined,
      side: p.team!,
      touches: touches.find(row => row.playerId === p.id)?.touches ?? [] }));
  if (!readers.length) return [];
  const habits = createPlayerReads(players, frames, events, size, sampleMs);
  const play = measuredPlay(frames, events, roster, size, sampleMs);
  // Personal BallHit events live in the touch ledger. Their timestamps
  // matter to the velocity estimate even when no visible marker was emitted.
  const ordered = [...events, ...touches.flatMap(row => row.touches
    .map(hit => ({ label: "Touch", t: hit.t })))].sort((a, b) => a.t - b.t);
  let cursor = 0;
  for (const [i, frame] of frames.entries()) {
    if (!play.playing[i]) continue;
    const previous = frames[i - 1], t = frame.t;
    while (cursor < ordered.length && ordered[cursor].t <= previous.t) cursor++;
    const recent = [];
    for (let k = cursor; k < ordered.length && ordered[k].t <= t; k++) recent.push(ordered[k]);
    const flight = predictBallFlight([previous, frame], recent);
    let j = i;
    while (play.playing[j] && t - frames[j].t < 1000) j--;
    const drivers: Driver[] = [];
    for (const car of frame.cars) {
      const estimate = t - frames[j].t === 1000 ? predictMotion?.(frames[j], frame, roster, car.id) : undefined;
      const d = driver(car, previous, t, estimate);
      if (d) drivers.push(d);
    }
    if (drivers.length !== frame.cars.length) continue;
    // The marker review can examine consequences. Give the proposed play
    // only the approach up to this tick, even when the replay continues.
    const approach = frames.slice(j, i + 1);
    const arrivals = flight ? drivers.flatMap(d => arrival(d, flight) ?? []).sort((a, b) => a.t - b.t) : [];
    const interrupted = recent.some(e => /touch|shot/i.test(e.label));
    const field = { arrivals, drivers, flight, interrupted, roster, t };
    for (const row of readers) {
      const id = row.playerId, side = row.side;
      const now = roleSituation(frame, roster, id, side, size);
      if (!now) continue;
      const hits = row.touches.filter(h => h.t >= approach[0].t && h.t <= t);
      const read = readSituation(approach, t, roster, id, side, size, hits);
      read.buildup = play.buildup(i, id, side);
      const trend = [...now.team, ...now.opponents].map(c => habits(t, c.id, id))
        .filter((x): x is PlayerRead => !!x).sort((a, b) => b.count - a.count)[0];
      const moment = choose(field, now, read, side, trend);
      if (row.practice && !trend && !interrupted && !read.threat && !flight?.goal && !read.secondChallenge) {
        let k = i;
        while (play.playing[k] && t - frames[k].t < 500) k--;
        const before = roleSituation(frames[k], roster, id, side, size);
        const role = reviewContext(frame, roster, id, side, size)?.role;
        const sign = side ? -1 : 1;
        const scenario = before && situation(before, now, sign);
        const compatible = scenario === "onBall" ? read.space && moment.approach === "carry" :
          moment.approach === "cover" || moment.approach === "wide";
        if (before && scenario && role && compatible && t - frames[k].t >= 450) {
          const reminder = row.practice({ buildup: read.buildup?.vector, role, scenario,
            state: decisionState(before, now, sign, (t - frames[k].t) / 1000) });
          if (reminder) {
            moment.why += " " + reminder.evidence;
            moment.watch = reminder.cue;
          }
        }
      }
      row.moments.push(moment);
    }
  }
  return readers.filter(r => r.moments.length).map(({ playerId, moments }) => ({ moments, playerId }));
}
