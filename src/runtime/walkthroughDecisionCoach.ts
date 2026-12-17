import type { Point, WalkthroughCoachEvent as Event, WalkthroughCoachFrame as Frame,
  WalkthroughCoachPlayer as Player, WalkthroughSuggestion as Note } from "./walkthroughCoaching";
import { measuredPlay } from "./walkthroughMeasuredPlay";
import { contactDistance as distance } from "./walkthroughPressure";
import { explainRoles, goalLaneOffset, nearGround, reviewContext, roleSituation, validRoleSize,
  type ReplayRole, type RoleWorkup } from "./walkthroughRoles";
import type { ReviewableClip } from "./walkthroughRoleAnalysis";
import type { WalkthroughTimeline } from "./walkthroughTimeline";
import { illustrateDecisions } from "./walkthroughIllustrations";
import { reviewSequences } from "./walkthroughSequences";
import type { Situation } from "./walkthroughSituation";
import type { TouchReview } from "./walkthroughTouches";
import type { LiveRead } from "./walkthroughPlayForecast";

export type DecisionCoach = {
  title: string;
  why: string;
  action: string;
  checkpoint: string;
  observed?: string;
  relatedAt?: number;
};

type Field = NonNullable<ReturnType<typeof roleSituation>>;
type Car = Field["me"];
const metres = (d: number) => Number((Math.abs(d) / 100).toFixed(1)) + " m";
const seconds = (ms: number) => Number((ms / 1000).toFixed(2)) + " s";
const closest = (cars: Car[], ball: Point) => cars.reduce((a, b) => distance(a.p, ball) <= distance(b.p, ball) ? a : b);
const from = (cars: Car[], car: Car) => cars.find(c => c.id === car.id)!;
const planar = (a: Point, b: Point) => Math.hypot(a[0] - b[0], a[1] - b[1]);

// The cue is deliberately built without a future frame, goal, next touch,
// or success label. Check the actual response separately below.
function plan(note: Note, prior: Field, now: Field, sign: number, dt: number,
  scene: Situation): DecisionCoach | undefined {
  const { me, ball, team, opponents } = now;
  const role = note.context?.role, tip = role && note.roleWorkup?.[role];
  const choice = note.tactic ?? note.decision ?? tip?.decision;
  const enemy = closest(opponents, ball), mate = team.length ? closest(team, ball) : undefined;
  const theirs = distance(enemy.p, ball), mine = distance(me.p, ball);
  const behind = (ball[1] - me.p[1]) * sign;
  const cover = team.filter(c => nearGround(c.p) && (ball[1] - c.p[1]) * sign >= 550 &&
    goalLaneOffset(c.p, ball, sign) <= 1100);
  const depth = sign * ball[1], away = Math.abs(ball[0]) > 2150;
  const nearest = `The closest opponent was ${metres(theirs)} from the ball.`;
  const noBackup = team.length > 0 && !cover.length;
  const lowBoost = me.boost != null && me.boost <= 12;
  const safety = scene.buildup?.lostCover ? "Your cover had just moved up." :
    noBackup ? "No teammate was covering the middle behind the ball." :
    cover.length ? `You had cover ${metres((ball[1] - closest(cover, ball).p[1]) * sign)} behind the ball.` : "";
  const target = note.options[0]?.target;
  const result = (title: string, why: string, action: string, checkpoint: string) =>
    ({ action, checkpoint, title, why: why.trim() });
  const race = `You were ${metres(mine)} from the ball and the closest opponent was ${metres(theirs)} away.`;
  const firstTouch = "Pause at the next touch. Could you reach the ball again before the challenger?";
  if (choice === "adapt" && scene.adjustment) {
    const read = scene.adjustment;
    return result(read.title, [read.evidence.at, read.cue].join(" "), read.compare,
      "Freeze the play when your teammate turns. Which of you can still intercept a clear through the middle?");
  }
  if (choice === "cover" || (!note.tactic && scene.threat && !scene.intervention)) {
    const clock = scene.goalSeconds
      ? ` At that speed it could reach the goal line in ${seconds(scene.goalSeconds * 1000)}.` : "";
    return result("Cut off the shot line", `The ball was moving toward your net.${clock}`,
      target ? `Cut inside to the marked spot ${metres(planar(me.p, target.p))} away. Turn into the shot as you arrive.`
        : "Get between the ball and the open part of the net. Face the shot so a block can go wide.",
      "Pause as the ball reaches the box. Is your car covering the gap between the ball and the near post?");
  }
  if (choice === "shot") {
    const range = planar(ball, [0, sign * 5120, 0]);
    return result("Use the shooting lane", `The ball was ${metres(range)} from goal with a clear line. ${nearest}`,
      "Strike through the center of the ball while the lane is open. If the defender cuts across, take a short touch.",
      "Compare the angle before and after your approach. Does a defender cross the shooting line before contact?");
  }
  if (choice === "control" && scene.closing) {
    const closing = opponents.filter(c => distance(c.p, ball) < distance(from(prior.opponents, c).p, prior.ball) - 80);
    const challenger = closing.length ? closest(closing, ball) : enemy;
    const d = distance(challenger.p, ball), was = distance(from(prior.opponents, challenger).p, prior.ball);
    const gap = was - d > 100 ?
      `A defender closed from ${metres(was)} to ${metres(d)} from the ball in ${seconds(dt)}.` : race;
    const central = Math.abs(challenger.p[0]) + 350 < Math.abs(ball[0]);
    return result(scene.secondChallenge ? "Beat the second challenge" : "Protect your next touch", gap,
      central && Math.abs(ball[0]) < 3250
        ? "The challenge is coming from inside. Nudge the ball toward the side wall and follow it to block the return."
        : "Put your car between the challenger and the ball. If they arrive with you, stay low and take the block.",
      "Pause as the challenger arrives. Is the ball still close enough for you to block their touch?");
  }
  if (choice === "control" && scene.space) {
    const was = distance(from(prior.opponents, enemy).p, prior.ball);
    const reason = scene.opponentRetreat
      ? theirs - was > 100
        ? `The nearest defender backed off from ${metres(was)} to ${metres(theirs)} in ${seconds(dt)}.`
        : `The nearest defender was moving away, ${metres(theirs)} from the ball. You were ${metres(mine)} away.`
      : `You were ${metres(mine)} from the ball with room to turn. ${nearest}`;
    const breakout = depth < -1400 && (scene.buildup?.vector[5] ?? 0) >= 0.25;
    if (scene.buildup?.lostCover || noBackup || !team.length)
      return result(scene.buildup?.lostCover ? "Carry while your cover recovers" : "Keep the next touch in reach",
        reason + " " + safety, away
          ? "Carry up the side. Keep the ball between your car and the wall so a challenge stays away from the middle."
          : "Ease off before contact so you can block a counter if the defender turns in.", firstTouch);
    if (lowBoost) return result(`Keep the ball with ${me.boost} boost`, reason,
      "Match the ball’s speed with throttle. Take pads on your line and save boost for the defender’s turn.",
      "Watch the next pad. Could you collect it and still stay within one touch of the ball?");
    const push = Math.max(0, sign * (ball[1] - prior.ball[1]));
    return result(breakout ? "Turn the clearance into a carry" : away ? "Use the space along the wall" :
      scene.opponentRetreat ? "Carry into the space they left" : "Take the open ground",
      reason + " " + safety, push > 500
        ? `The ball moved ${metres(push)} upfield in ${seconds(dt)}. Soften your touch as you catch up.`
        : away ? "Touch up the wall side. Turn infield once the defender gives up the inside lane."
          : "Take one controlled touch upfield. Watch for the defender’s turn before you accelerate again.",
      firstTouch);
  }
  if (choice === "contain" || choice === "contest") {
    const offset = goalLaneOffset(me.p, ball, sign);
    const contest = choice === "contest" && mate && distance(mate.p, ball) < 850;
    const reason = contest ? `Your teammate and the nearest opponent were ${metres(distance(mate.p, ball))} and ` +
      `${metres(theirs)} from the ball. You were ${metres(mine)} away.` : race;
    const line = behind > 300 && offset < 800;
    const title = contest ? "Cover the loose ball" : line ? "Keep the shot in front of you" : "Recover inside first";
    return result(title, reason,
      contest ? "Let your teammate challenge. Wait goal-side of the block and turn upfield if it spills free."
        : !line ? "Get between the ball and your net. Turn with the attacker once you can cover a direct shot."
        : "Match the attacker’s speed. Close the gap when their touch runs ahead, or block immediately if they shoot.",
      line ? "Use the top-down view. Can you still cover a straight shot when the attacker takes the next touch?"
        : "Pause when you get goal-side. Could you have turned sooner without leaving the shot open?");
  }
  if ((choice === "support" || choice === "outlet") && mate) {
    const width = Math.abs(mate.p[0] - me.p[0]);
    return result(width < 850 ? "Move out of your teammate’s line" : "Keep a passing angle open",
      `You were ${metres(distance(mate.p, me.p))} from your teammate, ${metres(width)} across the field. ${nearest}`,
      noBackup ? "Offer a sideways pass from behind the ball. Keep the middle within reach if the pass is blocked."
        : "Face the play from a separate lane. Check the nearest opponent before moving ahead of the ball.",
      "Trace the passing lane on the map. Could one defender block the pass and challenge your teammate?");
  }
  if (choice === "rotate" || choice === "backPost") {
    const off = choice === "backPost";
    const why = off ? `The ball was ${metres(Math.abs(ball[0]))} off center in your end. ${nearest}` :
      `You were ${metres(behind)} ahead of the ball. ${nearest}`;
    const turn = off ? "Enter from the post opposite the ball. Face across the goal so you can cover a shot or a pass."
      : team.length ? "Turn outside the challenge. Rejoin from the goal side so your teammate can commit."
        : "Turn inside the ball’s path and get between it and your net before challenging again.";
    return result(note.title, why, lowBoost ? turn + ` With ${me.boost} boost, take only pads on the way back.` : turn,
      "Pause at the end of the turn. Are you facing the next play with a clear route to goal?");
  }
  if (choice === "challenge") return result(note.title, race,
    cover.length ? "Cut across the ball’s path while you’re closer. Angle the touch away from the defender."
      : "Approach from the goal side. Take the ball if you’re still first. Stay grounded so you can turn back.",
    "Pause where the projected routes meet the ball. Could the nearest opponent arrive before your touch?");
  if (note.kind === "execution" && target) {
    const air = choice === "aerial" || choice === "jump";
    return result(note.title, `The marked point was ${metres(planar(me.p, target.p))} away across the field` +
      (air && target.p[2] != null ? ` and ${metres(target.p[2])} high.` : "."),
      note.detail, air ? "Use the 3D view to compare your takeoff and height with the ball at the projected contact."
        : "Compare your exit angle on both routes. Can you recover if the next touch goes against you?");
  }
  // In a role example with no clear tactical winner, use a measured
  // checkpoint for the existing conditional advice. Do not invent a route.
  if (tip && !note.tactic) {
    if (ball[2]! > 480) return result(tip.title, `The ball was ${metres(ball[2]!)} high. ${race}`, tip.compare,
      "Watch the 3D view. Can you reach the landing spot first, or do you need to cover the bounce?");
    if (scene.teammateControl && mate) return result(tip.title,
      `Your teammate was ${metres(distance(mate.p, ball))} from the ball. ${nearest}`, tip.compare,
      "Pause when your teammate turns. Could you reach a blocked pass without crossing their recovery path?");
    if (tip.decision === "control" && scene.intervention) return result(tip.title, race, tip.compare,
      "Pause at the next bounce. Can you turn back if the other player reaches it first?");
  }
}

// Compare measured first beats, including successful execution. Distance to
// the ball alone cannot tell us who touched it or whether a pass was intended.
function response(now: Field, after: Field, sign: number, dt: number, note: Note, scene: Situation) {
  const d = distance(after.me.p, after.ball), initial = distance(now.me.p, now.ball);
  const advance = (after.ball[1] - now.ball[1]) * sign;
  const progress = (after.me.p[1] - now.me.p[1]) * sign;
  const when = `After ${seconds(dt)}, `;
  if (scene.space && initial < 500 && nearGround(after.ball)) {
    if (d < 500 && progress >= 300 && advance >= 300) {
      const cleared = after.opponents.every(c => distance(c.p, after.ball) > d + 550);
      const fact = when + `the ball had advanced ${metres(advance)} and you were ${metres(d)} away.`;
      return cleared ? fact + " You were still closer than every opponent." : fact;
    }
    if (d - initial > 550) {
      const ally = after.team.length && closest(after.team, after.ball);
      if (ally && distance(ally.p, after.ball) < 480)
        return when + `a teammate was ${metres(distance(ally.p, after.ball))} from the ball. Was there a pass on?`;
      return when + `your gap to the ball grew from ${metres(initial)} to ${metres(d)}.`;
    }
  }
  if (note.recordedChoice) return note.recordedChoice;
  const target = note.options[0]?.target?.p;
  if (target && !note.options[0].illustrated) {
    const gain = planar(now.me.p, target) - planar(after.me.p, target);
    if (Math.abs(gain) > 300)
      return when + `you were ${metres(gain)} ${gain > 0 ? "closer to" : "farther from"} the marked spot.`;
  }
  if (Math.abs(progress) >= 350)
    return when + `you moved ${metres(progress)} ${progress > 0 ? "upfield" : "toward your goal"} ` +
      `and were ${metres(d)} from the ball.`;
}

// Match the endpoint and elapsed time exactly. An interpolated replay frame,
// a later bounce, or a near miss cannot establish a touch-weight comparison.
function touchCheck(note: Note, coach: DecisionCoach, after: Field | undefined, t: number) {
  if (note.options.length !== 2) return;
  const ends = note.options.map(o => o.illustrated && o.contactAt != null && o.path.at(-1));
  const [a, b] = ends;
  if (!a || !b || a.t !== b.t) return;
  const short = planar(a.car, a.ball), long = planar(b.car, b.ball);
  if (long - short < 300) return;
  coach.checkpoint = `The harder touch adds about ${metres(long - short)} between car and ball in the preview. ` +
    "Could you still beat the nearest defender to a second touch?";
  if (a.t !== t || !after || !nearGround(after.ball) || !nearGround(after.me.p)) return;
  const actual = planar(after.me.p, after.ball);
  const match = Math.abs(actual - short) < 180 ? "Your spacing was close to the soft touch." :
    Math.abs(actual - long) < 180 ? "Your spacing was close to the harder touch." : "";
  if (match) coach.observed = [coach.observed, match].filter(Boolean).join(" ");
}

export function coachDecisions(players: Player[], frames: Frame[], events: Event[], size: number | null,
  sampleMs: number, notes: Note[], touches: TouchReview[] = [], reads: LiveRead[] = []) {
  if (!validRoleSize(size) || sampleMs <= 0 || sampleMs > 1000) return;
  const roster = new Map(players.map(p => [p.id, p]));
  const play = measuredPlay(frames, events, roster, size, sampleMs);
  const index = new Map(frames.map((f, i) => [f.t, i]));
  const previous = new Map<string, number>();
  for (const note of [...notes].sort((a, b) => a.t - b.t)) {
    const id = note.playerId, player = roster.get(id), side = player?.team, i = index.get(note.t);
    if (!player?.linked || side == null || !i || !play.playing[i]) continue;
    let j = i;
    while (play.playing[j] && note.t - frames[j].t < 800) j--;
    const dt = note.t - frames[j].t;
    if (dt < 450) continue;
    const prior = roleSituation(frames[j], roster, id, side, size);
    const now = roleSituation(frames[i], roster, id, side, size);
    if (!prior || !now) continue;
    const scene = play.at(i, id, side, touches.find(r => r.playerId === id)?.touches, true);
    const sign = side ? -1 : 1;
    const moment = reads.find(r => r.playerId === id)?.moments.find(m => m.t === note.t);
    let coach = plan(note, prior, now, sign, dt, scene);
    const role = note.context?.role;
    const topic = note.tactic ?? note.decision ?? (role && note.roleWorkup?.[role]?.decision);
    // An execution review measures an already chosen manoeuvre. Keep its
    // recorded comparison separate from the live decision at the same time.
    if (moment && note.kind === "decision" && (moment.forecast || !coach)) {
      coach = { action: moment.action, checkpoint: moment.watch, title: moment.title, why: moment.why };
      note.title = moment.title;
      if (moment.forecast) {
        note.forecast = moment.forecast;
        // Only compare the older soft and hard touch previews when the
        // moving-ball read still recommends keeping possession.
        if (topic !== "control" || moment.approach !== "carry" || moment.forecast.play) note.options = [];
      }
    }
    if (!coach) continue;
    if (topic) {
      const key = JSON.stringify([id, role, topic]);
      const last = previous.get(key);
      if (last != null && note.t - last >= 4000) coach.relatedAt = last;
      previous.set(key, note.t);
    }
    let k = i;
    while (play.playing[k + 1] && frames[k + 1].t - note.t <= 1200 && frames[k].t - note.t < 1000) k++;
    const next = roleSituation(frames[k], roster, id, side, size);
    if (next && frames[k].t - note.t >= 450) {
      coach.observed = response(now, next, sign, frames[k].t - note.t, note, scene);
    }
    if (scene.space && topic === "control" && !note.forecast) touchCheck(note, coach, next, frames[k].t);
    note.coach = coach;
  }
}

// Reuse the main review for an exact marker. Additional role and last-back
// examples get the same checks without becoming extra learning observations.
export function illustrateReview(report: ReturnType<WalkthroughTimeline["finish"]>, frames: Frame[], events: Event[],
  reads: LiveRead[] = []) {
  const { players, teamSize, sampleMs, suggestions, touchQuality, roleAnalysis, lastBack } = report;
  if (!validRoleSize(teamSize) || sampleMs <= 0 || sampleMs > 1000) return;
  const roster = new Map(players.map(p => [p.id, p]));
  const play = measuredPlay(frames, events, roster, teamSize, sampleMs);
  const index = new Map(frames.map((f, i) => [f.t, i]));
  const clips = new Map<ReviewableClip, Note>();
  function add(clip: ReviewableClip, playerId: string, role: ReplayRole, workup?: RoleWorkup) {
    const i = index.get(clip.t), side = roster.get(playerId)?.team;
    if (!i || side == null || !play.playing[i]) return;
    const context = reviewContext(frames[i], roster, playerId, side, teamSize);
    if (context?.role !== role || suggestions.some(n => n.playerId === playerId && n.t === clip.t &&
      n.context?.role === role)) return;
    const roleWorkup = workup ?? explainRoles(frames[i], roster, playerId, side, teamSize,
      play.at(i, playerId, side, touchQuality.find(p => p.playerId === playerId)?.touches, true));
    const tip = roleWorkup?.[role];
    if (!tip) return;
    clips.set(clip, { context, detail: tip.cue, evidence: clip.evidence, kind: "decision", options: [],
      playerId, roleWorkup, t: clip.t, title: tip.title });
  }
  for (const row of roleAnalysis) for (const group of row.groups) for (const clip of group.examples)
    add(clip, row.playerId, group.role, clip.roleWorkup);
  for (const row of lastBack) for (const clip of row.examples) add(clip, row.playerId, "last");
  const extras = [...clips.values()];
  if (extras.length) reviewSequences(players, frames, events, teamSize, sampleMs, [], extras, false);
  illustrateDecisions(players, frames, events, teamSize, sampleMs, [...suggestions, ...extras]);
  coachDecisions(players, frames, events, teamSize, sampleMs, suggestions, touchQuality, reads);
  if (extras.length) coachDecisions(players, frames, events, teamSize, sampleMs, extras, touchQuality, reads);
  for (const [clip, { coach, forecast, options, sequence }] of clips)
    if (coach || options.length) clip.review = { coach, forecast, options, sequence };
}
