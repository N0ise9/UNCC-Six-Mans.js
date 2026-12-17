import type {
  Point, WalkthroughCoachEvent, WalkthroughCoachFrame, WalkthroughCoachPlayer, WalkthroughSuggestion,
} from "./walkthroughCoaching";
import {
  explainRoles, goalLaneOffset, nearGround, type ReplayRole as Role, type reviewRotations, roleSituation,
  type RoleWorkup, uncoveredDefender, validRoleSize,
} from "./walkthroughRoles";
import { contactDistance, hasContestedTouch, holdForNextTouch } from "./walkthroughPressure";
import { measuredPlay, phaseBoundary } from "./walkthroughMeasuredPlay";
import type { Situation } from "./walkthroughSituation";
import type { TouchReview } from "./walkthroughTouches";

type Event = { t: number; label: string; playerId?: string };
type Car = WalkthroughCoachFrame["cars"][number];
type Roster = ReadonlyMap<string, WalkthroughCoachPlayer>;
type State = NonNullable<ReturnType<typeof roleSituation>>;
type Scenario =
  "onBall" | "underPressure" | "opponentCarry" | "looseBall" | "aerial" |
  "attackingSupport" | "contestedSupport" | "defensiveCover" | "protectCounter";
type Choice =
  "shot" | "aerialApproach" | "advancedWithBall" | "closedDown" | "stayedAvailable" |
  "movedIntoPlay" | "droppedBack" | "heldGoalSide" | "boostGain" | "unclear";
type Outcome = "teamGoal" | "opponentGoal" | "teamShot" | "opponentShot" |
  "ballAdvanced" | "ballRetreated" | "similarTerritory" | "unobserved";
export type ReviewableClip = {
  review?: Pick<WalkthroughSuggestion, "coach" | "options" | "sequence" | "forecast">;
  t: number;
  evidence: Situation["evidence"];
};
type Clip = ReviewableClip & {
  choice: Choice;
  outcome: Outcome;
  outcomeMs: number;
  roleWorkup?: RoleWorkup;
};
type Group = {
  afterChoice: Partial<Record<Choice, Partial<Record<Outcome, number>>>>;
  choices: Partial<Record<Choice, number>>;
  examples: Clip[];
  opportunities: number;
  outcomes: Partial<Record<Outcome, number>>;
  role: Role;
  scenario: Scenario;
};
type Agenda = ReturnType<typeof reviewRotations>;
const distance = (a: Point, b: Point) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const nearest = (cars: Car[], ball: Point) => Math.min(...cars.map(c => contactDistance(c.p, ball)));

function identify(s: State, role: Role, sign: number): Scenario | undefined {
  const my = contactDistance(s.me.p, s.ball), ally = nearest(s.team, s.ball), foe = nearest(s.opponents, s.ball);
  const onBallRole = role === "first" || role === "solo";
  const depth = s.ball[1] * sign;
  if (my > (role === "last" ? 4700 : 3100)) return;
  const height = s.ball[2]!;
  if (height > 500 && my < 2100 && role !== "last") return "aerial";
  if (height > 350) return;
  if ((role === "support" || role === "last" && s.team.length === 1) &&
      my < 2500 && hasContestedTouch(ally, foe)) {
    return "contestedSupport";
  }
  if (onBallRole && my < 460 && my + 220 < ally) return foe < 850 ? "underPressure" : "onBall";
  if (foe < 420 && foe + 350 < Math.min(my, ally) && my < 2450) {
    return onBallRole ? "opponentCarry" : "defensiveCover";
  }
  if (Math.min(my, ally, foe) > 560 && my < 1800 && role !== "last") return "looseBall";
  if (!onBallRole && ally < 650 && ally + 350 < my) {
    if (role === "support" && my < 2500) return "attackingSupport";
    if (role === "last" && depth > 650) return "protectCounter";
  }
  if (role === "last" && depth < -800 && my < 2650) return "defensiveCover";
  return undefined;
}

function action(s: State, after: State[], role: Role, scenario: Scenario, sign: number, shot: boolean): Choice {
  if (shot) return "shot";
  const initialDist = distance(s.me.p, s.ball);
  const recent = after.slice(0, Math.ceil(after.length * 0.65));
  const last = recent.at(-1) ?? s;
  const approached = recent.some(n => distance(n.me.p,s.ball) < initialDist - 400 &&
    distance(n.me.p,n.ball) < initialDist - 380);
  const nz = s.me.p[2]!;
  if (scenario === "aerial" && recent.some(n => n.me.p[2]! >= Math.max(nz + 220, 320) &&
    distance(n.me.p,n.ball) <= initialDist + 180)) return "aerialApproach";
  if ((scenario === "onBall" || scenario === "underPressure") && recent.some(n =>
    (n.me.p[1] - s.me.p[1]) * sign > 600 && (n.ball[1] - s.ball[1]) * sign > 540 &&
    contactDistance(n.me.p,n.ball) < 550)) return "advancedWithBall";
  if (s.me.boost != null && recent.some(n => n.me.boost != null && n.me.boost - s.me.boost! >= 24)) return "boostGain";
  const depth = (last.me.p[1] - s.me.p[1]) * sign;
  if (approached) return role === "first" || role === "solo" ? "closedDown" : "movedIntoPlay";
  if (depth < -570) return "droppedBack";
  const goalSide = [s, ...recent].every(n => (n.ball[1] - n.me.p[1]) * sign > 380 &&
    goalLaneOffset(n.me.p, n.ball, sign) < 1100);
  if ((role === "last" || role === "solo") && goalSide && recent.length) return "heldGoalSide";
  const band = recent.filter(n => {
    const d = distance(n.me.p,n.ball);
    return d >= 650 && d <= 2700;
  });
  if (role === "support" && recent.length && band.length / recent.length >= 0.75) return "stayedAvailable";
  return "unclear";
}

function outcome(s: State, last: State, events: Event[], roster: Roster, side: 0 | 1, sign: number): Outcome {
  const goal = events.find(e=>e.label === "Blue goal" || e.label === "Orange goal");
  if (goal) return (goal.label === "Blue goal" ? 0 : 1) === side ? "teamGoal" : "opponentGoal";
  for (const e of events) {
    if (!/^shot$/i.test(e.label) || !e.playerId) continue;
    const who = roster.get(e.playerId)?.team;
    if (who !== null && who !== undefined) return who === side ? "teamShot" : "opponentShot";
  }
  const dy = (last.ball[1] - s.ball[1]) * sign;
  return dy > 950 ? "ballAdvanced" : dy < -950 ? "ballRetreated" : "similarTerritory";
}

// Scan the match independently of which moments were selected for visual coaching.
// Require sustained role evidence and a short uninterrupted clip. Count episodes,
// not frames; a prolonged press or support run is not dozens of opportunities.
export function analyzeRoleDecisions(players: WalkthroughCoachPlayer[], frames: WalkthroughCoachFrame[],
  events: Event[], slots: Agenda, teamSize: number | null, sampleMs: number, touchQuality: TouchReview[] = []) {
  if (!validRoleSize(teamSize) || sampleMs <= 0 || sampleMs > 1000) return [];
  const roster = new Map(players.map(player=>[player.id,player]));
  const play = measuredPlay(frames, events, roster, teamSize, sampleMs);
  const suffix = Math.ceil(2200 / sampleMs), pre = Math.ceil(500 / sampleMs);
  const ordered = [...events].sort((a,b)=>a.t-b.t);
  const lastT = frames.at(-1)?.t ?? 0;
  return slots.flatMap(row=>{
    const side = roster.get(row.playerId)?.team;
    if (side === null || side === undefined) return [];
    const sign = side === 0 ? 1 : -1, id = row.playerId;
    const touches = touchQuality.find(p => p.playerId === id)?.touches ?? [];
    const runs: Map<string, Group> = new Map();
    const snapshots = frames.map(f=>roleSituation(f,roster,id,side,teamSize));
    let k = 0, m = 0, lastEpisode = -Infinity, activeKey = "", lastSeen = -Infinity, lastTest = -Infinity;
    for (let i = pre; i < frames.length; i++) {
      const now = frames[i], t = now.t;
      while (k < row.spans.length && row.spans[k].end <= t) k++;
      while (m < ordered.length && ordered[m].t <= frames[i-pre].t) m++;
      const span = row.spans[k], start = snapshots[i];
      if (!span || span.t > frames[i-pre].t || !start || t - span.t < Math.max(700, sampleMs * 2)) continue;
      const role = span.role;
      if ((teamSize === 1) !== (role === "solo") || teamSize === 2 && role === "support") continue;
      const scenario = identify(start,role,sign);
      if (!scenario) continue;
      const key = role + "/" + scenario;
      const sameEpisode = activeKey === key && t - lastSeen <= 2200;
      if (sameEpisode) { lastSeen = t; continue; }
      if (t - lastEpisode < 2400 || t - lastTest < 220) continue;
      lastTest = t;
      const prior = snapshots[i-pre];
      if (!prior || identify(prior,role,sign) !== scenario) { activeKey = ""; continue; }
      const nearby: Event[] = [];
      for (let j=m; j<ordered.length && ordered[j].t<=t+3000; j++) nearby.push(ordered[j]);
      if (nearby.some(e=>phaseBoundary.test(e.label) && e.t <= t)) { activeKey = ""; continue; }
      const following: State[] = [];
      let end = i;
      for (let j=i-pre+1; j <= Math.min(i+suffix, frames.length-1); j++) {
        const a = snapshots[j];
        if (!a || !play.linked[j]) {
          if (j <= i) end = -1;
          break;
        }
        if (j > i) { following.push(a); end=j; }
      }
      if (end < 0 || (end < i+suffix && frames[end].t - t < 850)) { activeKey = ""; continue; }
      activeKey = key;
      lastSeen = t;
      lastEpisode = t;
      const boundary = nearby.find(e=>e.t > t && phaseBoundary.test(e.label));
      const witnessedGoal = boundary && /^(Blue|Orange) goal$/.test(boundary.label) &&
        boundary.t <= frames[end].t+sampleMs*1.6 && boundary.t <= lastT;
      const until = Math.min(t+3000,witnessedGoal ? boundary.t : frames[end].t,lastT);
      const observed = nearby.filter(e=>e.t >= t && e.t <= until);
      const shot = observed.find(e=>/^shot$/i.test(e.label) && e.playerId===id && e.t<=t+1900);
      const choice = action(start,following,role,scenario,sign,!!shot);
      const nextEvents = observed.filter(e=>e.t > (shot?.t ?? t));
      const then = until-t >= 1300
        ? outcome(start,following.at(-1)!,nextEvents,roster,side,sign) : "unobserved";
      const group: Group = runs.get(key) ??
        { afterChoice: {}, choices: {}, examples: [], opportunities: 0, outcomes: {}, role, scenario };
      group.opportunities++;
      group.choices[choice] = (group.choices[choice] ?? 0)+1;
      group.outcomes[then] = (group.outcomes[then] ?? 0)+1;
      const next = group.afterChoice[choice] ?? (group.afterChoice[choice] = {});
      next[then] = (next[then] ?? 0)+1;
      if (group.examples.length < 4 && (!group.examples.some(clip=>clip.choice===choice) ||
        group.examples.length < 2)) {
        const scene = play.at(i, id, side, touches);
        group.examples.push({
          choice, evidence: scene.evidence, outcome: then, outcomeMs: until-t,
          roleWorkup: explainRoles(now,roster,id,side,teamSize,scene), t,
        });
      }
      runs.set(key,group);
    }
    return runs.size ? [{ groups: [...runs.values()], playerId: id }] : [];
  });
}

// Specialized review of uncovered last-defender decisions.
type Decision = "challenge" | "shadow" | "unclear";
type Example = ReviewableClip & {
  decision: Exclude<Decision, "unclear">;
  cue: string;
  alternative: string;
  tradeoff: string;
  advanced: string;
  guide?: ReturnType<typeof holdForNextTouch>;
};
export type LastBackReport = {
  playerId: string;
  observedSeconds: number;
  opportunities: number;
  challenge: number;
  shadow: number;
  unclear: number;
  examples: Example[];
};
const orient = (p: Point, team: number): Point => [p[0], team === 0 ? p[1] : -p[1], p[2]];

/** Evaluate conservative position-based cues, not inferred intent or quality of outcome. */
export function reviewLastBack(
  players: WalkthroughCoachPlayer[], frames: WalkthroughCoachFrame[], events: WalkthroughCoachEvent[],
  teamSize: number | null, sampleMs: number, touchQuality: TouchReview[] = []
): LastBackReport[] {
  if (!validRoleSize(teamSize) || teamSize < 2 || sampleMs > 1000 || sampleMs <= 0) return [];
  const roster = new Map(players.map(p => [p.id, p]));
  const play = measuredPlay(frames, events, roster, teamSize, sampleMs);
  const { stops } = play;
  const chapters = frames.map(f => new Map(f.cars.map(c => [c.id, c.p])));
  const duration = Math.max(600, sampleMs);
  return players.filter(p => p.linked && p.team !== null).map(p => {
    const team = p.team as 0 | 1;
    const touches = touchQuality.find(row => row.playerId === p.id)?.touches ?? [];
    const report: LastBackReport = {
      challenge: 0, examples: [], observedSeconds: 0, opportunities: 0, playerId: p.id, shadow: 0, unclear: 0,
    };
    let coveredMs = 0, lastOpportunity = -Infinity, end = 1, boundary = 0;
    for (let i = 0; i < frames.length - 1; i++) {
      const frame = frames[i], gap = frames[i + 1].t - frame.t;
      if (!play.linked[i + 1] || !chapters[i].has(p.id)) continue;
      coveredMs += gap;
      if (frame.t - lastOpportunity < 6000) continue;
      const actor = chapters[i].get(p.id);
      if (!actor || !frame.ball || uncoveredDefender(frame, roster, team, teamSize) !== p.id) continue;
      const a = orient(actor, team), b = orient(frame.ball, team);
      const separation = distance(a, b), lineOffset = goalLaneOffset(a, b, 1);
      end = Math.max(end, i + 1);
      while (end < frames.length && frames[end].t < frame.t + duration) end++;
      if (end >= frames.length || frames[end].t - frame.t > 1600) continue;
      while (boundary < stops.length && stops[boundary] < frame.t - 1000) boundary++;
      if (boundary < stops.length && stops[boundary] <= frames[end].t) continue;
      const contiguous = play.linked.slice(i + 1, end + 1).every(Boolean);
      const later = chapters[end].get(p.id), laterBall = frames[end].ball;
      if (!contiguous || !later || !laterBall || !nearGround(later) || !nearGround(laterBall)) continue;
      const a1 = orient(later, team), b1 = orient(laterBall, team);
      const lineAfter = goalLaneOffset(a1, b1, 1);
      const towardBall = ((a1[0] - a[0]) * (b[0] - a[0]) + (a1[1] - a[1]) * (b[1] - a[1])) / separation;
      const decision: Decision = towardBall >= 350 && distance(a1, b1) <= separation - 250 &&
        (lineAfter >= Math.max(950, lineOffset + 350) || a1[1] >= b1[1] - 100) ? "challenge" :
        towardBall <= 180 && a1[1] <= b1[1] - 200 && lineAfter <= 850 ? "shadow" : "unclear";
      report.opportunities++;
      report[decision]++;
      lastOpportunity = frame.t;
      if (decision !== "unclear" && report.examples.filter(e => e.decision === decision).length <
          (decision === "challenge" ? 2 : 1)) {
        const lead = teamSize === 2 ? "Your partner was upfield and an opponent was near the ball."
          : "An opponent was near the ball and you were the only player covering the goal.";
        const scene = play.at(i, p.id, team, touches);
        const evidence = scene.evidence;
        // A later win of the ball is a consequence. Never replace the initial
        // defensive read with advice from a later position or a different role.
        const follow = play.at(end, p.id, team, touches);
        if (follow.space && !scene.space)
          evidence.after = [evidence.after, "You then had space to take the ball upfield."].filter(Boolean).join(" ");
        if (!scene.threat && (scene.intervention || scene.opponentRetreat || scene.relieved)) {
          const read = explainRoles(frame, roster, p.id, team, teamSize, scene)?.last;
          if (read) {
            report.examples.push({
              advanced: read.advanced ?? "",
              alternative: read.compare,
              cue: lead + " " + read.cue,
              decision,
              evidence,
              t: frame.t,
              tradeoff: scene.space ? "A long touch can give a returning defender time to cut in."
                : "Following too early can leave a clear route to your goal.",
            });
            continue;
          }
        }
        const guide = holdForNextTouch(frame,p.id,team);
        report.examples.push(decision === "challenge" ? {
          advanced: "Close the angle with enough speed to turn with the attacker. Watch for a heavy touch.",
          alternative: "Block an immediate shot. Otherwise stay between the ball and goal until a touch gets away.",
          cue: lead + " You moved toward the ball.",
          decision,
          evidence,
          guide,
          t: frame.t,
          tradeoff: "Delaying gives your team time to recover but leaves the attacker more room.",
        } : {
          advanced: "Match their speed. If they can shoot before you close the gap, stay on the shot line.",
          alternative: "Keep covering the shot. Step out when the attacker takes a loose touch you can reach.",
          cue: lead + " You stayed in the goal-side lane.",
          decision,
          evidence,
          guide,
          t: frame.t,
          tradeoff: "Holding shape protects the direct shot while giving up immediate pressure.",
        });
      }
    }
    report.observedSeconds = Math.floor(coveredMs / 1000);
    return report;
  });
}
