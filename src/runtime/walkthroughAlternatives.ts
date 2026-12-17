import type {
  Point, WalkthroughCoachEvent as Event, WalkthroughCoachFrame as Frame, WalkthroughCoachPlayer as Player,
  WalkthroughSuggestion as Suggestion,
} from "./walkthroughCoaching";
import { fitMotion, type MotionForecast, observedMove } from "./walkthroughForecast";
import type { LearnedGame } from "./walkthroughLearning";
import { action, type Choice, type MatchSample, type Scenario, situation } from "./walkthroughLearningSamples";
import { measuredPlay } from "./walkthroughMeasuredPlay";
import { decisionState, fitOutcomes, type Position, trainingGames } from "./walkthroughOutcomes";
import { contactDistance } from "./walkthroughPressure";
import { explainRoles, goalLaneOffset, nearGround, reviewContext, roleSituation, validRoleSize }
  from "./walkthroughRoles";
import { reviewSequences } from "./walkthroughSequences";
import { touchWeights } from "./walkthroughIllustrations";
import type { TouchReview } from "./walkthroughTouches";
import type { proReference } from "./walkthroughProReference";
import type { StudyModel } from "./walkthroughStudy";

type Car = Frame["cars"][number];
type Scene = NonNullable<ReturnType<typeof roleSituation>>;
type Forecasts = Map<string, MotionForecast>;
type Branch = { action: string; detail: string; choice?: Choice };
type Comparison = { branches: Branch[]; takeaway: string };
type Report = {
  players: Player[]; events: Event[]; teamSize: number | null; sampleMs: number; suggestions: Suggestion[];
  touchQuality?: TouchReview[];
};
const gap = (a: Point, b: Point) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const metres = (n: number) => Math.round(n / 100);
const onField = ([x, y]: Point) => Math.abs(x) < 3960 && Math.abs(y) < 4950 && Math.abs(x) + Math.abs(y) < 8050;
const nearest = (cars: Car[], b: Point) =>
  cars.reduce((a, c) => contactDistance(a.p, b) < contactDistance(c.p, b) ? a : c);
const limit = (n: number, max: number) => Math.max(-max, Math.min(max, n));

function velocity(car: Car, before: Frame) {
  const old = before.cars.find(c => c.id === car.id)!.p;
  return [car.v?.[0] ?? car.p[0] - old[0], car.v?.[1] ?? car.p[1] - old[1]];
}

// Project straight-line momentum or a validated one-second endpoint. The
// uncertainty allowance grows over time and always includes room to react.
function project(car: Car, before: Frame, predictions: Forecasts, t: number) {
  const forecast = predictions.get(car.id);
  const [vx, vy] = velocity(car, before);
  const dx = forecast ? forecast.x - car.p[0] : vx;
  const dy = forecast ? forecast.y - car.p[1] : vy;
  const p: Point = [car.p[0] + dx * t, car.p[1] + dy * t, car.p[2]];
  return { p, radius: 210 + t * Math.max(350, forecast?.uncertainty ?? 800) };
}

// Compare two touch weights only when a grounded, aligned contact is
// already within reach. Stop at a possible interception or the first wall.
function touches(scene: Scene, before: Frame, sign: number, predictions: Forecasts): Comparison | undefined {
  const { me, ball, team, opponents } = scene;
  const [vx, vy] = velocity(me, before);
  const d = gap(me.p, ball);
  if (d < 50 || contactDistance(me.p, ball) > 210 || ball[2]! > 175 || me.p[2]! > 90) return;
  const dx = (ball[0] - me.p[0]) / d, dy = (ball[1] - me.p[1]) / d;
  const forward = dx * vx + dy * vy;
  if (dy * sign < 0.3 || forward < 280 || forward > 1700 ||
    Math.abs(vx * dy - vy * dx) > 450 || (me.facing && me.facing[0] * dx + me.facing[1] * dy < 0.6)) return;
  // A fast departing ball or an apparent bounce is not a choice of touch weight.
  if (before.ball![2]! > 350 || gap(ball, before.ball!) > forward + 550) return;
  function trace(speed: number) {
    let margin = Infinity, blocked = false;
    for (let i = 1; i <= 10; i++) {
      const t = i / 10;
      const p: Point = [ball[0] + dx * speed * t, ball[1] + dy * speed * t, 93];
      if (!onField(p)) return;
      for (const car of [...team, ...opponents]) {
        const other = project(car, before, predictions, t);
        if (!onField(other.p) && gap(other.p, p) < 1500) return;
        const available = gap(p, other.p) - other.radius;
        if (team.includes(car)) {
          if (available < 0) return;
        } else margin = Math.min(margin, available);
      }
      if (margin <= 0) { blocked = true; break; }
    }
    const p: Point = [me.p[0] + dx * forward, me.p[1] + dy * forward, me.p[2]];
    const target: Point = [ball[0] + dx * speed, ball[1] + dy * speed, 93];
    const choice = blocked ? undefined :
      action("onBall", scene, { ...scene, ball: target, me: { ...me, p } }, sign, true);
    return { blocked, choice };
  }
  const { soft, hard } = touchWeights(forward);
  const carry = trace(soft), release = trace(hard);
  if (!carry || !release || carry.blocked && release.blocked) return;
  const detail = (speed: number, contested: boolean) => contested
    ? "A defender could reach that line within a second. Be ready to block the challenge."
    : `The ball could travel about ${metres(speed)} m in a second outside the projected challenge.`;
  return {
    branches: [
      { action: "Keep it close", choice: carry.choice, detail: detail(soft, carry.blocked) },
      { action: "Play it ahead", choice: release.choice, detail: detail(hard, release.blocked) },
    ],
    takeaway: carry.blocked ? "Check the approaching defender before setting up a second touch."
      : release.blocked ? "A softer touch keeps the ball within reach if the defender turns back."
        : "If the lane stays clear, advance with the ball. Check again before the next touch.",
  };
}

// Simulate steering and speed limits in ten steps. Braking to stay behind
// the challenge and accelerating toward it start from identical momentum.
// These are short ground paths, with no flips, jumps or collision response.
function routes(scene: Scene, before: Frame, sign: number, predictions: Forecasts,
  scenario: Scenario): Comparison | undefined {
  const { me, ball, team, opponents } = scene;
  const [vx, vy] = velocity(me, before);
  const pace = Math.hypot(vx, vy);
  const depth = (ball[1] - me.p[1]) * sign;
  if (depth < 400 || pace > 2350 || (pace < 150 && !me.facing) || me.p[2]! > 110 ||
      (me.facing && pace > 400 && (me.facing[0] * vx + me.facing[1] * vy) / pace < 0.5)) return;
  const bx = ball[0] - before.ball![0], by = ball[1] - before.ball![1];
  if (Math.hypot(bx, by) > 1850 || before.ball![2]! > 500) return;
  const end: Point = [ball[0] + bx, ball[1] + by, ball[2]];
  if (!onField(end) || sign * end[1] < -3800 && Math.abs(end[0]) < 1600) return;
  const challenge = scenario === "pressure";
  function trace(push: boolean) {
    const anchor: Point = push ? end :
      [end[0] * 0.65, end[1] - sign * Math.max(1250, Math.min(depth, 2250)), 17];
    const p: Point = [...me.p];
    let speed = pace, boost = me.boost ?? 0;
    let heading = me.facing ? Math.atan2(me.facing[1], me.facing[0]) : Math.atan2(vy, vx);
    let overlap = false;
    for (let i = 1; i <= 10; i++) {
      const angle = Math.atan2(anchor[1] - p[1], anchor[0] - p[0]) - heading;
      const turn = Math.atan2(Math.sin(angle), Math.cos(angle));
      heading += limit(turn, 0.36 - 0.00011 * speed);
      const brake = Math.abs(turn) > 1.05 || !push && gap(p, anchor) < speed * 0.5 + 180;
      const use = push && !brake && boost > 3.3 && Math.abs(turn) < 0.3;
      if (use) boost -= 3.3;
      const accel = Math.max(0, 145 - speed / 10) + (use ? 99 : 0);
      speed = Math.max(0, Math.min(2300, speed + (brake ? -350 : accel)));
      p[0] += speed * Math.cos(heading) / 10;
      p[1] += speed * Math.sin(heading) / 10;
      if (!onField(p)) return;
      const projected: Point = [ball[0] + bx * i / 10, ball[1] + by * i / 10, ball[2]];
      for (const mate of team) {
        const other = project(mate, before, predictions, i / 10);
        if (gap(other.p, p) < 185 || contactDistance(other.p, projected) < 185) return;
        if (gap(other.p, p) < 250 + other.radius / 2) overlap = true;
      }
      for (const foe of opponents) {
        const other = project(foe, before, predictions, i / 10);
        if (gap(other.p, p) < 200 || contactDistance(other.p, projected) < 185) return;
      }
      // A touch ends this free-motion assumption.
      if (gap(p, projected) < 185) return;
    }
    const behind = sign * (end[1] - p[1]);
    const choice = action(scenario, scene, { ...scene, ball: end, me: { ...me, p } }, sign, false);
    return { behind, choice, distance: gap(p, end), lane: goalLaneOffset(p, end, sign), overlap, p };
  }
  const go = trace(true), stay = trace(false);
  if (!go || !stay || go.distance > stay.distance - 300 || gap(go.p, stay.p) < 400 ||
      stay.overlap || stay.behind < 450 || stay.lane > 1400 || sign * (go.p[1] - me.p[1]) < 450 ||
      stay.choice === "push" || stay.choice === "closeDown" || go.choice === "cover" || go.choice === "hold") return;
  const backup = team.some(c => {
    const { p, radius } = project(c, before, predictions, 1);
    return sign * (end[1] - p[1]) >= 500 + radius && goalLaneOffset(p, end, sign) + radius < 1550;
  });
  const exposed = !backup && (go.behind < 500 || go.lane > 1400);
  const risk = go.overlap ? "Your paths could converge on the same challenge." :
    exposed ? "A touch past you could leave the middle open." :
      "Keep room to turn if the ball comes back.";
  const change = Math.round((stay.distance - go.distance) / 100);
  return {
    branches: [
      {
        action: challenge ? "Close the gap" : "Move up",
        choice: go.choice,
        detail: `You could be about ${change} m closer to the ball after one second. ` + risk,
      },
      {
        action: challenge ? "Contain the attacker" : "Keep cover",
        choice: stay.choice,
        detail: `Easing off could leave you about ${metres(stay.behind)} m behind the ball to cover a loose touch.`,
      },
    ],
    takeaway: challenge && scene.team.length > 1 && !backup && depth > 1600
      ? "Check who can challenge first. If a teammate goes, keep the middle covered."
      : challenge ? "Step in when the attacker pushes the ball beyond their reach."
      : scenario === "teammatePush" || go.overlap
        ? "Watch the teammate moving in. Leave a gap for the ball that gets through."
        : "Move up with the play while keeping a route back through the middle.",
  };
}

type OutcomeModel = ReturnType<typeof fitOutcomes>;
function compareOutcomes(model: OutcomeModel, position: Position, branches: Branch[], long: boolean,
  source = "Across players in this format") {
  const [a, b] = branches.map(branch => branch.choice && model.predict(position, branch.choice));
  // Only undefined means neither action has local evidence. A small difference
  // or an unsupported second action is not a reason to shop for another model.
  if (!a && !b) return;
  if (!a || !b) return "";
  const index = Math.abs(a.probabilities[1] - b.probabilities[1]) > Math.abs(a.probabilities[0] - b.probabilities[0])
    ? 1 : 0;
  if (Math.abs(a.probabilities[index] - b.probabilities[index]) < 0.15) return "";
  const window = long ? "between 3 and 15 seconds" : "in the next three seconds";
  const outcome = index ? "an adverse" : "a favorable";
  return `${source}, the estimated chance of ${outcome} team outcome ${window} was ` +
    `${Math.round(100 * a.probabilities[index])}% for “${branches[0].action}” (${a.games} games) and ` +
    `${Math.round(100 * b.probabilities[index])}% for “${branches[1].action}” (${b.games} games). ` +
    "Other differences between those plays could explain the gap.";
}

const actions = {
  closeDown: "You closed the gap to the attacker.",
  cover: "You stayed behind the ball and covered the middle.",
  hold: "You held the goal side.",
  keepClose: "You moved with the ball and kept it close.",
  push: "You moved upfield with the play.",
  release: "You played the ball ahead.",
};

export function reviewAlternatives(history: LearnedGame[], report: Report, frames: Frame[], current: MatchSample[],
  reference?: Pick<ReturnType<typeof proReference>, "compare" | "forecast">,
  audience: "analytics" | "chat" = "analytics", onBenchmark?: () => void,
  useMotion?: (predict: ReturnType<typeof fitMotion>["predict"]) => void, study?: StudyModel) {
  const groupLabel = audience === "chat" ? "high-level matches" : undefined;
  const { teamSize: size, players, sampleMs, events, suggestions } = report;
  const validation = new Map<string, string>();
  if (!validRoleSize(size) || !(sampleMs > 0 && sampleMs <= 1000)) return validation;
  const roster = new Map(players.map(p => [p.id, p]));
  if (roster.size !== players.length) return validation;
  const games = trainingGames(history, size);
  const motion = fitMotion(games.flatMap(g => {
    const sample = g.samples.find(s => s.motion?.size === size);
    return sample?.motion ? [sample.motion] : [];
  }));
  if (motion.metrics.validatedContexts || study?.motion.metrics.validatedContexts)
    useMotion?.((...args) => motion.predict(...args) ?? study?.motion.predict(...args));
  const short = fitOutcomes(games, false), long = fitOutcomes(games, true);
  const { at, linked } = measuredPlay(frames, events, roster, size, sampleMs);
  const indexes = new Map(frames.map((f, i) => [f.t, i]));
  // A decision may be worth comparing even if the recorded route was
  // already good. Look outside the existing highlights for these cases.
  const candidates: Suggestion[] = [];
  for (const { playerId, observations } of current) {
    const side = roster.get(playerId)?.team;
    if (side == null) continue;
    const hits = report.touchQuality?.find(r => r.playerId === playerId)?.touches;
    for (const { choice, role, t } of observations) {
      const i = indexes.get(t);
      if (!i || !linked[i] || !linked[i + 1] || suggestions.some(n => n.playerId === playerId &&
        Math.abs(n.t - t) < 12000)) continue;
      const read = at(i, playerId, side, hits);
      if (read.threat || read.adjustment || read.secondChallenge) continue;
      const context = reviewContext(frames[i], roster, playerId, side, size);
      const roleWorkup = explainRoles(frames[i], roster, playerId, side, size, read);
      const tip = roleWorkup?.[role];
      if (!tip || context?.role !== role || tip.decision === "shot") continue;
      candidates.push({
        context, detail: tip.cue, evidence: read.evidence, kind: "decision", options: [], playerId,
        recordedChoice: actions[choice], roleWorkup, t, title: tip.title,
      });
    }
  }
  const additions: Suggestion[] = [];
  for (const note of [...suggestions, ...candidates]) {
    const id = note.playerId, player = roster.get(id), side = player?.team;
    if (!player?.linked || side == null || note.kind !== "decision") continue;
    const extra = candidates.includes(note);
    if (extra && (additions.filter(n => n.playerId === id).length >= 2 ||
      [...suggestions, ...additions].some(n => n.playerId === id &&
        (note.title === n.title || Math.abs(n.t - note.t) < 12000)))) continue;
    const i = indexes.get(note.t);
    if (!i || !linked[i]) continue;
    let j = i;
    while (linked[j] && note.t - frames[j].t < 1000) j--;
    if (note.t - frames[j].t !== 1000) continue;
    const before = frames[j], now = frames[i], sign = side === 0 ? 1 : -1;
    const scene = roleSituation(now, roster, id, side, size);
    const role = reviewContext(now, roster, id, side, size)?.role;
    if (!scene || role !== note.context?.role || !role || !nearGround(scene.me.p) || !nearGround(scene.ball) ||
      !onField(scene.ball) || !onField(scene.me.p) || !onField(before.ball!) ||
      (note.tactic && ["aerial", "jump", "boostSteal", "demolition"].includes(note.tactic))) continue;
    const predictions: Forecasts = new Map();
    const fromStudy = new Set<string>();
    for (const car of now.cars) {
      const local = motion.predict(before, now, roster, car.id);
      const forecast = local ?? study?.motion.predict(before, now, roster, car.id);
      if (!local && forecast) fromStudy.add(car.id);
      if (forecast) predictions.set(car.id, forecast);
    }
    const { ball, team, opponents } = scene;
    const enemy = nearest(opponents, ball), mate = team.length ? nearest(team, ball) : undefined;
    const focus = mate && gap(mate.p, ball) + 500 < gap(enemy.p, ball)
      ? mate : enemy;
    const estimate = predictions.get(focus.id);
    const insight: NonNullable<Suggestion["insight"]> = {};
    const basis: string[] = [];
    if (estimate && gap(focus.p, ball) < 3500) {
      const subject = focus === enemy ? "The opponent closest to the ball" : size === 2 ?
        "Your teammate" : "The teammate closest to the ball";
      insight.forecast = `${subject} may ${estimate.action} over the next second ` +
        `(${Math.min(99, Math.round(estimate.probability * 100))}% estimate).` +
        (estimate.alternative ? ` They could also ${estimate.alternative}.` : "");
      basis.push(fromStudy.has(focus.id)
        ? "The movement estimate uses earlier matches of this format from a separate replay study."
        : "The movement estimate uses earlier matches of this format and the second before this decision.");
      let end = i;
      while (linked[end + 1] && frames[end + 1].t <= note.t + 1000) end++;
      const actual = observedMove(before, now, frames[end], roster, focus.id);
      if (actual) {
        const who = focus === enemy ? "the closest opponent" : "the teammate nearest the ball";
        const after = [note.evidence?.after, `In that first second, ${who} ${actual}.`].filter(Boolean).join(" ");
        note.evidence = { ...note.evidence, after };
      }
    }
    let k = i - 1;
    while (k > j && note.t - frames[k].t < 500) k--;
    const prior = roleSituation(frames[k], roster, id, side, size)!;
    const scenario = situation(prior, scene, sign);
    const read = at(i, id, side, report.touchQuality?.find(r => r.playerId === id)?.touches);
    const comparable = scenario && !read.threat && !read.secondChallenge && !read.buildup?.lostCover &&
      !(scenario === "onBall" && read.closing) &&
      !(scenario === "pressure" && (read.intervention || read.opponentRetreat || read.relieved)) &&
      now.cars.every(c => nearGround(c.p)) &&
      !(note.decision === "adapt" && scenario !== "teammatePush") &&
      note.roleWorkup?.[role]?.decision !== "shot";
    const position = comparable && scenario ? {
      buildup: read.buildup?.vector, role, scenario,
      state: decisionState(prior, scene, sign, (note.t - frames[k].t) / 1000),
    } : undefined;
    const comparison = position && scenario &&
      (scenario === "onBall" ? touches(scene, before, sign, predictions) :
        routes(scene, before, sign, predictions, scenario));
    // A reference comparison describes a pattern, never a directive
    // to abandon a save, double commit or overrule the tactical read.
    const tip = note.roleWorkup?.[role]?.decision;
    const canCompare = position && !note.decision && !read.adjustment && tip !== "adapt" &&
      !(read.space && scenario !== "onBall") && !(read.intervention && scenario !== "onBall");
    const tendency = canCompare ? reference?.compare(position, choice => {
      if (comparison && !comparison.branches.some(branch => branch.choice === choice)) return false;
      if (tip === "control") return choice === "keepClose";
      if (tip === "contain") return choice === "hold";
      if (tip === "contest") return choice === "closeDown";
      return tip !== "outlet";
    }, groupLabel) : undefined;
    if (extra && !comparison && !tendency) continue;
    if (comparison && position) {
      insight.alternatives = comparison.branches.map(({ action, detail }) => ({ action, detail }));
      insight.takeaway = comparison.takeaway;
      basis.push("These one-second ground paths use current speed and spacing. " +
        (scenario === "onBall" ? "They assume two different touch speeds on the same line." :
          "They assume the ball keeps moving on its current line.") +
        " A turn, bounce or new touch can change the result.");
      if (fromStudy.size && !fromStudy.has(focus.id))
        basis.push("The projected paths use some movement estimates from a separate replay study.");
      const immediate = compareOutcomes(short, position, comparison.branches, false);
      const later = immediate || compareOutcomes(long, position, comparison.branches, true);
      const source = "In same-format matches from a separate replay study";
      const evidence = immediate === undefined && later === undefined && study
        ? compareOutcomes(study.short, position, comparison.branches, false, source) ||
          compareOutcomes(study.long, position, comparison.branches, true, source) : later;
      if (evidence) {
        insight.forecast = [insight.forecast, evidence].filter(Boolean).join(" ");
        basis.push("The model compares the same role, situation and action in earlier games of this format. " +
          "It must improve on typical outcomes for that action in separate, newer games.");
      }
    }
    const benchmark = tendency ?? (canCompare && !tip && !comparison && !estimate && scenario === "support" &&
      position.state[5] && role !== "last" && !read.closing
      ? reference?.forecast(before, now, roster, id, groupLabel) : undefined);
    if (benchmark) {
      onBenchmark?.();
      if (audience === "chat") insight.reference = benchmark;
      else insight.forecast = [insight.forecast, benchmark].filter(Boolean).join(" ");
      basis.push(tendency
        ? "This comparison uses one play per earlier match in the same group and format, " +
          "with a similar role, pressure and cover. A frequent choice may still depend on team coordination."
        : "This movement pattern was checked on other games in the same group and format. Your options may differ.");
    }
    if (!basis.length) continue;
    insight.basis = basis.join(" ");
    note.insight = insight;
    if (extra) additions.push(note);
    if (fromStudy.has(focus.id) && study?.motion.validation)
      validation.set(id, "Separate replay study. " + study.motion.validation);
    else if (predictions.size > fromStudy.size && motion.validation) validation.set(id, motion.validation);
  }
  if (additions.length) {
    reviewSequences(players, frames, events, size, sampleMs, [], additions, false);
    suggestions.push(...additions);
    suggestions.sort((a, b) => a.t - b.t || a.playerId.localeCompare(b.playerId));
  }
  return validation;
}
