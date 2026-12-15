import { fitMotion, learnMotion, type MotionSample } from "../walkthroughForecast";
import type { WalkthroughCoachFrame as Frame, WalkthroughCoachPlayer as Player } from "../walkthroughCoaching";
import { reviewAlternatives } from "../walkthroughAlternatives";
import type { WalkthroughSuggestion } from "../walkthroughCoaching";

const players: Player[] = [
  { id: "linked-recorder", team: 0, linked: true },
  { id: "opposing-slot", team: 1, linked: false, tracked: true },
];
const roster = new Map(players.map(p => [p.id, p]));
const id = players[0].id;
type Turn = "toward" | "away" | "straight";

// Repeated three-frame windows. One empty second between windows prevents
// bridging a fresh approach with the end of the previous drive.
function approaches(choices: Turn[], offset = 0): Frame[] {
  return choices.flatMap((choice, index) => {
    const side = choice === "toward" ? 1 : choice === "away" ? -1 : 0;
    return [-1, 0, 1].map((step): Frame => ({
      t: offset + (4 * index + step + 1) * 1000,
      ball: [300 + 100 * step, 900, 93],
      cars: [
        {
          id,
          p: step < 0 ? [-850, -1000, 17] : step === 0 ? [0, -1000, 17] :
            [side === 0 ? 800 : 450, -1000 + 650 * side, 17],
          v: [800, 0, 0], facing: [0.8, 0.6], boost: 65,
        },
        { id: "opposing-slot", p: [1800, 3200, 17] },
      ],
    }));
  });
}
const choices = (turn: Turn, n = 24): Turn[] => Array.from({ length: n }, () => turn);
const game = (turn: Turn, n?: number) => learnMotion(players, approaches(choices(turn, n)), [], 1, 1000)!;
const history = (turn: Turn, count = 9) => Array.from({ length: count }, () => game(turn));
const query = () => approaches(["straight"]);

describe("held-out movement forecasts", () => {
  it("distinguishes a forecast about the opponent from what that player actually did", () => {
    const games = history("toward").map((motion, i) => ({
      at: i * 400000, duration: 310000, source: "live", size: 1,
      samples: [{ playerId: "private", tempo: 800, observations: [], motion }],
    }));
    const review = (frames: Frame[]) => {
      const playerId = players[1].id;
      const note: WalkthroughSuggestion = {
        t: 1000, playerId, title: "Read", detail: "", kind: "decision", options: [],
        context: { role: "solo", zone: "midfield" },
      };
      const report = { players: players.map(p => ({ ...p, linked: p.id === playerId })),
        teamSize: 1, sampleMs: 1000, suggestions: [note], events: [] };
      const validation = reviewAlternatives(games, report, frames, []);
      expect(validation.get(playerId)).toMatch(/kept out of training/);
      expect(JSON.stringify(note)).not.toMatch(/private|motion|state/);
      return note;
    };
    const wrong = review(query()), right = review(approaches(["toward"]));
    expect(wrong.insight?.forecast).toMatch(/opponent.*toward/);
    expect(wrong.insight?.forecast).toBe(right.insight?.forecast);
    expect(wrong.evidence?.after).toContain("continued along");
    expect(right.evidence?.after).toContain("veered toward");
    const gap = query();
    gap[2].cut = true;
    expect(review(gap).evidence).toBeUndefined();
  });
  it("keeps relative, anonymous moments with one contribution per car per measured second", () => {
    const one = approaches(["toward"]);
    const s = learnMotion(players, one, [], 1, 1000)!;
    expect(s.rows).toHaveLength(1);
    expect(s.rows[0].slice(1)).toEqual([1, -7, 13, 218]);
    const long = approaches(choices("toward", 1000), 100000);
    const summary = learnMotion(players, long, [], 1, 1000)!;
    expect(summary.rows.reduce((n, r) => n + r[1], 0)).toBeLessThanOrEqual(384);
    expect(JSON.stringify(summary)).not.toMatch(/linked-recorder|opposing-slot|100000/);
    expect(Buffer.byteLength(JSON.stringify(summary))).toBeLessThan(10000);
    expect(learnMotion(players, approaches(["toward"], 60000), [], 1, 1000)).toEqual(s);
  });

  it("uses only earlier games to fit and the newest games to check position and action", () => {
    const valid = fitMotion(history("toward"));
    const [a, b] = query();
    expect(valid.metrics).toMatchObject({ trainingGames: 6, validationGames: 3, examples: 72, accuracy: 1 });
    expect(valid.metrics.rmse).toBeLessThan(valid.metrics.velocityRmse);
    expect(valid.metrics.calibrationError).toBeLessThan(0.1);
    expect(valid.metrics.brier).toBeLessThan(0.05);
    expect(valid.validation).toMatch(/recent games kept out of training/);
    const forecast = valid.predict(a, b, roster, id)!;
    expect(forecast.action).toMatch(/toward/);
    expect(forecast.probability).toBeGreaterThan(0.8);
    expect(Math.abs(forecast.x - 450)).toBeLessThan(20);
    expect(Math.abs(forecast.y + 350)).toBeLessThan(20);
    // Changing only the holdout outcomes must not retrain the predictor.
    const shifted = fitMotion([...history("away", 3), ...history("toward", 6)]);
    expect(shifted.metrics.confidence).toBe(valid.metrics.confidence);
    expect(shifted.metrics.accuracy).toBe(0);
    expect(shifted.metrics.rmse).toBeGreaterThan(shifted.metrics.velocityRmse);
    expect(shifted.validation).toBeUndefined();
    expect(shifted.predict(a, b, roster, id)).toBeUndefined();
  });

  it("abstains for a cold start, single-game repetitions, sparse tests and no gain over velocity", () => {
    const [a, b] = query();
    for (const sample of [[], [game("toward", 300)], history("toward", 3), history("straight"),
      history("toward", 8).map(() => game("toward", 1))]) {
      const model = fitMotion(sample);
      expect(model.validation).toBeUndefined();
      expect(model.predict(a, b, roster, id)).toBeUndefined();
    }
  });

  it("measures calibrated alternatives when the same approach had more than one recurring outcome", () => {
    const games = Array.from({ length: 9 }, () =>
      learnMotion(players, approaches([...choices("toward", 15), ...choices("straight", 5)]), [], 1, 1000)!);
    const model = fitMotion(games);
    const [a, b] = query();
    const p = model.predict(a, b, roster, id)!;
    expect(p.action).toMatch(/toward/);
    expect(p.alternative).toMatch(/same line/);
    expect(p.probability).toBeCloseTo(0.75, 1);
    expect(model.metrics.accuracy).toBe(0.75);
    expect(model.metrics.brier).toBeCloseTo(0.375, 1);
    expect(p.uncertainty).toBeGreaterThan(270);
    expect(p.uncertainty).toBeLessThan(370);
  });

  it("does not use good overall accuracy to justify a poor forecast under close pressure", () => {
    const games = Array.from({ length: 9 }, (_, index) => {
      const frames = approaches([...choices("toward", 28), ...choices(index < 3 ? "away" : "toward", 2)]);
      for (const f of frames.slice(-6)) f.cars[1].p = [400, 1200, 17];
      return learnMotion(players, frames, [], 1, 1000)!;
    });
    const model = fitMotion(games);
    expect(model.metrics.examples).toBe(90);
    expect(model.metrics.accuracy).toBeCloseTo(28 / 30);
    const [a, b] = query();
    expect(model.predict(a, b, roster, id)).toBeDefined();
    for (const f of [a, b]) f.cars[1].p = [400, 1200, 17];
    expect(model.predict(a, b, roster, id)).toBeUndefined();
  });

  it("can learn from displacement alone without assuming which way the car faced", () => {
    const frames = approaches(choices("toward"));
    for (const f of frames) {
      delete f.cars[0].facing;
      delete f.cars[0].v;
    }
    const sample = learnMotion(players, frames, [], 1, 1000)!;
    const model = fitMotion(Array<MotionSample>(9).fill(sample));
    expect(model.predict(frames[0], frames[1], roster, id)?.action).toMatch(/toward/);
    const [a, b] = query();
    expect(model.predict(a, b, roster, id)).toBeUndefined();
  });

  it("skips malformed or incompatible persisted summaries", () => {
    const good = history("toward");
    const model = fitMotion([...good, ...[
      { size: 1, version: 1, rows: [[0, 12, 500, 1, 0]] },
      { size: 1, version: 1, rows: [[0, 1, 0, 0, 1], [0, 1, 0, 0, 1]] },
      { size: 1, version: 1, rows: [[0, 400, 0, 0, 1]] },
      { size: 2, version: 1, rows: good[0].rows },
      { size: 1, version: 1 },
      { size: 1, version: 2, rows: good[0].rows },
    ] as MotionSample[]]);
    expect(model.metrics).toEqual(fitMotion(good).metrics);
  });

  it("applies to a different tracked anonymous opponent without learning an identity or a fixed wing", () => {
    const model = fitMotion(history("toward"));
    const [a, b] = query();
    for (const f of [a, b]) {
      f.ball![1] *= -1;
      for (const c of f.cars) {
        c.id = c.id === id ? "opposing-slot" : id;
        c.p[1] *= -1;
        if (c.facing) c.facing[1] *= -1;
      }
      f.cars.reverse();
    }
    const p = model.predict(a, b, roster, "opposing-slot")!;
    expect(Math.abs(p.y - 350)).toBeLessThan(20);
    expect(JSON.stringify(p)).not.toMatch(/linked-recorder|opposing-slot/);
    const untracked = new Map(roster).set("opposing-slot", { ...players[1], tracked: false });
    expect(model.predict(a, b, untracked, "opposing-slot")).toBeUndefined();
  });

  it.each(["facing", "velocity", "ball", "opponent", "boost", "wall", "cut", "gap", "height", "airborne"])(
    "does not generalize a validated prediction to an unsupported or discontinuous context (%s)", change => {
      const model = fitMotion(history("toward"));
      const [a, b] = query();
      if (change === "facing") b.cars[0].facing = [0.8, -0.6];
      if (change === "velocity") b.cars[0].v = [2000, 0, 0];
      if (change === "ball") b.ball![0] = 2200;
      if (change === "opponent") b.cars[1].p = [400, 1200, 17];
      if (change === "boost") b.cars[0].boost = 5;
      if (change === "wall") { a.cars[0].p[0] += 3800; b.cars[0].p[0] += 3800; }
      if (change === "cut") b.cut = true;
      if (change === "gap") b.t += 1000;
      if (change === "height") b.ball![2] = null;
      if (change === "airborne") b.cars[0].p[2] = 650;
      expect(model.predict(a, b, roster, id)).toBeUndefined();
    }
  );

  it("uses the nearest teammate's relation to the ball and never mixes formats", () => {
    const team: Player[] = [...players, { id: "mate", linked: false, team: 0 }, { id: "opp", linked: false, team: 1 }];
    const doubles = new Map(team.map(p => [p.id, p]));
    const same = approaches(choices("toward", 24));
    for (const f of same) f.cars.push({ id: "mate", p: [0, -3000, 17] }, { id: "opp", p: [-1400, 3600, 17] });
    const summary = learnMotion(team, same, [], 2, 1000)!;
    const model = fitMotion([...Array<MotionSample>(9).fill(summary), ...history("away")]);
    const [a, b] = same;
    expect(model.predict(a, b, doubles, id)?.action).toMatch(/toward/);
    expect(model.predict(a, b, roster, id)).toBeUndefined();
    for (const f of [a, b]) f.cars[2].p = [20, 600, 17];
    expect(model.predict(a, b, doubles, id)).toBeUndefined();
  });

  it("excludes movement through phase boundaries, changes of roster, missing samples and unsupported sizes", () => {
    for (const label of ["Kickoff", "Pause", "Demolition", "Blue goal", "Countdown"]) {
      expect(learnMotion(players, query(), [{ label, t: 1250 }], 1, 1000)).toBeUndefined();
    }
    for (const size of [null, 0, 2, 5]) expect(learnMotion(players, query(), [], size, 1000)).toBeUndefined();
    const missing = query();
    missing[1].cars.pop();
    expect(learnMotion(players, missing, [], 1, 1000)).toBeUndefined();
    const reset = query();
    reset[2].cars[1].id = "substitute";
    expect(learnMotion([...players, { ...players[1], id: "substitute" }], reset, [], 1, 1000)).toBeUndefined();
    const cut = query();
    cut[2].cut = true;
    expect(learnMotion(players, cut, [], 1, 1000)).toBeUndefined();
  });
});
