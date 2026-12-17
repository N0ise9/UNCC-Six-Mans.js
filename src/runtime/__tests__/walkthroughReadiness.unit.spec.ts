import { fitMotion, type MotionSample } from "../walkthroughForecast";
import type { LearnedGame } from "../walkthroughLearning";
import { fitOutcomes } from "../walkthroughOutcomes";

function movement(n: number, action = 0, change = 5): MotionSample {
  return { version: 1, size: 2, rows: [[action, n, change * n, 0, change ** 2 * n]] };
}

function plays(i: number): LearnedGame {
  return {
    size: 2, at: (60 - i) * 100000, duration: 90000, source: "study",
    samples: [{ playerId: "private", tempo: null, observations: Array.from({ length: 4 }, (_, j) => ({
      role: "first", scenario: "onBall", choice: j % 2 ? "release" : "keepClose",
      t: j * 18000, state: [j < 2 ? 1 : -1, 0, 0, 2, 0, 1, 0, 0, 0, 0, 0],
      outcome: j < 2 ? "negative" : "positive",
    })) }],
  };
}

describe("replay study readiness", () => {
  it("groups actual moves separately from what the model predicted on held-out games", () => {
    const train = Array<MotionSample>(4).fill(movement(20));
    const result = fitMotion([movement(20), movement(20), ...train]);
    const status = result.readiness();
    expect(status.passed && status.enough).toBe(true);
    expect(status.rows).toHaveLength(4);
    expect(status.rows[0]).toMatchObject({ training: 80, held: 40, observed: 120, tests: 40, correct: 40,
      testedContexts: 1, sufficientContexts: 1, validatedContexts: 1, ready: true });
    expect(status.rows.reduce((n, r) => n + r.validatedContexts, 0)).toBe(result.metrics.validatedContexts);
    const drift = fitMotion([movement(20, 1, -5), movement(20, 1, -5), ...train]).readiness();
    expect(drift.enough).toBe(true);
    expect(drift.passed).toBe(false);
    expect(drift.rows[0]).toMatchObject({ held: 0, tests: 40, correct: 0, ready: false, sufficientContexts: 1 });
    expect(drift.rows[1]).toMatchObject({ held: 40, tests: 0, correct: 0, ready: false });
  });

  it("distinguishes an overall pass from a single context without enough independent tests", () => {
    const result = fitMotion([movement(25), movement(25, 66), ...Array<MotionSample>(4).fill(movement(20))]);
    const status = result.readiness();
    expect(status).toMatchObject({ passed: true, enough: true });
    expect(status.rows[0]).toMatchObject({ tests: 25, testedContexts: 1, sufficientContexts: 0, ready: false });
    expect(status.rows[2]).toMatchObject({ observed: 25, tests: 0, ready: false });
    expect(result.metrics.validatedContexts).toBe(0);
    expect(fitMotion([]).readiness().rows.every(row => !row.ready && !row.observed)).toBe(true);
  });

  it("shows only observed actions for each horizon and withholds estimates with no comparables", () => {
    const few = Array.from({ length: 8 }, (_, i) => plays(i));
    const early = fitOutcomes(few, false).readiness();
    expect(early).toMatchObject({ games: 8, heldGames: 2, trainingGames: 6, enough: false, passed: false });
    expect(early.rows[0]).toMatchObject({ observed: 16, trainingGames: 6, heldGames: 2,
      held: 4, tests: 0, testGames: 0, loss: null, enough: false, ready: false });
    expect(fitOutcomes(few, true).readiness().rows).toEqual([]);
    expect(JSON.stringify(early)).not.toContain("private");
  });

  it("requires the exact role and choice to pass on distinct games before calling it ready", () => {
    const games = Array.from({ length: 60 }, (_, i) => plays(i));
    for (const g of games.slice(1, 15)) {
      for (const o of g.samples[0].observations) if (o.choice === "release") o.role = "last";
    }
    const result = fitOutcomes(games, false);
    const status = result.readiness();
    expect(status.passed && status.enough).toBe(true);
    expect(status.rows).toHaveLength(3);
    const ready = status.rows.find(r => r.choice === "keepClose")!;
    expect(ready).toMatchObject({ role: "first", scenario: "onBall", observed: 120, games: 60, training: 90,
      tests: 30, testGames: 15, enough: true, ready: true });
    expect(ready.loss).toBeLessThan(0);
    expect(status.rows.find(r => r.role === "last")).toMatchObject({ tests: 0, heldGames: 14, ready: false });
    expect(status.rows.find(r => r.role === "first" && r.choice === "release"))
      .toMatchObject({ testGames: 1, tests: 2, enough: false, ready: false });
    expect(status.rows.reduce((n, r) => n + r.tests, 0)).toBe(result.metrics.examples);
  });
});
