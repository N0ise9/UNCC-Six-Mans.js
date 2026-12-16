import { fitOutcomes, trainingGames, type Position } from "../walkthroughOutcomes";
import { personalize, type LearnedGame } from "../walkthroughLearning";
import type { Observation } from "../walkthroughLearningSamples";

const position = (deep: boolean): Position => ({
  state: [deep ? -1.3 : 1.3, 0, 0.1, 2, 1.5, 1, 0.1, 0, 0.5, 0, 1], scenario: "onBall", role: "first",
});
function play(i: number, deep: boolean, flip = false): Observation {
  const choice = i % 2 === 0 ? "keepClose" : "release";
  const win = (choice === "keepClose") === deep;
  return {
    ...position(deep), choice, t: i * 18000, outcome: win !== flip ? "positive" : "negative",
    followUp: { kind: "shot", outcome: !win ? "positive" : "negative", seconds: 15 },
  };
}
function games(count: number, drift = false): LearnedGame[] {
  return Array.from({ length: count }, (_, i) => ({
    at: (count - i) * 400000, duration: 350000, size: 2, source: "replay",
    samples: [{ playerId: "internal", tempo: 950, observations: Array.from({ length: 4 }, (_, j) =>
      play(j, j < 2, drift && i < count / 4)) }],
  }));
}

describe("outcomes with comparable positioning and chronological game splits", () => {
  it("separates identical positions reached after sustained pressure or open possession", () => {
    const history = games(48);
    for (const g of history) g.samples[0].observations.forEach((o, j) => {
      o.state = position(true).state;
      o.buildup = j < 2 ? [15, 1, 1, 0, 1, 0] : [15, -1, 1, 0, 0, 1];
    });
    const model = fitOutcomes(history, false);
    const [open, , pressed] = history[0].samples[0].observations;
    const predict = (o: Observation) => model.predict({ ...position(true), buildup: o.buildup }, "keepClose");
    expect(predict(open)!.probabilities[0]).toBeGreaterThan(0.8);
    expect(predict(pressed)!.probabilities[0]).toBeLessThan(0.2);
  });

  it("checks short and longer outcomes independently and returns uncertainty for unsupported actions", () => {
    const history = games(48);
    const model = fitOutcomes(history, false);
    expect(model.metrics).toMatchObject({ games: 12, examples: 48 });
    expect(model.metrics.brier).toBeLessThan(model.metrics.base);
    expect(model.predict(position(true), "keepClose")!.probabilities[0]).toBeGreaterThan(0.8);
    expect(model.predict(position(true), "release")!.probabilities[1]).toBeGreaterThan(0.8);
    expect(model.predict(position(false), "keepClose")!.probabilities[0]).toBeLessThan(0.2);
    expect(fitOutcomes(history, true).predict(position(true), "keepClose")!.probabilities[1]).toBeGreaterThan(0.8);
    expect(model.predict({ ...position(true), role: "last" }, "release")).toBeUndefined();
    expect(model.predict(position(true), "push")).toBeUndefined();
    expect(model.predict({ ...position(true), state: [] }, "release")).toBeUndefined();
    expect(model.predict({ ...position(true), state: Array(11).fill(3) }, "release")).toBeUndefined();
  });

  it("abstains when newer games disagree, the history is thin or the label is missing", () => {
    const drift = fitOutcomes(games(48, true), false);
    expect(drift.metrics.base).toBeLessThan(drift.metrics.brier);
    expect(drift.predict(position(true), "keepClose")).toBeUndefined();
    expect(fitOutcomes(games(14), false).passed).toBe(false);
    const history = games(48);
    history.forEach(g => g.samples[0].observations.forEach(o => { delete o.followUp; }));
    expect(fitOutcomes(history, true).metrics.examples).toBe(0);
    history.forEach(g => g.samples[0].observations.forEach(o => { delete o.state; }));
    expect(fitOutcomes(history, false).metrics.examples).toBe(0);
  });

  it("deduplicates personal and series perspectives, keeps independent games and rejects other sizes", () => {
    const originals = games(10);
    const copy = originals.map(g => ({ ...g, source: "series", at: g.at + 3000 }));
    copy[0] = { ...copy[0], samples: [...copy[0].samples, { ...copy[0].samples[0], playerId: "other" }] };
    const unrelated = { ...originals[0], samples: [{ ...originals[0].samples[0], playerId: "separate" }] };
    const mixed = trainingGames([...originals, ...copy, unrelated, { ...unrelated, size: 3, at: 0 }], 2);
    expect(mixed).toHaveLength(11);
    expect(mixed[0].samples).toHaveLength(2);
    expect(mixed.at(-1)!.at).toBeGreaterThan(0);
    expect(originals[0].samples).toHaveLength(1);
  });

  it("keeps noise and adverse and neutral outcomes separate", () => {
    const history = games(48);
    for (const g of history) for (const o of g.samples[0].observations)
      if (o.outcome === "negative") o.outcome = "neutral";
    const pred = fitOutcomes(history, false).predict(position(true), "release")!;
    expect(pred.probabilities[2]).toBeGreaterThan(0.8);
    expect(pred.probabilities[1]).toBeLessThan(0.1);
    expect(pred.probabilities.reduce((a, b) => a + b)).toBeCloseTo(1);
  });

  it("collapses separate personal games joined by a single later series report", () => {
    const [original] = games(1);
    const [one] = original.samples;
    const two = { ...one, playerId: "guest" };
    const merged = trainingGames([
      { ...original, at: 10000, samples: [one] },
      { ...original, at: 9000, samples: [two] },
      { ...original, at: 8000, samples: [one, two], source: "series" },
    ], 2);
    expect(merged).toHaveLength(1);
    expect(merged[0].samples.map(s => s.playerId).sort()).toEqual(["guest", "internal"]);
  });

  it("cannot validate an action on lots of decisions in a single game", () => {
    const history = games(80);
    for (let i = 1; i < 20; i++) {
      history[i].samples[0].observations = history[i].samples[0].observations.filter(o => o.choice === "release");
    }
    history[0].samples[0].observations = Array.from({ length: 32 }, (_, i) => play(2 * i, i % 2 === 0));
    const model = fitOutcomes(history, false);
    expect(model.passed).toBe(true);
    expect(model.predict(position(true), "release")).toBeDefined();
    expect(model.predict(position(true), "keepClose")).toBeUndefined();
  });

  it("sets a player's next drill using comparable games and checks what happened after an early win", () => {
    const history = games(8);
    for (const [i, g] of history.entries()) {
      g.samples[0].observations = [play(0, true, i >= 4), play(2, true, i >= 4)];
    }
    const review = () => personalize(history, [], new Map([["me", "internal"]]), [], false)[0];
    const result = review();
    expect(result.progression?.detail).toMatch(/8 favorable.*0 favorable.*15 seconds/);
    expect(result.focus).toContain("recovery");
    expect(JSON.stringify(result)).not.toMatch(/internal|state|bronze|legend/i);
    for (const g of history) for (const o of g.samples[0].observations) delete o.followUp;
    expect(review().focus).toContain("Vary");
    history[0].samples[0].observations.forEach(o => { o.role = "last"; });
    expect(review().progression).toBeUndefined();
  });
});
