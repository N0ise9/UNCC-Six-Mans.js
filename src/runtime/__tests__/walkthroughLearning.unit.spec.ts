import { combineSamples, personalize, type LearnedGame } from "../walkthroughLearning";
import type { MatchSample, Observation } from "../walkthroughLearningSamples";
import type { WalkthroughSuggestion } from "../walkthroughCoaching";

const users = new Map([["p0", "private-id"]]);
const play = (outcome: Observation["outcome"], t = 1000): Observation =>
  ({ choice: "keepClose", outcome, role: "first", scenario: "onBall", t });
function games(count: number, outcome: Observation["outcome"], tempo = 1500): LearnedGame[] {
  return Array.from({ length: count }, (_, i) => ({
    at: i * 400000, duration: 320000, size: 2, source: "live",
    samples: [{ observations: [play(outcome), play(outcome, 6000)], playerId: "private-id", tempo }],
  }));
}
const review = (history: LearnedGame[]) => personalize(history, [], users, [], false)[0];
const note = (t: number, role: "first" | "last" = "first"): WalkthroughSuggestion => ({
  context: { role, zone: "midfield" }, detail: "A measured decision", kind: "decision",
  options: [], playerId: "p0", t, title: "Take space",
});

describe("walkthrough pattern learning", () => {
  const stats = (retained: number, lowBoost = 0): MatchSample => ({
    counters: { boostSamples: 50, followUps: 10, goals: 1, lowBoost, retained, saves: 1, shots: 4, touches: 15 },
    observations: [], playerId: "private-id", tempo: null,
  });

  it("learns a recurring drop in next touches from live counters without claiming spatial reads", () => {
    const previous = games(8, "neutral");
    previous.forEach((game, i) => { game.samples = [stats(i < 4 ? 8 : 3)]; });
    const result = review(previous);
    expect(result).toMatchObject({ counterGames: 8, games: 8, liveGames: 8 });
    expect(result.counterSummary).toContain("44 of 80");
    expect(result.level).toBeUndefined();
    expect(result.patterns[0].detail).toMatch(/80%.*30%/);
    expect(result.focus).toMatch(/soft touch/);
    expect(review(previous.slice(1)).patterns).toEqual([]);
    previous[4].samples = [stats(9)];
    previous[5].samples = [stats(9)];
    expect(review(previous).patterns).toEqual([]);
  });

  it("can learn a boost trend and retain live statistics alongside a more detailed replay", () => {
    const previous = games(8, "neutral");
    previous.forEach((game, i) => { game.samples = [stats(4, i < 4 ? 5 : 20)]; });
    expect(review(previous).focus).toContain("small pads");
    const replay = games(1, "positive")[0].samples[0];
    const enhanced = combineSamples(replay, stats(4));
    expect(enhanced.counters?.touches).toBe(15);
    expect(enhanced.observations).toHaveLength(2);
    expect(combineSamples(enhanced, stats(4))).toEqual(enhanced);
  });

  it("requires repeated situations in distinct matches and enough clear results", () => {
    const one = games(1, "negative");
    one[0].samples[0].observations = Array.from({ length: 20 }, (_, i) => play("negative", i * 5000));
    expect(review(one).patterns).toEqual([]);
    expect(review(games(12, "neutral")).patterns).toEqual([]);
    const mixed = games(4, "neutral");
    for (const game of mixed) game.samples[0].observations[0].outcome = "positive";
    expect(review(mixed).patterns[0].detail).toContain("4 had no clear advantage");
    mixed[0].samples[0].observations[0].role = "last";
    expect(review(mixed).patterns).toEqual([]);
  });

  it("uses execution in that situation to set the next step, independently of car speed", () => {
    const slow = review(games(10, "positive", 700));
    const fast = review(games(10, "negative", 1900));
    expect(slow.focus).toContain("Vary the weight");
    expect(fast.focus).toContain("Practice a first touch");
    expect(fast.focus).toEqual(review(games(10, "negative", 700)).focus);
    expect(fast.level).toContain("68 km/h");
    expect(JSON.stringify(slow)).not.toMatch(/private-id|bronze|legend/i);
  });

  it("compares the player's own earlier games with similar buildups and ignores decisions still to come", () => {
    const history = games(10, "positive");
    for (const game of history) {
      const [first, next] = game.samples[0].observations;
      first.buildup = [15, 1, 1, 0, 1, 0];
      next.buildup = [15, -1, 1, 0, 0, 1];
    }
    const [sample] = history[0].samples;
    const notes = [note(1000), note(750)];
    personalize(history, [{ ...sample, playerId: "p0" }], users, notes, false);
    expect(notes[0].history).toContain("10 times across 10 games");
    expect(notes[0].pattern).toContain("kept the ball close 10 times in 10 earlier games");
    expect(notes[1].history).toBeUndefined();
    expect(notes[1].pattern).toBeUndefined();
  });

  it("keeps the rule and annotates only matching moments for the selected player", () => {
    const notes = [note(1000), note(1600), note(1000, "last"), { ...note(1000), playerId: "p1" }];
    const current = [{ observations: [play("negative")], playerId: "p0", tempo: null }];
    const [result] = personalize(games(10, "positive"), current, users, notes, true);
    expect(result).toMatchObject({ games: 10, liveGames: 10, pending: true, replayGames: 0 });
    expect(notes[0].history).toContain("20 times across 10 games");
    expect(notes[0].history).toContain(result.focus);
    expect(notes[0].title).toBe("Take space");
    expect(notes.slice(1).every(n => n.history === undefined)).toBe(true);
    expect(personalize([], current, users, [], true)[0]).toMatchObject({ games: 0, patterns: [], pending: true });
  });

  it("keeps the strongest evidence when personal and series perspectives overlap", () => {
    const history = games(5, "negative");
    const copy = history.map(g => ({
      ...g, at: g.at + 5000, source: "series",
      samples: [{ ...g.samples[0], observations: g.samples[0].observations.map(o =>
        ({ ...o, confirmed: true as const, outcome: "positive" as const })) }],
    }));
    const answer = review([...history, ...copy]);
    expect(answer).toMatchObject({ games: 5, liveGames: 0, seriesGames: 5 });
    expect(answer.patterns[0].detail).toContain("10 plays went your team's way");
  });

  it("gives recent outcomes more influence while keeping all earlier measurements", () => {
    const history = games(60, "positive");
    for (const game of history.slice(0, 28)) {
      for (const o of game.samples[0].observations) o.outcome = "negative";
    }
    expect(review(history).focus).toContain("Vary the weight");
    const reversed = history.map((g, i) => ({ ...g, at: history[history.length - i - 1].at }));
    expect(review(reversed).focus).toContain("Practice a first touch");
    expect(review(reversed).patterns[0].detail).toContain("120 times across 60 games");
  });

  it("limits cohort influence to matching, sufficiently large groups without exposing anyone else's counts", () => {
    const history = games(20, "neutral");
    for (const g of history.slice(-4)) g.samples[0].observations[0].outcome = "positive";
    function peer(id: string, tempo: number): MatchSample {
      return { observations: [play("positive"), play("positive", 6000),
        ...Array.from({ length: 4 }, (_, i) => ({ ...play("neutral", 12000 + i * 5000), role: "last" as const }))],
      playerId: id, tempo };
    }
    for (const g of history) g.samples.push(peer("peer1", 1500), peer("peer2", 1500), peer("peer3", 800));
    expect(review(history).focus).toContain("Practice a first touch");
    for (const g of history) g.samples[3].tempo = 1500;
    const result = review(history);
    expect(result.focus).toContain("Vary the weight");
    expect(result.patterns[0].detail).toContain("40 times across 20 games");
    expect(JSON.stringify(result)).not.toMatch(/peer[123]/);
  });
});
