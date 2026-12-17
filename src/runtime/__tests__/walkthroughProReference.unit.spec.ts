import type { WalkthroughCoachFrame as Frame, WalkthroughCoachPlayer as Player } from "../walkthroughCoaching";
import { learnMotion } from "../walkthroughForecast";
import type { Observation } from "../walkthroughLearningSamples";
import type { Position } from "../walkthroughOutcomes";
import { proReference, type ProGame, type TrainingSource } from "../walkthroughProReference";

const now = 20_000_000;
const position: Position = {
  role: "first", scenario: "onBall", state: [-0.6, 0.4, 0.2, 1.7, 2.1, 1, 0, 0.1, 0.4, 0.2, 1],
};
const history = (count = 12, overrides: Partial<Observation> = {}): ProGame[] =>
  Array.from({ length: count }, (_, i) => ({
    at: i * 400000, duration: 320000, size: 3,
    observations: [{ ...position, t: 13000, choice: "keepClose", outcome: "positive", ...overrides }],
  }));
const compare = (games: ProGame[]) => proReference(games, 3, now).compare(position);
const sample = (source: TrainingSource, count = 12, overrides: Partial<Observation> = {}) =>
  history(count, overrides).map(g => ({ ...g, source }));

describe("personal pro comparisons", () => {
  const player: Player = { id: "p0", team: 0, linked: true };
  const observed: Observation = { ...position, choice: "keepClose", outcome: "neutral", t: 4000 };
  const read = (games: ProGame[], ...observations: Observation[]) =>
    proReference(games, 3, now).proExamples([player], [{ playerId: player.id, observations, tempo: null }]);

  it("shows both observed choices against the same professional split without consulting later results", () => {
    const games = [...sample("pro"), ...sample("ssl", 18, { choice: "release" }), ...sample("elite")];
    const other: Observation = { ...observed, choice: "release", t: 16000 };
    const result = read(games, other, observed);
    const example = { playerId: "p0", role: "first", scenario: "onBall", common: "keepClose", count: 12, total: 12 };
    expect(result).toEqual([
      { ...example, t: 4000, choice: "keepClose" }, { ...example, t: 16000, choice: "release" },
    ]);
    expect(read(games, { ...observed, outcome: "negative", followUp: { kind: "goal", outcome: "negative", seconds: 9 } },
      { ...other, outcome: "positive", confirmed: true })).toEqual(result);
    expect(read(games.slice(1), observed)).toEqual([]);
  });

  it("requires independent earlier games, a stable recent tendency and only one nearest vote per match", () => {
    const games = sample("pro");
    for (const [i, game] of games.entries()) {
      if (i % 4 === 1) game.observations[0].choice = "release";
      const lessSimilar = { ...observed, choice: "release", state: [0.1, ...position.state.slice(1)] };
      game.observations.unshift(...Array(30).fill(lessSimilar));
    }
    expect(read(games, observed)).toMatchObject([{ count: 9, total: 12 }]);
    const last = games.at(-1)!;
    expect(read([...games.slice(0, -1), { ...last, size: 2 }, { ...last, at: now - last.duration },
      { ...last, at: now + 1 }], observed)).toEqual([]);
    last.observations.at(-1)!.choice = "release";
    expect(read(games, observed)).toEqual([]);
  });

  it("does not conflate roles, cover, opposing movement or reversed buildups", () => {
    const state = [...position.state];
    state[7] = 0.4;
    const games = sample("pro", 12, { state, buildup: [15, 1, 1, 0, 1, 0] });
    expect(read(games, { ...observed, role: "last" }, { ...observed, scenario: "pressure", choice: "hold" },
      { ...observed, state: state.map((v, i) => i === 5 ? 0 : v) },
      { ...observed, state: state.map((v, i) => i === 7 ? -0.4 : v) },
      { ...observed, buildup: [15, -1, 1, 0, 0, 1] })).toEqual([]);
    expect(read(games, observed)).toHaveLength(1);
  });

  it("keeps a varied and bounded set for each tracked linked player only", () => {
    const rows: Observation[] = [
      observed,
      ...(["first","support","last"] as const).map(role =>
        ({ ...observed, role, scenario: "pressure" as const, choice: "hold" as const })),
      ...(["support","last"] as const).map(role =>
        ({ ...observed, role, scenario: "support" as const, choice: "cover" as const })),
      { ...observed, role: "last", scenario: "teammatePush", choice: "cover" },
    ].map((o, i) => ({ ...o, t: 4000 * (i + 1), outcome: "positive" } as Observation));
    const games = sample("pro").map(g => ({ ...g, observations: rows }));
    const players = [player, { ...player, id: "p1" }, { ...player, id: "anon", linked: false },
      { ...player, id: "untracked", tracked: false }];
    const observations: Observation[] = [...rows, { ...observed, t: 36000 }, { ...observed, t: 40000, choice: "release" }];
    const samples = [...players.map(p => p.id), "unknown"].map(playerId => ({ playerId, observations, tempo: null }));
    const result = proReference(games, 3, now).proExamples(players, samples);
    expect(result).toHaveLength(12);
    for (const id of ["p0","p1"]) {
      const shown = result.filter(p => p.playerId === id);
      expect(shown).toHaveLength(6);
      expect(shown.some(p => p.choice !== p.common)).toBe(true);
      expect(shown.filter(p => p.choice === "keepClose")).toHaveLength(1);
    }
  });
});

describe("independent gameplay references", () => {
  it("excludes the opposite buildup, while still accepting older summaries without the extra context", () => {
    const open: Position = { ...position, buildup: [15, 1, 1, 0, 1, 0] };
    const model = proReference(history(12, { buildup: open.buildup }), 3, now);
    expect(model.compare({ ...position, buildup: [15, -1, 1, 0, 0, 1] })).toBeUndefined();
    expect(model.compare(open)).toBeDefined();
    expect(proReference(history(), 3, now).compare(open)).toBeDefined();
  });

  it("never pools decisions across reference groups and only treats missing labels as legacy pro games", () => {
    const mixed = [...sample("ssl", 11), ...sample("elite", 11), ...sample("pro", 6), ...history(5)];
    expect(compare(mixed)).toBeUndefined();
    expect(compare([...mixed, ...sample("invalid" as TrainingSource)])).toBeUndefined();
    expect(compare([...mixed, ...history(1)])).toMatch(/pro reference.*12 of 12/);
    expect(compare([...mixed, ...sample("elite", 1)])).toMatch(/high-level matches.*12 of 12/);
    expect(compare([...mixed, ...sample("ssl", 1)])).toMatch(/SSL ranked matches.*12 of 12/);
  });

  it("prefers SSL for individual reads and validates agreement and later outcomes separately by source", () => {
    const pro = sample("pro", 20);
    const elite = sample("elite", 16, { choice: "release" });
    const ssl = sample("ssl");
    const mixed = [...pro, ...elite, ...ssl];
    expect(compare(mixed)).toMatch(/SSL ranked.*kept the ball close in 12 of 12/);
    // The caller's tactical veto still applies even if a lower priority
    // source would support a different choice.
    expect(proReference(mixed, 3, now).compare(position, c => c !== "keepClose")).toBeUndefined();
    for (const g of ssl.slice(-4)) g.observations[0].choice = "release";
    expect(compare(mixed)).toMatch(/high-level matches.*played the ball ahead in 16 of 16/);
    for (const g of elite) g.observations[0].followUp = { kind: "shot", seconds: 15, outcome: "negative" };
    expect(compare(mixed)).toMatch(/pro reference.*kept the ball close in 20 of 20/);
  });

  it("prioritizes team cover without replacing ranked caution with a coordinated push", () => {
    const support: Position = { ...position, role: "support", scenario: "support" };
    const ranked = sample("ssl", 15, { ...support, choice: "cover" });
    const team = sample("pro", 12, { ...support, choice: "push" });
    const read = () => proReference([...ranked, ...team], 3, now).compare(support);
    expect(read()).toMatch(/SSL ranked.*stayed behind the ball in 15 of 15/);
    for (const g of team) g.observations[0].choice = "cover";
    for (const g of ranked) g.observations[0].choice = "push";
    expect(read()).toMatch(/pro reference.*stayed behind the ball in 12 of 12/);
  });

  it.each(["ssl", "elite", "pro"] as const)("checks last-player and shared-challenge risks in %s games", source => {
    const read = (p: Position, choice: Observation["choice"]) =>
      proReference(sample(source, 12, { ...p, choice }), 3, now).compare(p);
    const last: Position = { ...position, role: "last", scenario: "pressure" };
    expect(read(last, "hold")).toMatch(/between the ball and goal/);
    expect(read(last, "closeDown")).toBeUndefined();
    expect(read({ ...last, scenario: "support" }, "push")).toBeUndefined();
    expect(read({ ...position, scenario: "teammatePush" }, "push")).toBeUndefined();
    const exposed = { ...position, state: position.state.map((v, i) => i === 5 ? 0 : v) };
    expect(read({ ...exposed, scenario: "support" }, "push")).toBeUndefined();
    expect(read({ ...exposed, scenario: "pressure" }, "closeDown")).toBeUndefined();
  });

  it("takes one comparable position per match and chooses by geometry before seeing the result", () => {
    const games = history();
    for (let i = 0; i < games.length; i++) {
      const row = games[i].observations[0];
      if (i % 4 === 0) row.choice = "release";
      const other = { ...row, choice: "release" as const, state: [0.1, ...position.state.slice(1)] };
      games[i].observations.unshift(...Array(30).fill(other));
    }
    const snapshot = JSON.stringify(games);
    expect(compare(games)).toMatch(/pro reference.*kept the ball close in 9 of 12 similar 3v3 plays/i);
    expect(JSON.stringify(games)).toEqual(snapshot);
    expect(compare(games.slice(0, 1))).toBeUndefined();
    for (const g of games) g.observations.at(-1)!.outcome = "negative";
    expect(compare(games)).toBeUndefined();
  });

  it("uses only matches in this format that ended strictly before the current match", () => {
    const games = history(11);
    const g = games[0];
    expect(compare([...games, { ...g, at: now - g.duration }, { ...g, at: now - 1 }, { ...g, at: now + 1 },
      { ...g, duration: 0 }, { ...g, size: 2 }])).toBeUndefined();
    expect(compare([...games, { ...g, at: now - g.duration - 1 }])).toBeDefined();
    expect(proReference(history(), 3, NaN).compare(position)).toBeUndefined();
  });

  it("matches role, scenario, field position, cover, pressure and ball movement", () => {
    const reference = proReference(history(), 3, now);
    expect(reference.compare({ ...position, role: "support" })).toBeUndefined();
    expect(reference.compare({ ...position, scenario: "pressure" })).toBeUndefined();
    expect(reference.compare({ ...position, state: [] })).toBeUndefined();
    for (const [index, value] of [[0, 1.2], [3, 0.2], [5, 0], [8, -1.2], [10, NaN]]) {
      const state = [...position.state];
      state[index] = value;
      expect(reference.compare({ ...position, state })).toBeUndefined();
    }
    expect(compare(history(16, { state: [] }))).toBeUndefined();
    expect(compare(history(16, { t: 500000 }))).toBeUndefined();
    expect(compare(history(16, { choice: "cover" }))).toBeUndefined();
  });

  it("abstains when newer matches disagree or the same response repeatedly ends badly", () => {
    const games = history();
    for (const game of games.slice(-4)) game.observations[0].choice = "release";
    expect(compare(games)).toBeUndefined();
    expect(compare(games.reverse())).toBeUndefined();
    expect(compare(history(16, { outcome: "neutral" }))).toBeUndefined();
    expect(compare(history(16, { followUp: { kind: "goal", outcome: "negative", seconds: 9 } }))).toBeUndefined();
  });

  it("defers to blocked paths, teammate commitments and missing cover", () => {
    expect(proReference(history(), 3, now).compare(position, c => c === "release")).toBeUndefined();
    const support: Position = { ...position, role: "support", scenario: "support" };
    const read = (p: Position, choice: Observation["choice"]) =>
      proReference(history(12, { ...p, choice }), 3, now).compare(p);
    expect(read(support, "push")).toMatch(/moved upfield/);
    expect(read({ ...support, scenario: "teammatePush" }, "push")).toBeUndefined();
    const exposed = { ...position, state: position.state.map((x, i) => i === 5 ? 0 : x) };
    expect(read({ ...exposed, scenario: "support" }, "push")).toBeUndefined();
    expect(read({ ...exposed, scenario: "pressure" }, "closeDown")).toBeUndefined();
  });

  it("reports a team tendency without identifying a player or treating it as personal advice", () => {
    const read: Position = { role: "last", scenario: "teammatePush",
      state: [0.2, 0.2, 1, 0.8, 0.6, 0, 0.4, 0, 0, 0, 0.6] };
    const games = history(12, { ...read, choice: "cover" });
    const text = proReference(games, 3, now).compare(read);
    expect(text).toMatch(/pro reference.*stayed behind the ball.*blocked touch/i);
    expect(text).not.toMatch(/13000|320000|you should|your team|will win/i);
  });

  it("requires movement to validate on newer pro games and keeps it separate from the actual opponent", () => {
    const players: Player[] = [
      { id: "private", team: 0, linked: false }, { id: "viewer", team: 1, linked: true },
    ];
    const roster = new Map(players.map(p => [p.id, p]));
    const plays = (turn: number): Frame[] => Array.from({ length: 24 }, (_, i) =>
      [-1, 0, 1].map((step): Frame => ({
        t: 4000 * i + 1000 * (step + 1), ball: [300, 900, 93],
        cars: [
          { id: "private", p: step === 1 ? [450, -1000 + turn, 17] : [800 * step, -1000, 17] },
          { id: "viewer", p: [1800, 3200, 17] },
        ],
      }))).flat();
    const toward = learnMotion(players, plays(650), [], 1, 1000)!;
    const away = learnMotion(players, plays(-650), [], 1, 1000)!;
    const [before, here] = plays(650);
    const forecast = (games: ProGame[]) => proReference(games, 1, now).forecast(before, here, roster, "private");
    const games = history(9).map(g => ({ ...g, size: 1, observations: [], motion: toward }));
    expect(forecast(games)).toMatch(/pro reference.*toward.*next second/i);
    expect(forecast(games)).not.toMatch(/private|viewer|your opponent|will/i);
    const ranked = games.map(g => ({ ...g, source: "ssl" as const, motion: away }));
    const elite = games.map(g => ({ ...g, source: "elite" as const }));
    expect(forecast([...games, ...elite, ...ranked])).toMatch(/SSL ranked.*away/);
    // Nine compatible games would pass if combined. Three per source cannot
    // validate a model on two or more held-out matches.
    expect(forecast([...games.slice(0, 3), ...elite.slice(0, 3),
      ...ranked.slice(0, 3).map(g => ({ ...g, motion: toward }))])).toBeUndefined();
    for (const g of ranked.slice(-3)) g.motion = toward;
    expect(forecast([...ranked, ...games, ...elite])).toMatch(/high-level matches.*toward/);
    expect(forecast([...ranked, ...games])).toMatch(/pro reference.*toward/);
    expect(forecast(games.map((g, i) => i < 6 ? g : { ...g, motion: away }))).toBeUndefined();
    expect(forecast(games.map((g, i) => i < 3 ? g : { ...g, at: now }))).toBeUndefined();
    expect(forecast(games.map(g => ({ ...g, size: 3 })))).toBeUndefined();
    here.cut = true;
    expect(forecast(games)).toBeUndefined();
  });
});
