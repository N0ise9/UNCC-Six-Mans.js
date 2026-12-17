import { mkdirSync, mkdtempDisposableSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { reviewAlternatives } from "../walkthroughAlternatives";
import type {
  WalkthroughCoachFrame as Frame, WalkthroughCoachPlayer as Player, WalkthroughSuggestion as Note,
} from "../walkthroughCoaching";
import { learnMotion } from "../walkthroughForecast";
import type { LearnedGame } from "../walkthroughLearning";
import type { Observation } from "../walkthroughLearningSamples";
import type { MotionPredictor } from "../walkthroughPlayForecast";
import { fitStudy, readStudy, type StudyGame } from "../walkthroughStudy";

function plays(index: number, flip = false): StudyGame {
  const at = index * 400000;
  const observations = Array.from({ length: 4 }, (_, i): Observation => {
    const home = i < 2, keep = i % 2 === 0;
    const positive = (home === keep) !== flip;
    return {
      choice: keep ? "keepClose" : "release", outcome: positive ? "positive" : "negative",
      followUp: { kind: "shot", outcome: positive ? "negative" : "positive", seconds: 15 },
      role: "first", scenario: "onBall", t: i * 18000,
      state: [home ? -0.5 : 1.3, 0, 0.1, 2.3, 2.4, 1, 0, 0, 0.3, 0, 0.9],
    };
  });
  return { at, end: at + 310000, size: 2, observations };
}
const games = (count: number) => Array.from({ length: count }, (_, i) => plays(i));
const before = 1e12;

describe("opt-in local replay study", () => {
  it("loads only the explicit test folder and fails closed on missing or corrupt input", async () => {
    const dir = mkdtempDisposableSync(join(tmpdir(), "norm-study-"));
    try {
      const folder = join(dir.path, "Norm Replay Study");
      mkdirSync(folder);
      const read = () => readStudy(2, before, dir.path);
      expect(await read()).toBeUndefined();
      const file = join(folder, "model.json");
      for (const invalid of ["", "null", "{", "{}", '{"version":1,"games":[]}',
        JSON.stringify({ version: 2, games: games(10) }), JSON.stringify({ version: 1, games: [null] }),
        JSON.stringify({ version: 1, games: [{ ...plays(1), name: "not accepted" }] })]) {
        writeFileSync(file, invalid);
        expect(await read()).toBeUndefined();
      }
      writeFileSync(file, JSON.stringify({ version: 1, games: games(48) }));
      expect((await read())?.short.passed).toBe(true);
      expect(await readStudy(2, before)).toBeUndefined();
      writeFileSync(file, "bad");
      expect(await read()).toBeUndefined();
    } finally { dir.remove(); }
  });

  it("keeps only same-format, strictly prior, non-overlapping recordings", () => {
    const complete = plays(1), cutoff = plays(4).end;
    const rows = [plays(4), complete, plays(5), complete, plays(2),
      { ...plays(0), size: 3 }, { ...plays(3), end: cutoff + 1 },
      { ...plays(1), at: complete.at + 10 }];
    expect(fitStudy(rows, 2, cutoff)?.games).toBe(2);
    expect(fitStudy(rows, 1, cutoff)).toBeUndefined();
    expect(fitStudy(rows, 2, complete.end)).toBeUndefined();
    expect(fitStudy(games(300), 2, before)?.games).toBe(240);
    expect(fitStudy([{ ...plays(1), motion: { version: 1, size: 2, rows: [[1, 2, 7, 0, 1]] } }], 2, before))
      .toBeUndefined();
    for (const bad of [{ state: [1] }, { choice: "push" }, { role: "solo" }, { buildup: [1] },
      { outcome: "biased" }, { playerId: "private" }, { followUp: {} }]) {
      const row = plays(1);
      Object.assign(row.observations[0], bad);
      expect(fitStudy([row], 2, before)).toBeUndefined();
    }
  });

  it("retains chronological holdout gates and attributes only fallback outcome predictions", () => {
    const rows = games(48);
    const study = fitStudy(rows, 2, before)!;
    expect(study.short.passed && study.long.passed).toBe(true);
    expect(fitStudy(games(10), 2, before)?.short.passed).toBe(false);
    const drift = rows.map((g, i) => i >= 36 ? plays(i, true) : g);
    expect(fitStudy(drift, 2, before)?.short.passed).toBe(false);
    const players: Player[] = ["me", "mate", "near", "deep"].map((id, i) =>
      ({ id, team: i < 2 ? 0 : 1, linked: i === 0 }));
    const frames = Array.from({ length: 6 }, (_, i): Frame => {
      const y = 500 * (i - 1) - 1000;
      return { t: 35000 + i * 1000, ball: [0, y, 93], cars: [
        { id: "me", p: [0, y - 140, 17], v: [0, 500, 0], facing: [0, 1], boost: 40 },
        { id: "mate", p: [-1800, -3850, 17] }, { id: "near", p: [1700 + i * 300, 600, 17] },
        { id: "deep", p: [0, 3400, 17] },
      ] };
    });
    const compare = (history: LearnedGame[]) => {
      const point: Note = { t: 36000, playerId: "me", context: { role: "first", zone: "midfield" },
        title: "Read", detail: "", kind: "decision", options: [] };
      reviewAlternatives(history, { players, events: [], teamSize: 2, sampleMs: 1000, suggestions: [point] },
        frames, [], undefined, "analytics", undefined, undefined, study);
      return point.insight?.forecast;
    };
    expect(compare([])).toMatch(/separate replay study.*next three seconds/);
    const local = rows.map(({ at, size, observations }) => ({ at, size, duration: 310000, source: "live",
      samples: [{ observations, tempo: null, playerId: "personal" }] }));
    expect(compare(local)).toMatch(/^Across players/);
    expect(compare(local)).not.toMatch(/study|personal/);
  });

  it("fills missing motion contexts with validated estimates and preserves supported local predictions", () => {
    const players: Player[] = [{ id: "a", team: 0, linked: false, tracked: true }, { id: "b", team: 1, linked: true }];
    const make = (sign: number) => Array.from({ length: 24 }, (_, i) => [-1, 0, 1].map((j): Frame => ({
      t: (4 * i + j + 1) * 1000, ball: [300 + 100 * j, 900, 93],
      cars: [{ id: "a", p: j === 1 ? [450, -1000 + 650 * sign, 17] : [850 * j, -1000, 17],
        v: [800, 0, 0], facing: [0.8, 0.6], boost: 65 }, { id: "b", p: [1800, 3200, 17] }],
    }))).flat();
    const frames = make(1), motion = learnMotion(players, frames, [], 1, 1000)!;
    const rows = games(9).map(({ at, end }) => ({ at, end, size: 1, observations: [], motion }));
    const compare = (history: LearnedGame[], n: number) => {
      const point: Note = { t: 1000, playerId: "b", context: { role: "solo", zone: "midfield" },
        title: "Read", detail: "", kind: "decision", options: [] };
      let predictor: MotionPredictor | undefined;
      const validation = reviewAlternatives(history,
        { players, events: [], teamSize: 1, sampleMs: 1000, suggestions: [point] },
        frames.slice(0, 3), [], undefined, "chat", undefined, p => { predictor = p; },
        fitStudy(rows.slice(0, n), 1, before));
      const prediction = predictor?.(frames[0], frames[1], new Map(players.map(p => [p.id, p])), "a");
      return { text: point.insight?.basis, validation: validation.get("b"), prediction };
    };
    expect(compare([], 3).prediction).toBeUndefined();
    const answer = compare([], 9);
    expect(answer.prediction?.action).toMatch(/toward/);
    expect(answer.text).toMatch(/separate replay study/);
    expect(answer.validation).toMatch(/Separate replay study/);
    const away = learnMotion(players, make(-1), [], 1, 1000);
    const local = rows.map(({ at }) => ({ at, size: 1, duration: 310000, source: "live",
      samples: [{ observations: [], tempo: null, playerId: "personal", motion: away }] }));
    const guild = compare(local, 9);
    expect(guild.prediction?.action).toMatch(/away/);
    expect(JSON.stringify(guild)).not.toMatch(/study|personal|professional/i);
  });
});
