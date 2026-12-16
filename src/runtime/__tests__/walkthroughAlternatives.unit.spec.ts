import type {
  WalkthroughCoachFrame as Frame, WalkthroughCoachPlayer as Player, WalkthroughSuggestion as Note,
} from "../walkthroughCoaching";
import { reviewAlternatives } from "../walkthroughAlternatives";
import { attachDecisionStates } from "../walkthroughOutcomes";
import { learnMatch } from "../walkthroughLearningSamples";

const players: Player[] = [
  { id: "me", team: 0, linked: true }, { id: "mate", team: 0, linked: false },
  { id: "near", team: 1, linked: false }, { id: "deep", team: 1, linked: false },
];
const note = (role: "first" | "last" = "first"): Note =>
  ({ t: 36000, playerId: "me", context: { role, zone: "midfield" }, title: "Read", detail: "", kind: "decision",
    options: [] });
const possession = () => Array.from({ length: 6 }, (_, i): Frame => {
  const y = 500 * (i - 1) - 1000;
  return {
    t: 35000 + i * 1000, ball: [0, y, 93], cars: [
      { id: "me", p: [0, y - 140, 17], v: [0, 500, 0], facing: [0, 1], boost: 40 },
      { id: "mate", p: [-1800, -3850, 17] },
      { id: "near", p: [1700 + i * 300, 600, 17] }, { id: "deep", p: [0, 3400, 17] },
    ],
  };
});
function insight(frames: Frame[], point = note(), events: { t: number; label: string }[] = []) {
  const report = { players, events, teamSize: 2, sampleMs: 1000, suggestions: [point] };
  reviewAlternatives([], report, frames, []);
  return point.insight;
}

describe("comparing feasible options from the decision point", () => {
  it("lets the first player advance when a defender retreats, even with no historical model", () => {
    const frames = possession();
    const answer = insight(frames);
    expect(answer?.alternatives?.map(a => a.action)).toEqual(["Keep it close", "Play it ahead"]);
    expect(answer?.takeaway).toMatch(/advance/);
    expect(answer?.forecast).toBeUndefined();
    expect(JSON.stringify(answer)).not.toMatch(/goal line|%/i);
    const mirrored = possession();
    for (const f of mirrored) {
      f.ball![0] *= -1;
      for (const car of f.cars) car.p[0] *= -1;
    }
    expect(insight(mirrored)).toEqual(answer);
    // The estimate cannot use later telemetry or a later team's success.
    frames[5].cars[2].p = [0, 2000, 17];
    expect(insight(frames, note(), [{ t: 40000, label: "Orange goal" }])).toEqual(answer);
  });

  it("keeps the short touch available when a deeper defender can block a longer one", () => {
    const frames = possession();
    for (const f of frames) f.cars[3].p = [0, 1050, 17];
    const answer = insight(frames);
    expect(answer?.alternatives?.[1].detail).toMatch(/defender could reach/);
    expect(answer?.takeaway).toMatch(/softer touch/);
  });

  it("checks the second challenger and current threat before suggesting space", () => {
    const frames = possession();
    frames[1].cars[3].p = [0, 1300, 17];
    expect(insight(frames)?.alternatives).toBeUndefined();
    frames[2].cars[3].p = [0, -150, 17];
    expect(insight(frames)?.alternatives).toBeUndefined();
    const shot = possession();
    const onBall = insight(shot);
    expect(onBall?.alternatives).toHaveLength(2);
    shot[2].ball = [0, -3100, 93];
    expect(insight(shot)).toEqual(onBall);
    // Only a path that is already dangerous at the decision can suppress
    // these options. Do not import a deflection from the following second.
    shot[0].ball = [0, 940, 93];
    expect(insight(shot)?.alternatives).toBeUndefined();
  });

  it.each(["cut", "roster", "demo", "role", "air", "turn", "wall", "high", "execution"])(
    "skips unsuitable %s comparisons", issue => {
      const frames = possession(), point = note(issue === "role" ? "last" : "first");
      if (issue === "cut") frames[0].cut = true;
      if (issue === "roster") frames[0].cars.pop();
      if (issue === "air") frames[1].cars[2].p[2] = 400;
      if (issue === "turn") frames[1].cars[0].facing = [0, -1];
      if (issue === "wall") frames[1].ball![0] = 4000;
      if (issue === "high") frames[1].ball![2] = 600;
      if (issue === "execution") point.kind = "execution";
      const events = issue === "demo" ? [{ t: 35900, label: "Demolition" }] : [];
      expect(insight(frames, point, events)).toBeUndefined();
    });

  it("compares defending paths and stops at a possible intervening touch", () => {
    const frames = possession();
    for (const [i, f] of frames.entries()) {
      const y = -900 - i * 200;
      f.ball = [0, y, 93];
      f.cars[0] = { id: "me", p: [0, -3400 + 200 * i, 17], boost: 0, facing: [0, 1] };
      f.cars[1].p = [2100, 1000, 17];
      f.cars[2].p = [0, y + 470, 17];
    }
    const advice = insight(frames, note("last"));
    expect(advice?.alternatives?.map(a => a.action)).toEqual(["Close the gap", "Contain the attacker"]);
    frames[1].cars[2].v = [0, -1100, 0];
    expect(insight(frames, note("last"))?.alternatives).toBeUndefined();
  });

  it("teaches a good repeatable decision and keeps private features out of the report", () => {
    const frames = possession();
    const samples = learnMatch(players, frames, [], 2, 1000, []);
    attachDecisionStates(players, frames, 2, samples);
    expect(samples[0].observations[0].state).toHaveLength(11);
    const report = { players, events: [], teamSize: 2, sampleMs: 1000, suggestions: [] as Note[] };
    reviewAlternatives([], report, frames, samples);
    expect(report.suggestions[0]?.recordedChoice).toMatch(/kept it close/);
    expect(report.suggestions[0]?.insight?.alternatives).toHaveLength(2);
    expect(JSON.stringify(report)).not.toMatch(/"state"|"motion"|"probabilities"/);
  });
});
