import { analyzeWalkthrough, type WalkthroughCoachFrame as Frame,
  type WalkthroughCoachPlayer as Player } from "../walkthroughCoaching";
import type { MatchSample } from "../walkthroughLearningSamples";
import { measuredPlay } from "../walkthroughMeasuredPlay";
import { attachDecisionStates } from "../walkthroughOutcomes";
import { explainRoles } from "../walkthroughRoles";

const players: Player[] = ["me", "mate", "near", "far"].map((id, i) => ({
  id, linked: true, team: i < 2 ? 0 : 1,
}));
const roster = new Map(players.map(p => [p.id, p]));
function game(covered = true): Frame[] {
  return Array.from({ length: 36 }, (_, s) => {
    const y = -2600 + 40 * s, step = covered ? Math.max(0, Math.min(1, (s - 17) / 2)) : 1;
    return {
      ball: [0, y, 93], t: s * 1000,
      cars: [
        { id: "me", p: [0, y - 150, 17] }, { id: "mate", p: [700 * step, y - 1100 + 1200 * step, 17] },
        { id: "near", p: [0, y + 1900, 17] }, { id: "far", p: [2500, 2200, 17] },
      ],
    };
  });
}
const review = (frames: Frame[]) => measuredPlay(frames, [], roster, 2, 1000).at(20, "me", 0);

describe("the play leading up to a decision", () => {
  it("distinguishes a teammate leaving cover from one who was already up at the same position", () => {
    const frames = game(), earlierPush = game(false);
    expect(frames[20]).toEqual(earlierPush[20]);
    const read = review(frames);
    expect(read.buildup?.vector[0]).toBe(15);
    expect(read.buildup?.lostCover).toBe(true);
    expect(read.evidence.before).toMatch(/moved up from central cover/);
    expect(explainRoles(frames[20], roster, "me", 0, 2, read)?.first?.advanced).toMatch(/until cover returns/);
    expect(review(earlierPush).buildup?.lostCover).toBe(false);
    frames[4].cut = true;
    expect(review(frames).buildup).toEqual(read.buildup);
  });

  it.each(["Goal", "Kickoff", "Demolition", "Play resumed"])("restarts the lookback at %s", label => {
    const frames = game();
    const play = measuredPlay(frames, [{ t: 15000, label }], roster, 2, 1000);
    expect(play.buildup(17, "me", 0)).toBeUndefined();
    expect(play.buildup(20, "me", 0)?.vector[0]).toBe(5);
  });

  it("ignores moving samples during a reported pause or countdown", () => {
    const frames = game();
    expect(analyzeWalkthrough(players, frames, [], true, 2).length).toBeGreaterThan(0);
    for (const label of ["Pause", "Countdown"]) {
      const events = [{ t: 0, label }];
      expect(analyzeWalkthrough(players, frames, events, true, 2)).toEqual([]);
      expect(measuredPlay(frames, events, roster, 2, 1000).buildup(20, "me", 0)).toBeUndefined();
    }
  });

  it("drops stale pressure and does not join two separate spells into a warning", () => {
    const frames = game(false);
    const pressure = (s: number) => {
      const f = frames[s], y = f.ball![1];
      f.cars[0].p[1] = y - 1500;
      f.cars[2].p[1] = y + 100;
    };
    [6, 7, 8, 18].forEach(pressure);
    expect(review(frames).buildup?.caution).toBeUndefined();
    [16, 17].forEach(pressure);
    expect(review(frames).buildup?.caution).toMatch(/break out of defense/);
    frames[19].cars.pop();
    expect(review(frames).buildup).toBeUndefined();
  });

  it("uses the same inputs for learning with and without future frames and a later goal", () => {
    const frames = game();
    function sample(play: Frame[]) {
      const samples: MatchSample[] = [{ playerId: "me", tempo: 950, observations: [{
        choice: "keepClose", role: "first", scenario: "onBall", t: 20000, outcome: "positive",
      }] }];
      attachDecisionStates(players, play, 2, samples, play.length > 21 ? [{ t: 34000, label: "Goal" }] : []);
      return samples[0].observations[0];
    }
    const original = sample(frames.slice(0, 21));
    expect(original.buildup).toEqual(review(frames).buildup?.vector);
    expect(original.buildup).toHaveLength(6);
    expect(sample(frames)).toEqual(original);
  });
});
