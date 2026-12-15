import { collectCoach, type CoachMinute } from "../analyticsCoachIndex";
import { WalkthroughTimeline } from "../walkthroughTimeline";
import { WalkthroughFormat } from "../walkthroughFormat";
import type { PlayerContext } from "../../services/companionProtocol";

const car = { X: 0, Y: 0, Z: 17 };
const frame = (second: number, teamSize: number, opponentSize: number): PlayerContext => ({
  kind: "playerContext", source: "live", second, utc: new Date(second * 1000).toISOString(),
  selfTeam: 0, teamSize, opponentSize, self: { ...car, Y: -1700 },
  teammates: Array.from({ length: teamSize - 1 }, (_, slot) => ({ ...car, slot, Y: 1000 + slot * 500 })),
  opponents: Array.from({ length: opponentSize }, (_, slot) => ({ ...car, slot, X: 1000 + slot * 500 })),
  ball: { ...car, Y: 1600, Z: 95 },
});
describe("walkthrough match format", () => {
  it.each([[1, 1], [2, 2], [3, 3], [4, 4], [10, 1], [11, 2], [13, 3], [6, null], [73, null]])(
    "uses a known live playlist %s even without car positions", (playlist, expected) => {
      const minutes = new Map<string, CoachMinute>();
      collectCoach(minutes, { capture: "test", seq: 1, record: {
        kind: "sample", utc: new Date(0).toISOString(), self: { TeamNum: 1 },
        game: { Arena: "Stadium_P", PlaylistId: playlist },
      } });
      const timeline = new WalkthroughTimeline(2000, 1000);
      timeline.personal(0, [...minutes.values()][0].frames[0], "p0", "Owner", "main");
      const match = timeline.finish();
      expect(match.teamSize).toBe(expected);
      expect(match.suggestions).toEqual([]);
    }
  );
  it("carries the full live roster across a demo and a short team without relabeling the match", () => {
    const timeline = new WalkthroughTimeline(5000, 1000);
    timeline.arena = "Stadium_P";
    for (let i = 0; i <= 5; i++) {
      const f = i === 5 ? frame(i, 2, 2) : frame(i, 3, 3);
      if (i === 4) f.teammates[0].car = { bDemolished: true };
      timeline.context(i * 1000, f, "p0", "Owner", "main", new Map());
    }
    const match = timeline.finish();
    expect(match.teamSize).toBe(3);
    expect(match.roles[0].spans).toEqual([{ t: 0, end: 4000, role: "last" }]);
  });
  it("uses position counts or a final scoreboard without summing visible cars from different cameras", () => {
    const timeline = new WalkthroughTimeline(8000, 1000);
    for (const scope of ["a", "b", "c"]) {
      timeline.personal(0, { at: 0, seq: 1, source: "replay", blue: 2, orange: 2, side: 0 }, scope, scope, scope);
    }
    expect(timeline.finish().teamSize).toBe(2);
    const f = frame(0, 2, 1);
    f.finalScoreboard = { self: { Score: 4 }, selfTeam: 0, teamSize: 2, opponentSize: 2, teammates: [], opponents: [] };
    const board = new WalkthroughFormat();
    board.context(f);
    expect(board.size).toBe(2);
  });
  it("ignores scoreboard-only substitutes only after repeated simultaneous observations", () => {
    const format = new WalkthroughFormat();
    format.observe(2, 5, true);
    for (let second = 0; second < 7; second++) {
      const f = frame(second, 2, 2);
      f.opponentSize = 5;
      f.opponents.push({ car: { Score: 10 } });
      format.context(f);
      format.context(f);
    }
    expect(format.size).toBeNull();
    format.context(frame(7, 2, 2));
    expect(format.size).toBe(2);
    format.observe(3, 3);
    expect(format.size).toBeNull();
  });
  it("does not infer a format from incomplete or conflicting counts", () => {
    const format = new WalkthroughFormat();
    format.observe(3, 2);
    format.observe(2, 3);
    expect(format.size).toBeNull();
    format.observe(3, 3, true);
    format.observe(2, 2, true);
    expect(format.size).toBeNull();
    const legacy = new WalkthroughFormat();
    for (let i = 0; i < 30; i++) legacy.context({ ...frame(i, 2, 2), teamSize: undefined, opponentSize: undefined });
    expect(legacy.size).toBeNull();
  });
});
