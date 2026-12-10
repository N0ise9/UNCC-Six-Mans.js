import { liveClockOffset, matchPhases } from "../walkthroughLiveClock";
import { WalkthroughTimeline } from "../walkthroughTimeline";
import type { CoachEvent, Side } from "../analyticsCoachIndex";

const replay = (at: number, event: string, side?: Side): CoachEvent => ({ at, event, kind: "replayCoach", seq: at, side });
const live = (at: number, kind: string, team?: Side): CoachEvent => ({ at, kind, seq: at, team });
const offset = (a: CoachEvent[], b: CoachEvent[]) => liveClockOffset(matchPhases(a, 0, true), matchPhases(b, 0, false));

describe("live observations on a decoded replay clock", () => {
  test("matches scoring teams and independent kickoffs despite cinematic goal packets", () => {
    const expected = [replay(6205, "kickoff"), replay(22191, "goal", 1), replay(36881, "kickoff"),
      replay(214122, "goal", 0), replay(223651, "kickoff"), replay(338084, "kickoff"), replay(382973, "goal", 1)];
    const recorded = [live(19156, "RoundStarted"), live(37326, "GoalScored", 1), live(46711, "GoalScored", 0),
      live(50718, "RoundStarted"), live(229936, "GoalScored", 0), live(234068, "GoalScored", 0),
      live(238072, "RoundStarted"), live(352218, "RoundStarted"), live(398879, "GoalScored", 1), live(405883, "GoalScored", 0)];
    expect(matchPhases(recorded, 0, false).filter(p => p.kind === "goal").map(p => p.team)).toEqual([1, 0, 1]);
    expect(offset(expected, recorded)).toBe(15814);
  });

  test("requires at least two unambiguous and consistent anchors inside the clock limit", () => {
    const expected = [replay(1000, "kickoff"), replay(120000, "goal", 1), replay(180000, "kickoff")];
    expect(offset(expected, [live(125000, "GoalScored", 1)])).toBeNull();
    expect(offset(expected, [live(125000, "GoalScored", 0), live(183000, "RoundStarted")])).toBeNull();
    expect(offset(expected, [live(125000, "GoalScored", 1), live(191000, "RoundStarted")])).toBeNull();
    expect(offset(expected, [live(160000, "GoalScored", 1), live(220000, "RoundStarted")])).toBeNull();
    expect(offset(expected, [live(4000, "RoundStarted"), live(183100, "RoundStarted")])).toBe(3050);
    expect(offset([replay(10000, "kickoff"), replay(15000, "kickoff")],
      [live(12000, "RoundStarted"), live(19000, "RoundStarted")])).toBeNull();
  });

  test("retains replay coordinates, canonical goal time, scorer and distinct live stats", () => {
    const t = new WalkthroughTimeline(60000, 1000);
    const frame = { seq: 0, at: 1500, side: 1 as const };
    t.personal(1500, { ...frame, source: "replay", car: [10, 20], ball: [5, 6] }, "p", "Player", "r");
    t.personal(1509, { ...frame, source: "live", car: [30, 40], ball: [15, 16] }, "p", "Player", "l", true);
    t.coachEvent(22000, replay(22000, "goal", 1), "p", "r");
    t.coachEvent(21980, { ...live(21980, "StatfeedEvent"), stat: "Goal" }, "p", "l");
    t.coachEvent(26000, live(26000, "GoalScored", 0), "p", "l", true);
    t.coachEvent(31000, live(31000, "Demolish"), "p", "l");
    const match = t.finish();
    expect(match.frames).toHaveLength(1);
    expect(match.frames[0]).toMatchObject({ ball: [5, 6, null], cars: [{ p: [10, 20, null] }] });
    expect(match.events).toEqual([{ t: 22000, label: "Orange goal", playerId: "p" }, { t: 31000, label: "Demolition" }]);
  });

  test("requires a matching scoreboard transition to merge anonymous demo observations across sources", () => {
    const t = new WalkthroughTimeline(60000, 1000);
    const counter = (at: number, scope: string, score: number, demos: number, secondary = false) =>
      t.counters(at, scope + "/anon", { Demos: demos, Score: score }, 0, undefined, scope, secondary);
    counter(5000, "r", 18, 0);
    counter(6000, "r", 18, 1);
    counter(6500, "l", 18, 0, true);
    counter(7500, "l", 18, 1, true);
    counter(6500, "another", 40, 1, true);
    counter(7300, "another", 40, 2, true);
    expect(t.finish().events.map(e => [e.t, e.label])).toEqual([[6000, "Demolition"], [7300, "Demolition"]]);
  });
});
