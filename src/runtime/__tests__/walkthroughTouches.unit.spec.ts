import { WalkthroughTimeline } from "../walkthroughTimeline";
import type { CoachEvent, Side, XY } from "../analyticsCoachIndex";

const source = (team: Side = 0) => {
  const timeline = new WalkthroughTimeline(10000, 1000);
  timeline.arena = "Stadium_P";
  timeline.player("p", "Player", team, true);
  return timeline;
};
const event = (timeline: WalkthroughTimeline, t: number, patch: Partial<CoachEvent>, id = "p", scope = "s") =>
  timeline.coachEvent(t, { at: t, seq: t, kind: "replayCoach", ...patch }, id, scope);
const touch = (timeline: WalkthroughTimeline, t: number, xy: XY, side: Side, nextTeam?: Side) =>
  event(timeline, t, { event: "touch", xy, side, nextTeam });
const ball = (timeline: WalkthroughTimeline, t: number, xy: XY, segment = 0) =>
  timeline.personal(t, { at: t, seq: t, side: 0, source: "replay", segment, ball: xy }, "p", "Player", "s");

describe("walkthrough touch quality", () => {
  it("retains live-only tails and separate captures without double counting the replay-covered interval", () => {
    const timeline = source();
    for (const t of [100, 2000, 7500]) event(timeline, t, { kind: "BallHit" }, "p", "live");
    for (const t of [100, 2000, 7500]) event(timeline, t + 10, { kind: "StatfeedEvent", stat: "Shot" }, "p", "live");
    event(timeline, 1500, { event: "clock" }, "p", "replay");
    event(timeline, 1900, { event: "touch", side: 0, nextTeam: 0 }, "p", "replay");
    event(timeline, 4500, { event: "clock" }, "p", "replay");
    event(timeline, 8500, { event: "touch", side: 0, nextTeam: 1 }, "p", "reconnected");
    const quality = timeline.finish().touchQuality[0];
    expect(quality.touches.map((r) => [r.t, r.score])).toEqual([
      [100, 75],
      [1900, 62],
      [7500, 75],
      [8500, 42],
    ]);
  });

  it("excludes goal-replay and pause packets while preserving distinct active-play contacts", () => {
    const timeline = source();
    const packet = (t: number, seq: number, kind: string) => event(timeline, t, { kind, seq });
    packet(1000, 1, "BallHit");
    packet(1000, 2, "BallHit"); // Identical event timestamp.
    packet(1000, 3, "GoalScored");
    packet(1000, 4, "BallHit"); // Same time but already replaying.
    packet(2500, 5, "BallHit");
    packet(3200, 6, "CountdownBegin");
    packet(3500, 7, "RoundStarted");
    packet(4000, 8, "BallHit");
    packet(4130, 9, "BallHit"); // Two separate rapid contacts.
    packet(4400, 10, "MatchPaused");
    packet(4500, 11, "BallHit");
    packet(4700, 12, "MatchUnpaused");
    packet(5000, 13, "BallHit");
    expect(timeline.finish().touchQuality[0].touches.map((r) => r.t)).toEqual([1000, 4000, 4130, 5000]);
  });

  it("grades measured outcomes equally per contact, preserves unknowns and uses a single attributable ledger", () => {
    const timeline = source();
    timeline.player("anon", "Other car", 1, false);
    timeline.player("guest", "Guest", 1, true);
    touch(timeline, 1000, [0, 10], 0, 0);
    touch(timeline, 1100, [0, 30], 0, 1); // Two rapid but distinct touches.
    touch(timeline, 2000, [10, 100], 0);
    event(timeline, 2000, { event: "shot", xy: [10, 100], scored: true });
    touch(timeline, 3000, [50, 110], 0);
    event(timeline, 3000, { event: "shot", xy: [50, 110], scored: false });
    touch(timeline, 3500, [0, 200], 0);
    event(timeline, 3500, { event: "shot", xy: [1, 200], scored: true }); // An unanchored shot cannot grade this touch.
    event(timeline, 1005, { kind: "BallHit" }, "p", "live");
    event(timeline, 1105, { kind: "BallHit" }, "p", "live");
    event(timeline, 1900, { event: "touch", side: 1, nextTeam: 1 }, "anon");
    const quality = timeline.finish().touchQuality;
    expect(quality.map((q) => q.playerId)).toEqual(["p", "guest"]);
    expect(quality[0]).toMatchObject({ observed: 5, scored: 4, average: 70 });
    expect(quality[0].touches.map((r) => r.score)).toEqual([62, 42, 100, 75, null]);
    expect(quality[1]).toMatchObject({ observed: 0, scored: 0, average: null });
  });

  it.each([0, 1] as const)(
    "rewards an observed clearance for side %s even if the other team reaches it next",
    (side) => {
      const timeline = source(side),
        dir = side === 0 ? 1 : -1;
      touch(timeline, 1000, [0, -3800 * dir], side, side === 0 ? 1 : 0);
      for (let t = 750; t <= 2000; t += 250) ball(timeline, t, [0, (-3800 + (t - 1000) * 1.2) * dir]);
      const q = timeline.finish().touchQuality[0];
      expect(q).toMatchObject({ average: 66, touches: [{ t: 1000, detail: expect.stringContaining("12 m upfield") }] });
    }
  );

  it("recognizes a wide clearance, an upfield possession and an opposing follow-up in the central goal lane", () => {
    const timeline = source();
    const spans: [number, XY, XY, Side][] = [
      [1000, [800, -3400], [2400, -3450], 1],
      [3000, [0, 0], [0, 1400], 0],
      [5000, [1200, -2700], [0, -4000], 1],
    ];
    for (const [at, start, end, next] of spans) {
      touch(timeline, at, start, 0, next);
      for (let d = 0; d <= 1000; d += 250)
        ball(timeline, at + d, [
          start[0] + (d / 1000) * (end[0] - start[0]),
          start[1] + (d / 1000) * (end[1] - start[1]),
        ]);
    }
    expect(timeline.finish().touchQuality[0].touches.map((q) => q.score)).toEqual([60, 72, 26]);
  });

  it.each(["gap", "goal", "segment", "next touch", "deflection", "nonstandard"])(
    "withholds territorial credit across %s",
    (reason) => {
      const timeline = source();
      if (reason === "nonstandard") timeline.arena = "Unknown";
      touch(timeline, 1000, [0, -3800], 0);
      if (reason === "goal") timeline.event(1400, "Blue goal");
      if (reason === "next touch") {
        timeline.player("other", "Other", 1, true);
        event(timeline, 1450, { event: "touch", xy: [0, -3200], side: 1 }, "other");
      }
      for (let t = 1000; t <= 2000; t += 250) {
        if (reason === "gap" && t === 1250) continue;
        const x = reason === "deflection" && t >= 1750 ? (t - 1500) * 2 : 0;
        ball(timeline, t, [x, -3800 + (t - 1000) * 1.2], reason === "segment" && t >= 1500 ? 1 : 0);
      }
      expect(timeline.finish().touchQuality[0].average).toBeNull();
    }
  );

  it("accepts a live save on a unique touch, excluding nearby ambiguous or interrupted actions", () => {
    const timeline = source();
    for (const t of [1000, 2000, 2090, 3000, 4000]) event(timeline, t, { kind: "BallHit" });
    for (const t of [1025, 2050, 3070]) event(timeline, t, { kind: "StatfeedEvent", stat: "Save" });
    timeline.event(3050, "Pause");
    event(timeline, 4050, { kind: "StatfeedEvent", stat: "Goal" });
    expect(timeline.finish().touchQuality[0].touches.map((r) => r.score)).toEqual([85, null, null, null, null]);
  });

  it("counts observed single and grouped counter changes, grading only a single touch with a matching action", () => {
    const timeline = source();
    for (const [t, touches, saves, scope] of [
      [0, 0, 0, "a"],
      [1000, 1, 1, "a"],
      [2000, 3, 2, "a"],
      [5000, 8, 8, "a"],
      [5100, 50, 50, "b"],
    ] as const)
      timeline.series(
        t,
        "p",
        "Player",
        true,
        { TeamNum: 0, Touches: touches, Saves: saves },
        { Arena: "Stadium_P" },
        scope
      );
    expect(timeline.finish().touchQuality[0]).toMatchObject({
      observed: 3,
      scored: 1,
      average: 85,
      touches: [{ t: 1000, score: 85 }],
    });
  });
});
