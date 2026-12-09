import { RocketPlaystyleWindow } from "../rocketPlaystyle";

const capture = "d05b7007-f799-4c0e-ad06-d27dec17fd88";

describe("Rocket League playstyle observations", () => {
  it("weights observed seconds equally and distinguishes false car flags from missing ones", () => {
    const window = new RocketPlaystyleWindow();
    function observe(seq: number, ms: number, self: object, game = {}) {
      window.observe({ capture, record: { game, kind: "sample", self, utc: new Date(ms).toISOString() }, seq });
    }
    // The second containing 120 updates and the second containing one update each get one snapshot.
    observe(130, 1150, { Boost: 90, Speed: 82.8, Touches: 8, bOnGround: false });
    for (let i = 0; i < 120; i++) {
      observe(i + 1, i * 8, { Boost: 10, Touches: 7, bBoosting: true, bOnGround: true });
    }
    observe(140, 2200, { Boost: 100, Touches: 20 }, { bReplay: true });
    observe(141, 2300, { bHasCar: false });
    observe(142, 2400, { bDemolished: true });
    observe(143, 2500, { bOnWall: true }, { bHasWinner: true });
    observe(210, 3250, { Touches: 18 });
    observe(211, 3500, { Touches: 19 });

    const evidence = window.summary("recent uploads");
    expect(evidence.coverage.observedPlaytime).toBe("3 seconds");
    expect(evidence.coverage.firstSampleUtc).toBe(new Date(0).toISOString());
    expect(evidence.coverage.lastSampleUtc).toBe(new Date(3500).toISOString());
    expect(evidence.carSnapshots.boostAmountOutOf100).toEqual({ average: 50, samples: 2 });
    expect(evidence.carSnapshots.carSpeedKmh).toEqual({ average: 82.8, samples: 1 });
    expect(evidence.carFlags.Boosting).toEqual({ reportedFalse: 0, reportedTrue: 1, unreported: 2 });
    expect(evidence.carFlags.OnGround).toEqual({ reportedFalse: 1, reportedTrue: 1, unreported: 1 });
    expect(evidence.carFlags).not.toHaveProperty("OnWall");
    expect(evidence.measuredScoreboardIncreases).toEqual({ Touches: 2 });
  });

  it("counts repeated events from overlapping archives once and distinguishes partial recordings", () => {
    const window = new RocketPlaystyleWindow();
    const hit = { capture, record: { Location: { Z: 300 }, PostHitSpeed: 90, kind: "BallHit" }, seq: 4 };
    window.observe({ capture: "da8d8636-ad31-49d7-a082-23e6749d7c41", record: { kind: "replayPosition" }, seq: 1 });
    window.observe({ capture, record: { kind: "end", partial: true }, seq: 10 });
    window.observe(hit);
    window.observe({ capture, record: { kind: "start" }, seq: 0 });
    window.observe(hit);
    window.observe({ capture, record: { kind: "StatfeedEvent", stat: "Clear" }, seq: 6 });
    window.observe({ capture, record: { kind: "GoalScored", ownGoalScored: false }, seq: 7 });
    const evidence = window.summary("recent uploads");
    expect(evidence.coverage).toMatchObject({ partialEndsSeen: 1, recordingsSeen: 1, startAndFinishedEndSeen: 0 });
    expect(evidence.contactObservations.postHitBallSpeedKmh).toEqual({ average: 90, samples: 1 });
    expect(evidence.contactObservations.percentOfContactsAtOrAbove3Meters).toEqual({ average: 100, samples: 1 });
    expect(evidence.recordedPlayerEvents).toEqual({ BallHit: 1, Clear: 1 });
    expect(evidence.carSnapshots).toEqual({});
  });
});
