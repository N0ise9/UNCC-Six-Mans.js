import type { PlayerContext } from "../../services/companionProtocol";
import { collectCoach, type CoachMinute } from "../analyticsCoachIndex";
import type { MatchSample } from "../walkthroughLearningSamples";
import { WalkthroughTimeline } from "../walkthroughTimeline";

const point = (X: number, Y: number, Z = 17) => ({ X, Y, Z });
function tick(second: number, game = {}, car = {}) {
  const t = second * 1000, utc = new Date(t).toISOString(), y = -2250 + 450 * second;
  const location = point(0, y - 150);
  const minutes = new Map<string, CoachMinute>();
  // Use the real indexer. The ordinary sample contains the owner's car and
  // the playlist. The separate one-second observation supplies the ball.
  collectCoach(minutes, { capture: "main", seq: second, record: {
    kind: "sample", utc, self: { TeamNum: 0, Location: location, ...car },
    game: { PlaylistId: 11, bHasWinner: false, bReplay: false, ...game },
  } });
  const frame = Object.values([...minutes.values()][0].frames)[0];
  const context: PlayerContext = {
    kind: "playerContext", source: "live", utc, second, selfTeam: 0, teamSize: 2, opponentSize: 2,
    self: { ...location, car: { Velocity: point(0, 1100, 0), Boost: 43 } },
    ball: point(0, y, 93), teammates: [{ ...point(1200, -3650), slot: 0 }],
    opponents: [{ ...point(2150, 3100), slot: 0 }, { ...point(-1700, 3600), slot: 1 }],
  };
  return { context, frame, t };
}
function add(timeline: WalkthroughTimeline, { context, frame, t }: ReturnType<typeof tick>, scope = "main") {
  timeline.personal(t, frame, "p", "Player", "main");
  timeline.context(t, context, "p", "Player", scope, new Map());
}

describe("live walkthrough measurements", () => {
  it.each([false, true])("learns from live doubles before compacting movement (history only %s)", historyOnly => {
    const timeline = new WalkthroughTimeline(11000, 1000);
    for (let i = 0; i <= 11; i++) {
      const sample = tick(i);
      expect(sample.frame.barrier).toBe(true);
      expect(sample.frame.ball).toBeUndefined();
      add(timeline, sample);
    }
    const observed: MatchSample[] = [];
    const report = timeline.finish(historyOnly, samples => observed.push(...samples));
    expect(report).toMatchObject({ arena: null, standardPitch: true, teamSize: 2 });
    expect(report.frames.every(f => !f.cut)).toBe(true);
    expect(report.frames[0].cars[0]).toEqual({ boost: 43, id: "p", p: [0, -2400, 17] });
    expect(observed).toMatchObject([{ playerId: "p", tempo: 1100 }]);
    expect(observed[0].observations[0]).toMatchObject({ choice: "keepClose", outcome: "positive", role: "first" });
  });

  it.each([{ PlaylistId: 6 }, { PlaylistId: 73 }, { PlaylistId: 10 }, { Arena: "HoopsStadium_P" }])(
    "does not infer a standard field from a roster alone or a conflicting match %p", game => {
      const timeline = new WalkthroughTimeline(4000, 1000);
      for (let i = 0; i <= 4; i++) add(timeline, tick(i, game));
      const observe = jest.fn();
      expect(timeline.finish(true, observe).standardPitch).toBe(false);
      expect(observe).not.toHaveBeenCalled();
    }
  );

  it("rejects a later conflicting arena or playlist", () => {
    for (const game of [{ Arena: "HoopsStadium_P" }, { PlaylistId: 13 }]) {
      const timeline = new WalkthroughTimeline(4000, 1000);
      for (let i = 0; i <= 4; i++) add(timeline, tick(i, i === 4 ? game : {}));
      expect(timeline.finish().standardPitch).toBe(false);
    }
  });

  it("accepts a directly measured ball but never a replay's inferred format or a car alone", () => {
    for (const kind of ["live", "replay", "car only"]) {
      const timeline = new WalkthroughTimeline(4000, 1000);
      const { frame } = tick(0);
      if (kind === "replay") frame.source = "replay";
      if (kind !== "car only") { frame.ball = [0, -2250]; frame.ballZ = 93; }
      timeline.personal(0, frame, "p", "Player", "main");
      expect(timeline.finish().standardPitch).toBe(kind === "live");
    }
  });

  it("does not complete a partial observation using a different camera", () => {
    const timeline = new WalkthroughTimeline(4000, 1000);
    const sample = tick(0);
    sample.context.teammates = [];
    add(timeline, sample);
    timeline.personal(0, { at: 0, seq: 0, source: "replay", side: 0, car: [1200, -3650], carZ: 17 },
      "other", "Partner", "other");
    const report = timeline.finish();
    expect(report.frames[0].cars).toHaveLength(4);
    expect(report.standardPitch).toBe(false);
  });

  it.each(["replay", "winner", "demo", "missing car", "missing ball", "missing player", "another capture", "cut"])(
    "keeps the break for %s even with active adjacent ticks", issue => {
      const timeline = new WalkthroughTimeline(4000, 1000);
      for (let i = 0; i <= 4; i++) {
        if (i !== 2) { add(timeline, tick(i)); continue; }
        const sample = tick(i, { bReplay: issue === "replay", bHasWinner: issue === "winner" },
          { bDemolished: issue === "demo" });
        if (issue === "missing car") sample.context.self.car!.bHasCar = false;
        if (issue === "missing ball") delete sample.context.ball;
        if (issue === "missing player") sample.context.opponents.pop();
        if (issue === "cut") timeline.personal(2000, tick(i, { bReplay: true }).frame, "p", "Player", "main");
        add(timeline, sample, issue === "another capture" ? "other" : "main");
      }
      const observe = jest.fn();
      const report = timeline.finish(false, observe);
      expect(report.standardPitch).toBe(true);
      expect(report.frames[2].cut).toBe(true);
      expect(observe).toHaveBeenCalledWith([]);
    }
  );

  it.each(["CountdownBegin", "RoundStarted", "MatchPaused", "Demolish"])(
    "does not learn a decision across %s", kind => {
      const timeline = new WalkthroughTimeline(4000, 1000);
      for (let i = 0; i <= 4; i++) add(timeline, tick(i));
      timeline.coachEvent(1500, { at: 1500, kind, seq: 20 }, "p", "main");
      const observe = jest.fn();
      timeline.finish(true, observe);
      expect(observe).toHaveBeenCalledWith([]);
    }
  );
});
