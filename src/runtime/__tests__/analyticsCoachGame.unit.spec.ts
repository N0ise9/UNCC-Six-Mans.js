import { analyzeCoachCapture } from "../analyticsCoachGame";
import { collectCoach, type CoachEvent, type CoachFrame, type CoachMinute } from "../analyticsCoachIndex";

const origin = Date.UTC(2026, 0, 4, 14);
function frame(t: number, carY: number, ballY: number, side: 0 | 1 = 0): CoachFrame {
  const s = side === 0 ? 1 : -1;
  return {
    source: "replay",
    at: origin + t,
    seq: t / 250,
    segment: 1,
    arena: "Stadium_P",
    side,
    car: [0, s * carY],
    ball: [0, s * ballY],
    format: 2,
  };
}
function event(t: number, name: string, data: Partial<CoachEvent>): CoachEvent {
  return { at: origin + t, seq: t + 200, kind: "replayCoach", event: name, ms: t, ...data };
}
describe("timestamped Rocket League coaching", () => {
  it.each([0, 1] as const)("measures goal-side recovery and observed small-pad tradeoffs on team %s", (side) => {
    const frames = [
      frame(0, 450, 800, side),
      frame(250, 450, 300, side),
      frame(500, 450, -50, side),
      frame(750, 300, -100, side),
      frame(1000, 0, -150, side),
      frame(1250, -400, -200, side),
      frame(1500, -700, -220, side),
    ];
    const e = [
      event(0, "start", {}),
      event(500, "clock", { clock: 263, boost: 12 }),
      event(750, "pickup", { pad: "small" }),
      event(1250, "clock", { clock: 262, boost: 22 }),
    ];
    const result = analyzeCoachCapture(frames, e, origin);
    expect(result.recovery).toEqual({ opportunities: 1, completed: 1, seconds: [0.8] });
    expect(result.boostRoutes[0]).toMatchObject({ start: "central", route: "small", gainSamples: 1, meanGain: 10 });
    expect(result.review[0]).toMatchObject({ kind: "recovery", clock: 263, elapsedMs: 500, trackedMs: 750 });
    expect(result.review[0].ballPath.at(-1)![1]).toBeLessThan(0.5);
    frames[3].segment = 2;
    const cut = analyzeCoachCapture(frames, e, origin);
    expect(cut.recovery.completed).toBe(0);
    expect(cut.boostRoutes).toEqual([]);
  });
  it("requires an observed follow-through and next touching team independently", () => {
    const frames = Array.from({ length: 25 }, (_, i) => {
      const f = frame(i * 250, 0, i < 6 ? -2500 : i < 12 ? 0 : -2600);
      f.ball![0] = 3000;
      return f;
    });
    const touch = event(250, "touch", { xy: [-60, -2100], nextTeam: 1 });
    const r = analyzeCoachCapture(frames, [touch], origin);
    expect(r.clearances[0]).toMatchObject({
      direction: "wall",
      count: 1,
      tracked: 1,
      returned: 1,
      exited: 1,
      retained: 0,
      opponent: 1,
    });
    expect(r.review[0].outcome).toBe("returned");
    const cut = analyzeCoachCapture(frames.slice(0, 12), [{ ...touch, nextTeam: undefined }], origin);
    expect(cut.clearances[0]).toMatchObject({ count: 1, tracked: 0, exited: 0, retained: 0, opponent: 0 });
  });
  it("keeps unknown shot outcomes and kickoff shots separate from measured misses and touches", () => {
    const frames = Array.from({ length: 26 }, (_, i) => frame(i * 250, 0, 2000));
    const game = analyzeCoachCapture(
      frames,
      [
        event(0, "kickoff", { role: "cheat", side: 0, nextTeam: 1, nextShotTeam: 0 }),
        event(500, "shot", { side: 0, xy: [0, 2000] }),
        event(2500, "shot", { side: 0, xy: [200, 2200], scored: false }),
      ],
      origin
    );
    expect(game.shots.map((s) => s.goal)).toEqual([null, false]);
    expect(game.kickoffs[0]).toMatchObject({ role: "cheat", count: 1, theirNext: 1, ourShot: 1, endAttack: 1 });
    expect(game.review.filter((v) => v.kind === "shot").map((v) => v.outcome)).toEqual(["unknown", "miss"]);
  });
  it("preserves a boundary even if an old upload arrives after a newer frame for that slot", () => {
    const minutes = new Map<string, CoachMinute>(),
      capture = "abc",
      utc = new Date(origin).toISOString();
    const record = { kind: "sample", utc, game: { Arena: "Stadium_P" }, self: { TeamNum: 0 } };
    collectCoach(minutes, { capture, seq: 2, record });
    collectCoach(minutes, { capture, seq: 1, record: { ...record, self: { TeamNum: 0, bDemolished: true } } });
    expect([...minutes.values()][0].frames[0]).toMatchObject({ barrier: true, seq: 2 });
  });
});
