import type { CoachEvent, CoachFrame } from "../analyticsCoachIndex";
import { replayPositionOffset } from "../walkthroughReplayClock";

const start = Date.UTC(2026, 0, 1), duration = 45000;

function archive(frameTimes: number[], clockTimes: number[], offset: number) {
  const frames: Record<string, CoachFrame> = {}, events: Record<string, CoachEvent> = {};
  frameTimes.forEach((ms, seq) => { frames[seq] = { at: start + ms + offset, seq, source: "replay" }; });
  clockTimes.forEach((ms, seq) => { events[seq] = { at: start + ms, seq, kind: "replayCoach", event: "clock", ms }; });
  return [{ observations: { frames, events } }];
}

describe("archived replay position clock", () => {
  const frames = [6000, 6250, 6500, 18001, 18251, 18501, 32000, 32250];
  const clocks = [6000, 7000, 18000, 19000, 32001, 33001];

  it("recovers a constant engine offset from independent restarts and preserves the kickoff lead-in", () => {
    const rows = archive(frames, clocks, 232226);
    rows[0].observations.frames.live = { at: start, seq: 0, source: "live" };
    expect(replayPositionOffset(rows, start, duration)).toBe(232226);
    expect(rows[0].observations.frames[0].at - start - 232226).toBe(6000);
  });

  it("leaves normalized positions and single stretches alone", () => {
    expect(replayPositionOffset(archive(frames, clocks, 0), start, duration)).toBe(0);
    expect(replayPositionOffset(archive([6000, 6250], [6000, 7000], 15000), start, duration)).toBe(0);
  });

  it("can align one uninterrupted stretch when three distinct pickups agree on their exact ticks", () => {
    const times = [6000, 7000, 8000, 9000, 10000, 11000, 12000], shift = 15198;
    const rows = archive(times, times, shift), { frames, events } = rows[0].observations;
    for (const i of [1, 3, 5]) {
      frames[i].car = [i * 400, 0];
      frames[i].side = 0;
      events["pad" + i] = { seq: 100 + i, at: start + times[i], ms: times[i], kind: "replayCoach",
        event: "pickup", pad: "small", side: 0, xy: [i * 400, 110] };
    }
    expect(replayPositionOffset(rows, start, duration)).toBe(shift);
    events.pad5.xy = [0, 0];
    expect(replayPositionOffset(rows, start, duration)).toBe(0);
    delete events.pad5;
    expect(replayPositionOffset(rows, start, duration)).toBe(0);
  });

  it("rejects mismatched restarts, incomplete tracks and clocks on another time base", () => {
    expect(replayPositionOffset(archive(frames, [6000, 7000, 18250, 19250, 32001], 15000), start, duration)).toBe(0);
    const partial = archive(frames, clocks, 15000);
    delete partial[0].observations.frames[0];
    expect(replayPositionOffset(partial, start, duration)).toBe(0);
    expect(replayPositionOffset(archive(frames, clocks, 15000), start + 1000, duration)).toBe(0);
  });

  it("rejects repeated position sequences from overlapping imports", () => {
    const rows = archive(frames, clocks, 15000);
    rows[0].observations.frames[2].seq = 1;
    expect(replayPositionOffset(rows, start, duration)).toBe(0);
  });
});
