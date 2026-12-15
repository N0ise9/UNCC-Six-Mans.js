import type { PlayerContext } from "../../services/companionProtocol";
import type { StoredContextCar } from "../walkthroughIdentity";
import type { MatchSample } from "../walkthroughLearningSamples";
import { WalkthroughTimeline } from "../walkthroughTimeline";

const names = new Map([["ref", { id: "guest", name: "Partner" }]]);
function tick(second: number, touches: number[], boost = 30): PlayerContext {
  const car = (n: number) => ({
    Assists: 0, CarTouches: 10 + second, Demos: 0, Goals: 0, Saves: 0, Score: 50, Shots: 0, Touches: n,
  });
  const guest: StoredContextCar = { car: car(touches[1]), slot: 5, walkthroughPlayer: "ref" };
  return {
    kind: "playerContext", source: "live", second, utc: new Date(second * 1000).toISOString(),
    selfTeam: 0, teamSize: 2, opponentSize: 2,
    self: { car: { ...car(touches[0]), bHasCar: true, Boost: boost, bOnGround: true } },
    teammates: [guest],
    opponents: [{ slot: 1, car: car(touches[2]) }, { slot: 0, car: car(touches[3]) }],
  };
}
const play = () => [
  tick(0, [3, 7, 4, 6], 0), // counters before recording started must not contribute
  tick(1, [4, 7, 4, 6], 14),
  tick(2, [4, 8, 4, 6], 15),
  tick(3, [4, 8, 4, 7], 35),
];
type Options = { arena?: string; format?: number; clip?: number; secondary?: boolean; replay?: boolean };
function record(timeline: WalkthroughTimeline, frames: PlayerContext[], scope = "a", options: Options = {}) {
  for (const f of frames) {
    const t = f.second * 1000;
    timeline.personal(t, {
      at: t, seq: f.second, source: options.replay ? "replay" : "live", side: f.selfTeam,
      arena: options.arena, barrier: options.arena ? undefined : true,
      format: options.format ?? 2, segment: options.clip !== undefined && t >= options.clip ? 1 : 0,
    }, "me", "Recorder", scope, options.secondary);
  }
  for (const f of frames)
    timeline.context(Date.parse(f.utc), f, "me", "Recorder", scope, names, options.secondary);
}
function finish(timeline: WalkthroughTimeline) {
  const samples: MatchSample[] = [];
  const report = timeline.finish(true, rows => samples.push(...rows));
  return { report, samples, owner: samples.find(s => s.playerId === "me")?.counters };
}
const run = (frames: PlayerContext[], options?: Options) => {
  const timeline = new WalkthroughTimeline(30000, 1000);
  record(timeline, frames, "a", options);
  return finish(timeline);
};

describe("live learning from scoreboard changes without coordinates", () => {
  it("counts only measured changes and orders unique contacts across adjacent full boards", () => {
    const frames = play();
    frames[2].opponents.reverse();
    frames[3].self.car!.Saves = 1;
    const { report, samples, owner } = run(frames);
    expect(report).toMatchObject({ standardPitch: false, teamSize: 2, roles: [], suggestions: [] });
    expect(report.frames.every(f => f.ball === null && f.cars.length === 0)).toBe(true);
    expect(samples).toHaveLength(2);
    expect(samples.every(s => !s.observations.length && s.tempo === null)).toBe(true);
    expect(owner).toEqual({
      shots: 0, goals: 0, saves: 1, touches: 1, followUps: 1, retained: 1, lowBoost: 1, boostSamples: 3,
    });
    expect(samples.find(s => s.playerId === "guest")?.counters).toEqual({
      shots: 0, goals: 0, saves: 0, touches: 1, followUps: 1, retained: 0, lowBoost: 0, boostSamples: 0,
    });
  });

  it("keeps a credited shot and goal but never continues possession through the goal", () => {
    const frames = play();
    for (const f of frames.slice(1)) f.self.car!.Shots = 1;
    for (const f of frames.slice(2)) f.self.car!.Goals = 1;
    expect(run(frames).owner).toMatchObject({ shots: 1, goals: 1, touches: 1, followUps: 0, retained: 0 });
  });

  it("reads a delayed goal and shot at the next kickoff without bridging the goal replay", () => {
    const frames = [tick(0, [0, 0, 0, 0]), tick(1, [1, 0, 0, 0], 7), tick(12, [2, 0, 0, 0], 10),
      tick(13, [2, 1, 0, 0], 22)];
    for (const f of frames.slice(2)) Object.assign(f.self.car!, { Goals: 1, Score: 170, Shots: 1 });
    const timeline = new WalkthroughTimeline(20000, 1000);
    record(timeline, frames);
    timeline.event(1700, "Blue goal");
    timeline.event(9700, "Countdown");
    timeline.event(12000, "Kickoff");
    expect(finish(timeline).owner).toEqual({
      boostSamples: 2, followUps: 0, goals: 1, lowBoost: 1, retained: 0, saves: 0, shots: 1, touches: 2,
    });
  });

  it.each(["decrease", "jump", "identity"])("rejects an unreliable cumulative board after a gap (%s)", issue => {
    const frames = play().slice(0, 2);
    const later = tick(10, [5, 7, 4, 6]);
    if (issue === "decrease") later.self.car!.Touches = 1;
    if (issue === "jump") later.self.car!.Shots = 100;
    if (issue === "identity") later.selfTeam = 1;
    expect(run([...frames, later]).owner).toBeUndefined();
  });

  it.each([50, 107])("accepts adjacent second buckets %i ms apart for cumulative totals only", milliseconds => {
    const frames = play();
    frames[0].utc = new Date(1000 - milliseconds).toISOString();
    frames[1].utc = new Date(2000 - milliseconds).toISOString();
    const { owner } = run(frames);
    expect(owner).toMatchObject({ touches: 1, followUps: 0, retained: 0, boostSamples: 2, lowBoost: 1 });
    frames[1].utc = frames[2].utc;
    expect(run(frames).owner).toBeUndefined();
  });

  it("requires a supported live playlist or a known standard field and consistent teams", () => {
    expect(run(play(), { replay: true }).samples).toEqual([]);
    expect(run(play(), { format: 3 }).samples).toEqual([]);
    expect(run(play(), { arena: "HoopsStadium_P" }).samples).toEqual([]);
    const timeline = new WalkthroughTimeline(5000, 1000);
    for (const f of play()) timeline.context(f.second * 1000, f, "me", "Recorder", "a", names);
    expect(finish(timeline).samples).toEqual([]);
    timeline.arena = "Stadium_P";
    expect(finish(timeline).owner?.retained).toBe(1);
  });

  it.each(["gap", "time jump", "untracked", "duplicate", "substitution", "incomplete", "demo", "missing", "reset",
    "impossible", "score reset", "wrong team", "disappearing guest"])("discards an interval with %s", issue => {
    const frames = play().slice(0, 2);
    const f = frames[1], other = f.opponents[0];
    if (issue === "gap") f.second++;
    if (issue === "time jump") f.utc = new Date(1800).toISOString();
    if (issue === "untracked") delete other.slot;
    if (issue === "duplicate") other.slot = 0;
    if (issue === "substitution") other.slot = 4;
    if (issue === "incomplete") f.teammates.pop();
    if (issue === "demo") other.car!.bHasCar = false;
    if (issue === "missing") delete other.car!.Touches;
    if (issue === "reset") other.car!.Touches = 0;
    if (issue === "impossible") f.self.car!.Touches = 97;
    if (issue === "score reset") other.car!.Score = 0;
    if (issue === "wrong team") f.selfTeam = 1;
    if (issue === "disappearing guest") delete (f.teammates[0] as StoredContextCar).walkthroughPlayer;
    expect(run(frames).samples).toEqual([]);
  });

  it("never infers play from collisions or boost changes alone", () => {
    const idle = [0, 1, 2, 3].map(i => tick(i, [1, 1, 1, 0], i));
    expect(run(idle).samples).toEqual([]);
    const frames = play().slice(0, 2);
    frames.push(tick(2, [4, 7, 4, 6], 14));
    expect(run(frames).owner).toMatchObject({ boostSamples: 1, lowBoost: 1 });
  });

  it("allows an intervening quiet second only within the three-second measurement window", () => {
    const frames = play().slice(0, 2);
    frames.push(tick(2, [4, 7, 4, 6]), tick(3, [4, 7, 5, 6]));
    expect(run(frames).owner).toMatchObject({ followUps: 1, retained: 0 });
    frames[3] = tick(3, [4, 7, 4, 6]);
    frames.push(tick(4, [4, 7, 5, 6]));
    expect(run(frames).owner?.followUps).toBe(0);
  });

  it.each(["same team", "opposite teams", "same player twice", "demo", "cut", "pause", "kickoff", "countdown"])(
    "does not infer touch order across %s", issue => {
      const frames = play();
      if (issue === "same team") frames[2].self.car!.Touches = frames[3].self.car!.Touches = 5;
      if (issue === "opposite teams") frames[2].opponents[1].car!.Touches = 7;
      if (issue === "same player twice") frames[2].teammates[0].car!.Touches = 9;
      if (issue === "demo") frames[2].teammates[0].car!.Demos = 1;
      const timeline = new WalkthroughTimeline(5000, 1000);
      record(timeline, frames, "a", { clip: issue === "cut" ? 2000 : undefined });
      if (["pause", "kickoff", "countdown"].includes(issue)) timeline.event(1500, issue);
      expect(finish(timeline).owner?.followUps).toBe(0);
    }
  );

  it("keeps one complete perspective when two cameras cover the same player", () => {
    const timeline = new WalkthroughTimeline(5000, 1000);
    record(timeline, play(), "a");
    record(timeline, play(), "b", { secondary: true });
    expect(finish(timeline).samples).toEqual(run(play()).samples);
  });

  it.each([1, 3, 4])("checks the entire %i-a-side roster before attributing a follow-up",
    size => {
      const frames = play().slice(0, 3);
      for (const f of frames) {
        f.selfTeam = 1;
        f.teamSize = f.opponentSize = size;
        f.teammates = Array.from({ length: size - 1 }, (_, slot) => ({ slot, car: { ...f.self.car, Touches: 0 } }));
        f.opponents = Array.from({ length: size }, (_, slot) => ({
          slot, car: { ...f.self.car, Touches: f.second === 2 && slot === size - 1 ? 1 : 0 },
        }));
      }
      expect(run(frames, { format: size }).owner).toMatchObject({ touches: 1, followUps: 1, retained: 0 });
    }
  );
});
