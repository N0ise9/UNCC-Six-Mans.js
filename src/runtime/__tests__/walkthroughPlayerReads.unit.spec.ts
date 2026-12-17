import { createPlayerReads } from "../walkthroughPlayerReads";
import type { WalkthroughCoachFrame as Frame, WalkthroughCoachPlayer as Player } from "../walkthroughCoaching";

const players: Player[] = [
  { id: "lead", linked: true, team: 0 }, { id: "rival", linked: true, team: 1 },
  { id: "secret-ally", linked: false, team: 0 }, { id: "secret-foe", linked: false, team: 1 },
  { id: "last", linked: false, team: 0 }, { id: "third", linked: false, team: 1 },
];
type Behavior = "join" | "cover" | "press" | "drop" | "follow" | "stationary";

function play(at: number, action: Behavior, size = 2, sampleMs = 1000): Frame[] {
  const contest = action === "join" || action === "cover";
  const frames: Frame[] = [];
  for (let dt = -1000; dt <= 1000; dt += sampleMs) {
    const elapsed = Math.max(0, dt) / 1000;
    const ball = 900 + (action === "follow" || action === "stationary" ? elapsed * 650 : 0);
    const from = contest ? 1450 : 2350;
    const rival = from + elapsed * (action === "press" ? -950 : action === "drop" ? 800 : 0);
    const lead = ball - 280 + dt * 0.1;
    const mate = -500 + (action === "join" ? 1000 * elapsed : 0);
    const positions = [lead, rival, mate, 4100, -2850, 4700];
    frames.push({
      ball: [0, ball, 93], t: at + dt,
      cars: players.slice(0, size * 2).map(({ id }, i) => ({ id, p: [0, positions[i], 17] })),
    });
  }
  return frames;
}

const scenarios = (actions: Behavior[], size = 2, sampleMs = 1000) =>
  actions.flatMap((action, i) => play(i * 5000 + 1000, action, size, sampleMs));
const read = (frames: Frame[], size = 2, sampleMs = 1000) =>
  createPlayerReads(players.slice(0, size * 2), frames, [], size, sampleMs);
const ally = (frames: Frame[], at = 16000) => read(frames)(at, "secret-ally", "lead");
const defender = (frames: Frame[], at = 16000) => read(frames)(at, "rival", "lead");

describe("match-local player reads", () => {
  it("counts completed opportunities only, independent of the current outcome or later replay", () => {
    const frames = scenarios(["join", "join", "join", "cover"]);
    const expected = ally(frames);
    expect(expected).toMatchObject({ count: 3, kind: "join", total: 3 });
    expect(expected?.evidence).toMatch(/Your partner joined 3 of the last 3/);
    expect(expected?.cue).toMatch(/cover the middle/);
    expect(JSON.stringify(expected)).not.toMatch(/secret|lead|rival/);
    expect(ally(frames.slice(0, -1))).toEqual(expected);
    expect(ally(scenarios(["join", "join", "join", "join", "cover", "cover", "cover"]))).toEqual(expected);
    expect(ally(frames, 11000)).toBeUndefined();
    expect(ally(frames, 17000)).toEqual(expected); // exclude the ongoing challenge, even after one second
    expect(read(frames)(16000, "secret-ally", "rival")).toBeUndefined();
  });

  it("recalibrates when the same teammate changes roles or starts holding back", () => {
    const frames = scenarios(["join", "join", "join", "cover", "cover", "cover", "join"]);
    expect(ally(frames, 16000)?.kind).toBe("join");
    expect(ally(frames, 21000)).toBeUndefined();
    expect(ally(frames, 26000)).toBeUndefined();
    expect(ally(frames, 31000)).toMatchObject({ count: 3, kind: "cover", total: 4 });
    const late = [...frames, ...play(220000, "join")];
    expect(ally(late, 220000)).toBeUndefined();
  });

  it("does not pool teammates, assign an ambiguous support role, or apply support to 1v1", () => {
    const frames = scenarios(["cover", "cover", "cover", "cover"], 3);
    expect(read(frames, 3)(16000, "secret-ally", "lead")?.evidence).toMatch(/nearest teammate held/);
    expect(read(frames, 3)(16000, "last", "lead")).toBeUndefined();
    for (const f of frames.slice(-3)) {
      const [mate, third] = [f.cars[2], f.cars[4]];
      [mate.p, third.p] = [third.p, mate.p];
    }
    expect(read(frames, 3)(16000, "last", "lead")).toBeUndefined();
    for (const f of frames.slice(-3)) f.cars[2].p = [180, -500, 17];
    expect(read(frames, 3)(16000, "secret-ally", "lead")).toBeUndefined();
    const duel = scenarios(["cover", "cover", "cover", "cover"], 1);
    expect(read(duel, 1)(16000, "secret-ally", "lead")).toBeUndefined();
  });

  it("tracks the closest defender in duels on either side and vetoes a contrary current turn", () => {
    const frames = scenarios(["press", "press", "press", "drop"], 1);
    expect(read(frames, 1)(16000, "rival", "lead")).toMatchObject({ kind: "press", count: 3 });
    const orange = players.slice(0, 2).map(p => ({ ...p, team: p.team === 0 ? 1 as const : 0 as const }));
    const mirrored = structuredClone(frames);
    for (const f of mirrored) {
      f.ball![1] *= -1;
      for (const c of f.cars) c.p[1] *= -1;
    }
    expect(createPlayerReads(orange, mirrored, [], 1, 1000)(16000, "rival", "lead")?.kind).toBe("press");
    frames.at(-2)!.cars[1].v = [0, 620, 0];
    expect(read(frames, 1)(16000, "rival", "lead")).toBeUndefined();
    const patient = scenarios(["drop", "drop", "drop", "press"]);
    expect(defender(patient)).toMatchObject({ kind: "drop", count: 3 });
    patient.at(-2)!.cars[1].p[1] -= 440;
    expect(defender(patient)).toBeUndefined();
  });

  it("can recognize an advancing close drive but does not infer touches or credit a parked defender", () => {
    const frames = scenarios(["stationary", "follow", "follow", "follow"], 1);
    const result = read(frames, 1)(16000, "lead", "rival");
    expect(result).toMatchObject({ kind: "follow", count: 3 });
    expect(result?.evidence).not.toMatch(/touch|hit|shot/);
    expect(read(frames, 1)(16000, "rival", "lead")).toBeUndefined();
    const switched = scenarios(["press", "press", "press", "drop"]);
    for (const f of switched.slice(-3)) [f.cars[1].p, f.cars[3].p] = [f.cars[3].p, f.cars[1].p];
    expect(read(switched)(16000, "secret-foe", "lead")).toBeUndefined();
    expect(defender(switched)).toBeUndefined();
  });

  it("learns the approach into short contests independently of the aftermath at 1 Hz", () => {
    const frames = scenarios(["cover", "cover", "cover", "cover"], 3).filter((_, i) => i % 3 !== 2);
    for (const f of frames) if (f.t % 5000 === 0) f.cars[1].p[1] += 800;
    const result = read(frames, 3)(16000, "rival", "lead");
    expect(result).toMatchObject({ kind: "press", count: 3, total: 3 });
    expect(result?.evidence).toMatch(/drove toward/);
    expect(read(frames, 3)(16000, "secret-foe", "lead")).toBeUndefined();
    expect(read(frames, 3)(11000, "rival", "lead")).toBeUndefined();
    frames.at(-1)!.cars[1].v = [0, 800, 0];
    expect(read(frames, 3)(16000, "rival", "lead")).toBeUndefined();
  });

  it("requires current cover to recommend relying on the nearest teammate's previous positioning", () => {
    const frames = scenarios(["press", "drop", "stationary", "press"], 3);
    const look = (f: Frame[]) => read(f, 3)(16000, "secret-ally", "lead");
    expect(look(frames)?.evidence).toMatch(/behind the ball/);
    for (const frame of frames.slice(-3)) frame.cars[2].p = [1700, 1500, 17];
    expect(look(frames)).toBeUndefined();
  });

  it("warns the next teammate when the first car regularly drives to meet the ball", () => {
    const frames = scenarios(["press", "press", "press", "press"], 3);
    for (const f of frames) if (f.t % 5000 === 0) f.cars[0].p[1] -= 550;
    const lookup = read(frames, 3);
    const result = lookup(16000, "lead", "secret-ally");
    expect(result).toMatchObject({ kind: "commit", count: 3 });
    expect(result?.cue).toMatch(/first touch/);
    expect(lookup(16000, "lead", "last")).toBeUndefined();
    frames.at(-2)!.cars[0].v = [0, -900, 0];
    expect(read(frames, 3)(16000, "lead", "secret-ally")).toBeUndefined();
  });

  it("never counts one sustained contest or multiple samples as new opportunities", () => {
    const frames = scenarios(["cover", "cover", "cover", "join"], 2, 250);
    expect(read(frames, 2, 250)(16000, "secret-ally", "lead")).toMatchObject({ kind: "cover", total: 3 });
    const sustained = Array.from({ length: 90 }, (_, i) => {
      const f = play(i * 250, "cover")[1];
      f.cars[0].p[1] += 40 * (i % 3);
      return f;
    });
    expect(read(sustained, 2, 250)(21000, "secret-ally", "lead")).toBeUndefined();
  });

  it("discards unresolved choices across goals, cuts, missing players, frozen frames and unstable slots", () => {
    const frames = scenarios(["press", "press", "press", "drop"]);
    for (const label of ["Blue goal", "Kickoff", "Pause", "Demolition"]) {
      const lookup = createPlayerReads(players.slice(0, 4), frames, [{ t: 1500, label }], 2, 1000);
      expect(lookup(16000, "rival", "lead")).toBeUndefined();
    }
    const roster = players.slice(0, 4).map(p => ({ ...p, tracked: p.id !== "rival" }));
    expect(createPlayerReads(roster, frames, [], 2, 1000)(16000, "rival", "lead")).toBeUndefined();
    for (const patch of [{ cut: true }, { cars: frames[2].cars.slice(1) }, { cars: frames[1].cars }, { ball: null }]) {
      expect(defender(frames.with(2, { ...frames[2], ...patch }))).toBeUndefined();
    }
  });
});
