import { checkMechanics } from "../walkthroughMechanicCheck";
import type { WalkthroughCoachEvent as Event, WalkthroughCoachPlayer as Player } from "../walkthroughCoaching";
import type { LiveRead } from "../walkthroughPlayForecast";

type Frame = Parameters<typeof checkMechanics>[1][number];
type Car = Frame["cars"][number];
type Quat = NonNullable<Car["q"]>;
const players: Player[] = [{ id: "car-x", linked: true, team: 0 }, { id: "car-y", linked: false, team: 1 }];
const yaw = (degrees: number): Quat => {
  const half = Math.PI * degrees / 360;
  return [0, 0, Math.sin(half), Math.cos(half)];
};
const shot = (t: number, playerId?: string): Event => ({ label: "Touch", playerId, t });
function samples(heights: number[], change?: (c: Car, i: number) => void) {
  return heights.map((z, i): Frame => {
    const car: Car = { id: "car-x", p: [i * 120, -600, z], v: [960, 0, 0], q: yaw(0) };
    change?.(car, i);
    return { t: i * 125, ball: [i * 120 + 150, -600, 93],
      cars: [car, { id: "car-y", p: [0, 3600, 17] }] };
  });
}
const flat = Array(9).fill(17);
const arc = [17, 17, 100, 230, 345, 370, 300, 160, 17, 17, 17, 17];
const check = (frames: Frame[], events: Event[] = [], reads: LiveRead[] = []) =>
  checkMechanics(players, frames, events, 1, 125, reads);

describe("measured mechanical episodes", () => {
  it("relates an airborne interval to the read available then and keeps the recorded landing separate", () => {
    const frames = samples(arc, (car, i) => {
      car.controls = { Boosting: i >= 3 && i <= 5, Jump: i === 2, DoubleJump: i === 4,
        Steer: i >= 3 ? 190 : 125, Throttle: 200 };
      car.omega = [i === 5 ? 3 : 0, 0, 4];
    });
    const reads: LiveRead[] = [{ playerId: "car-x", moments: frames.map(({ t }) =>
      ({ action: "Go up", title: "At " + t, t, why: "", watch: "" })) }];
    const r = check(frames, [shot(585, "car-x")], reads);
    expect(r.counts).toMatchObject({ flight: 1, landing: 1, touch: 1 });
    expect(r.episodes.find(e => e.kind === "flight")).toMatchObject({
      t: 250, end: 875, heightM: 3.7, jumpAt: 250, doubleJumpAt: 500, touches: 1,
      boostMs: 250, peakSpinRadS: 5, steerChanges: 1, throttleChanges: 0,
      role: "solo", norm: { t: 250, title: "At 250" },
    });
    expect(r.episodes.find(e => e.kind === "touch")).toMatchObject({ t: 585, end: 585, norm: { t: 500 } });
    expect(r.episodes.find(e => e.kind === "landing")).toMatchObject({ t: 1000, end: 1250,
      angleDeg: 0, speedMps: 9.6 });
    expect(JSON.stringify(r)).not.toMatch(/car-x|car-y/);
  });

  it("requires a sustained upright landing with motion in the direction of the nose", () => {
    for (const q of [undefined, yaw(90), [1, 0, 0, 0] as Quat]) {
      const frames = samples(arc, (car, i) => { if (i >= 8) car.q = q; });
      expect(check(frames).counts.landing).toBe(0);
    }
    expect(check(samples(arc.slice(0, 10))).counts.landing).toBe(0);
    expect(check(samples(arc, car => { car.v = [30, 0, 0]; })).counts.landing).toBe(0);
    expect(check(samples([17, 17, 180, 205, 230, 170, 17, 17, 17])).counts.flight).toBe(0);
  });

  it("retains a jump edge immediately before lift without moving the airborne timing or using a held flag", () => {
    const heights = [17, 17, 17, ...arc];
    const flight = (edge: number) => {
      const frames = samples(heights, (c, i) => { c.controls = { Jump: i >= edge }; });
      return check(frames).episodes.find(e => e.kind === "flight");
    };
    expect(flight(4)).toMatchObject({ t: 625, jumpAt: 500 });
    expect(flight(3)).toMatchObject({ t: 625, jumpAt: 375 });
    expect(flight(2)?.jumpAt).toBeUndefined();
    expect(flight(0)?.jumpAt).toBeUndefined();
  });

  it("requires wall distance, movement and a roof pointing inward, excluding the goal opening", () => {
    const wall = samples(arc.map(z => z + 220), car => {
      car.p[0] = 4079;
      car.q = [0, -Math.SQRT1_2, 0, Math.SQRT1_2];
    });
    expect(check(wall.slice(0, 6)).counts).toMatchObject({ flight: 0, landing: 0, wall: 1 });
    const both = check(wall).episodes;
    expect(both.map(e => e.title)).toEqual(["Moving up the wall", "Moving down the wall"]);
    expect(both[0].end).toBe(both[1].t);
    for (const f of wall) f.cars[0].q = yaw(90);
    expect(check(wall).total).toBe(0);
    for (const f of wall) {
      const car = f.cars[0];
      car.p = [0, 5100, car.p[2]];
      car.q = [Math.SQRT1_2, 0, 0, Math.SQRT1_2];
    }
    expect(check(wall.slice(0, 6)).counts.wall).toBe(0);
  });

  it("unwraps a ground turn and counts a sustained powerslide flag separately", () => {
    const frames = samples(flat, (c, i) => {
      c.q = yaw((145 + 12 * i) % 360);
      c.controls = { Powerslide: i >= 4 && i <= 6 };
    });
    const r = check(frames);
    expect(r.counts.turn).toBe(1);
    expect(r.episodes.find(e => e.kind === "turn")?.angleDeg).toBe(84);
    expect(r.episodes.find(e => e.kind === "powerslide")).toMatchObject({ t: 500, end: 750 });
    for (const f of frames) delete f.cars[0].controls;
    expect(check(frames).counts.powerslide).toBe(0);
    expect(check(frames).counts.turn).toBe(1);
  });

  it("requires explicit dodge edges and never infers controls from a spinning body", () => {
    const frames = samples(arc, (c, i) => {
      c.omega = [3, 4, 0];
      c.controls = { Dodge: i >= 4 && i <= 6 };
    });
    const dodge = check(frames).episodes.filter(e => e.kind === "dodge");
    expect(dodge).toHaveLength(1);
    expect(dodge[0]).toMatchObject({ t: 500, end: 750, peakSpinRadS: 5 });
    delete frames[3].cars[0].controls;
    expect(check(frames).counts.dodge).toBe(0);
    for (const f of frames) delete f.cars[0].controls;
    expect(check(frames).episodes[0]?.jumpAt).toBeUndefined();
    expect(check(frames).episodes[0]?.boostMs).toBeUndefined();
  });

  it("requires a matching contact and close co-motion, cutting a carry at another or ambiguous touch", () => {
    const frames = samples(flat);
    const a = shot(312, "car-x");
    expect(check(frames).counts.carry).toBe(0);
    expect(check(frames, [a, a])).toMatchObject({ counts: { carry: 1, touch: 1 } });
    expect(check(frames, [a, shot(312, "car-y")]).counts.touch).toBe(0);
    expect(check(frames, [a, shot(520)]).counts.carry).toBe(0);
    for (const f of frames) f.ball![2] = 600;
    expect(check(frames, [a]).counts.carry).toBe(0);
  });

  it("does not stitch through tracking gaps, cuts or pauses and excludes unlinked cars", () => {
    const frames = samples(flat), tap = shot(300, "car-x");
    expect(check(frames, [tap, { label: "Pause", t: 500 }]).counts.carry).toBe(0);
    frames[4].cut = true;
    expect(check(frames, [tap]).counts.carry).toBe(0);
    frames[4].cut = false;
    frames[4].cars.pop();
    expect(check(frames, [tap]).counts.carry).toBe(0);
    expect(checkMechanics(players.map(p => ({ ...p, linked: false })), samples(arc), [], 1, 125, []).total).toBe(0);
    expect(checkMechanics(players, samples(arc), [], 1, 1000, []).total).toBe(0);
  });
});
