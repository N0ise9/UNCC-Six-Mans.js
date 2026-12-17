import { predictBallFlight, simulateBallFlight } from "../walkthroughBallFlight";
import type { Point, WalkthroughCoachFrame as Frame } from "../walkthroughCoaching";

const sample = (t: number, ball: Point, other: Partial<Frame> = {}): Frame => ({ ball, cars: [], t, ...other });
const gravity = 650, drag = 0.03056;

describe("standard Soccar ball flight", () => {
  it("matches unimpeded flight under gravity and linear drag, in centimetres and milliseconds", () => {
    const ball = simulateBallFlight([0, 200, 800], [1700, 900, 400], 725)!;
    expect(ball.source).toBe("simulated");
    expect(ball.path[0]).toEqual({ p: [0, 200, 800], t: 0 });
    expect(ball.path.at(-1)!.t).toBe(725);
    expect(ball.bounces).toEqual([]);
    for (const { t, p } of ball.path) {
      const dt = t / 1000, f = (1 - Math.exp(-drag * dt)) / drag;
      expect(Math.abs(p[0] - 1700 * f)).toBeLessThan(1);
      expect(Math.abs(p[1] - 200 - 900 * f)).toBeLessThan(1);
      expect(Math.abs(p[2] - 800 - 400 * f + gravity * (dt - f) / drag)).toBeLessThan(1);
    }
  });

  it("resolves impact time within a tick, changes direction and transfers spin on landing", () => {
    const airborne = sample(500, [0, 0, 200], { ballSpin: [0, 6, 0], ballVelocity: [0, 0, -1000] });
    const ball = predictBallFlight([sample(250, [0, 0, 430]), airborne], [], 600)!;
    expect(ball.source).toBe("measured");
    expect(ball.bounces).toEqual([{ p: [0, 0, 93], surface: "ground", t: 104 }]);
    const next = ball.path.find(s => s.t === 150)!;
    expect(next.p[2]).toBeGreaterThan(93);
    expect(ball.path.at(-1)!.p[0]).toBeGreaterThan(50);
    const opposite = simulateBallFlight([0, 0, 200], [0, 0, -1000], 600, [0, -6, 0])!;
    expect(opposite.path.at(-1)!.p[0]).toBe(-ball.path.at(-1)!.p[0]);
  });

  it.each([1, -1])("only scores after the whole ball crosses the line on side %i", sign => {
    const shot = (x: number, z: number, span = 1000) =>
      simulateBallFlight([x, 4800 * sign, z], [0, 2400 * sign, 0], span)!;
    expect(shot(0, 93, 165).goal).toBeUndefined();
    const goal = shot(0, 93);
    expect(goal.goal).toEqual({ p: [0, 5213 * sign, 93], side: sign === 1 ? 1 : 0, t: 173 });
    expect(goal.path.at(-1)!.t).toBe(goal.goal!.t);
    expect(goal.bounces).toEqual([]);
    for (const [flight, surface] of [[shot(855, 93), "post"], [shot(0, 640), "crossbar"],
      [shot(1700, 600), "back wall"]] as const) {
      expect(flight.goal).toBeUndefined();
      expect(flight.bounces[0].surface).toBe(surface);
      expect(Math.abs(flight.path.at(-1)!.p[1])).toBeLessThan(4800);
    }
  });

  it("rebounds off the corner plane, side walls and ceiling, and follows the lower ramp", () => {
    const corner = simulateBallFlight([3000, 3900, 900], [1800, 1800, 0], 900)!;
    expect(corner.bounces[0].surface).toBe("corner");
    expect(corner.path.every(s => s.p[0] + s.p[1] <= 7934)).toBe(true);
    expect(corner.path.at(-1)!.p[0]).toBeLessThan(3000);
    expect(corner.path.at(-1)!.p[1]).toBeLessThan(3900);
    const wall = simulateBallFlight([-3480, 0, 700], [-2000, 0, 0], 900)!;
    expect(wall.bounces[0]).toMatchObject({ surface: "side wall" });
    expect(wall.bounces[0].p[0]).toBe(-4003);
    expect(wall.path.at(-1)!.p[0]).toBeGreaterThan(-3480);
    const ceiling = simulateBallFlight([0, 0, 1500], [0, 0, 3000], 1500)!;
    expect(ceiling.bounces.map(b => b.surface)).toEqual(["ceiling", "ground"]);
    const roll = simulateBallFlight([3700, 0, 93], [2000, 0, 0], 500)!;
    expect(roll.bounces).toEqual([]);
    expect(roll.path.at(-1)!.p[2]).toBeGreaterThan(300);
    expect(roll.path.every(s => s.p[0] <= 4003)).toBe(true);
  });

  it("caps speed and time, keeps samples ordered, and never mutates the starting state", () => {
    const p: [number, number, number] = [500, 400, 300], v: [number, number, number] = [8000, -4000, 4000];
    const flight = simulateBallFlight(p, v, 15000)!;
    expect(flight).toEqual(simulateBallFlight(p, v, 3000));
    expect(Math.hypot(...flight.velocity)).toBeCloseTo(6000);
    expect(flight.path.at(-1)!.t).toBe(3000);
    expect(flight.path.every((s, i) => s.p.every(Number.isFinite) && (!i || s.t > flight.path[i - 1].t))).toBe(true);
    expect(p).toEqual([500, 400, 300]);
    expect(v).toEqual([8000, -4000, 4000]);
  });
});

describe("what the replay could show at decision time", () => {
  it.each([[250, 2400], [500, 1800], [1000, 1250]])("estimates ground speed at %i ms intervals", (dt, span) => {
    const trace = predictBallFlight([sample(0, [0, 0, 93]), sample(dt, [dt, 0, 93])], [])!;
    expect(trace.source).toBe("estimated");
    expect(trace.path.at(-1)!.t).toBe(span);
    expect(trace.velocity[0]).toBeGreaterThan(980);
    expect(trace.velocity[0]).toBeLessThan(1000);
    expect(trace.path.every(f => f.p[2] === 93)).toBe(true);
    expect(trace.bounces).toEqual([]);
  });

  it("infers vertical velocity at the end of the observed interval, not its midpoint", () => {
    const path = simulateBallFlight([0, 0, 350], [0, 500, 700], 1000)!.path;
    const trace = predictBallFlight([sample(0, path[0].p), sample(500, path[10].p)], [], 500)!;
    expect(trace.velocity[2]).toBeCloseTo(367, -1);
    expect(Math.abs(trace.path.at(-1)!.p[2] - path.at(-1)!.p[2])).toBeLessThan(2);
  });

  it("uses only the most recent valid in-step reading and refuses to infer across a touch", () => {
    const before = sample(0, [0, 0, 93]);
    const now = sample(1000, [0, 1000, 93], { ballLeadIn: [
      { ball: [250, 1000, 93], t: 750 }, { ball: [200, 1000, 93], t: 550 },
      { ball: [0, 0, 93], t: 980 }, { ball: [0, 0, 93], t: 1400 },
    ] });
    const estimate = predictBallFlight([before, now], [{ label: "Touch", t: 700 }])!;
    expect(estimate.velocity[0]).toBeLessThan(-990);
    expect(estimate.velocity[1]).toBe(0);
    expect(estimate.path.at(-1)!.t).toBe(2400);
    expect(predictBallFlight([sample(800, [0, 800, 93]), now], [])!.velocity[0]).toBe(0);
    expect(predictBallFlight([before, now], [{ label: "Touch", t: 780 }])).toBeUndefined();
    expect(predictBallFlight([before, now], [{ label: "Shot", t: 1000 }])).toBeUndefined();
    now.ballVelocity = [0, 500, 20];
    const measured = predictBallFlight([before, now], [{ label: "Touch", t: 1000 }])!;
    expect(measured.source).toBe("measured");
    expect(measured.velocity).toEqual([0, 500, 20]);
    expect(measured).toEqual(predictBallFlight([before, now], [{ label: "Orange goal", t: 1001 }]));
  });

  it("suppresses disconnected, out-of-bounds, nonfinite, impossible or incomplete measurements", () => {
    const before = sample(0, [0, 0, 93]), now = sample(250, [100, 0, 93]);
    for (const frames of [[], [now], [before, before], [now, before], [before, { ...now, t: 1200 }],
      [before, { ...now, cut: true }], [{ ...before, cut: true }, now], [before, sample(250, [3000, 0, 93])],
      [before, sample(250, [100, 0, null])], [before, sample(250, [100, NaN, 93])],
      [before, sample(250, now.ball!, { ballVelocity: [0, 6200, 0] })],
      [before, sample(250, now.ball!, { ballVelocity: [0, Infinity, 0] })]])
      expect(predictBallFlight(frames, [])).toBeUndefined();
    for (const label of ["Kickoff", "Blue goal", "Demolition", "Pause"])
      expect(predictBallFlight([before, now], [{ label, t: 150 }])).toBeUndefined();
    expect(simulateBallFlight([4100, 0, 93], [1000, 0, 0])).toBeUndefined();
    expect(simulateBallFlight([0, 0, 93], [1000, 0, 0], Infinity)).toBeUndefined();
    expect(simulateBallFlight([0, 0, 93], [1000, 0, 0], -100)).toBeUndefined();
  });
});
