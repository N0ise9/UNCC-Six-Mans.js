import {
  analyzeWalkthrough,
  type Point,
  type WalkthroughCoachFrame as Frame,
  type WalkthroughCoachPlayer,
} from "../walkthroughCoaching";

const roster: WalkthroughCoachPlayer[] = [
  { id: "player", team: 0, linked: true },
  { id: "first", team: 0, linked: false },
  { id: "cover", team: 0, linked: false },
  { id: "opponent", team: 1, linked: false, tracked: true },
  { id: "second", team: 1, linked: false },
  { id: "third", team: 1, linked: false },
];
const pos = (x: number, y: number): Point => [x, y, 18];
const ball = (x: number, y: number): Point => [x, y, 93];
type Car = Frame["cars"][number];
const car = (id: string, p: Point, boost = 35): Car => ({ id, p, boost });
function frames(step: number, seconds: number, build: (seconds: number) => Pick<Frame, "cars" | "ball">): Frame[] {
  return Array.from({ length: Math.round(seconds / step) + 1 }, (_, i) => ({ t: i * step * 1000, ...build(i * step) }));
}
function farPost(step = 1) {
  return frames(step, 5, (s) => ({
    ball: ball(2400, -3100 - 80 * s),
    cars: [
      car("player", pos(0, -2500)),
      car("first", pos(2490, -3200 - 80 * s)),
      car("opponent", pos(2450, -2900 - 80 * s)),
      car("second", pos(-3300, 1200)),
    ],
  }));
}
function steal() {
  return frames(1, 5, (s) => ({
    ball: ball(600, 2200 + s * 85),
    cars: [
      car("player", pos(2490, 4250), 36),
      car("first", pos(520, 2200 + s * 85)),
      car("cover", pos(-500, 400)),
      car("opponent", pos(3072, Math.min(4860, 4096 + (2.85 - s) * 410)), s < 3 ? 22 : 94),
      car("second", pos(-3300, 1200)),
      car("third", pos(-3100, 3150)),
    ],
  }));
}
function demo() {
  const route = [
    [-3250, 4080],
    [-2150, 4060],
    [-1200, 3820],
    [-350, 3300],
    [360, 2720],
    [740, 2360],
    [1000, 2100],
  ];
  return frames(0.5, 3, (s) => ({
    ball: ball(-850, 2100 + s * 260),
    cars: [
      car("player", pos(route[s * 2][0], route[s * 2][1])),
      car("first", pos(-710, 2100 + s * 260)),
      car("cover", pos(0, 400)),
      car("opponent", pos(50, 3990)),
      car("second", pos(-3300, 1200)),
      car("third", pos(3100, 3150)),
    ],
  }));
}
function options(source: Frame[], players = roster, size = 3) {
  return analyzeWalkthrough(players, source, [], true, size).flatMap((n) => n.options);
}
function mirror(source: Frame[]): Frame[] {
  const flip = (p: Point): Point => [-p[0], -p[1], p[2]];
  return source.map((f) => ({ ...f, ball: flip(f.ball!), cars: f.cars.map((c) => ({ ...c, p: flip(c.p) })) }));
}
const opposite = roster.map((p) => ({ ...p, team: (1 - p.team!) as 0 | 1 }));

describe("evidence for off-ball walkthrough routes", () => {
  it("uses the far post to avoid a teammate’s ball-side challenge on either side", () => {
    for (const cadence of [0.5, 1]) {
      const source = farPost(cadence);
      const note = options(source, roster, 2).find((o) => /far post/i.test(o.label))!;
      expect(note).toBeDefined();
      expect(note.path.at(-1)!.car[0]).toBeLessThan(-350);
      expect(note.path.at(-1)!.car[1]).toBeLessThan(-3700);
      expect(options(mirror(source), opposite, 2).some((o) => /far post/i.test(o.label))).toBe(true);
    }
    const covered = farPost();
    covered.forEach((f) => f.cars.push(car("cover", pos(-700, -4700)), car("third", pos(3100, 3150))));
    expect(options(covered).some((o) => /far post/i.test(o.label))).toBe(false);
    const goodRecovery = farPost();
    goodRecovery.forEach((f, i) => {
      f.cars[0].p = pos(-Math.min(780, 300 * i), -Math.min(4700, 2500 + 820 * i));
    });
    expect(options(goodRecovery, roster, 2).some((o) => /far post/i.test(o.label))).toBe(false);
  });

  it("prefers a nearby opponent corner pad en route to midfield only with a defensible pickup window", () => {
    const source = steal(),
      note = options(source).find((o) => /steal/i.test(o.label))!;
    expect(note).toBeDefined();
    expect(note.outcome).toMatch(/if the pad was lit/i);
    expect(Math.min(...note.path.map((p) => Math.hypot(p.car[0] - 3072, p.car[1] - 4096)))).toBeLessThan(180);
    expect(note.path.at(-1)!.car[1]).toBeLessThan(3910);
    expect(options(mirror(source), opposite).some((o) => /steal/i.test(o.label))).toBe(true);
    for (const change of [
      (f: Frame) => {
        f.cars[3].boost = 30;
      }, // merely driving by a pad is insufficient
      (f: Frame) => {
        f.cars[0].boost = 92;
      },
      (f: Frame) => {
        f.cars[3].p[0] -= 650;
      },
      (f: Frame) => {
        f.cars = f.cars.filter((c) => c.id !== "cover");
      },
    ]) {
      const variant = steal();
      variant.forEach(change);
      expect(options(variant).some((o) => /steal/i.test(o.label))).toBe(false);
    }
  });

  it("projects a possible demolition only with a reachable tracked defender, attack and cover", () => {
    const source = demo(),
      note = options(source).find((o) => /demolition/i.test(o.label))!;
    expect(note).toBeDefined();
    expect(note.path.at(-1)!.t - note.path[0].t).toBeGreaterThanOrEqual(450);
    expect(Math.hypot(note.path.at(-1)!.car[0] - 50, note.path.at(-1)!.car[1] - 3990)).toBeLessThan(150);
    expect(options(mirror(source), opposite).some((o) => /demolition/i.test(o.label))).toBe(true);
    const untracked = roster.map((p) => ({ ...p, tracked: p.id !== "opponent" }));
    expect(options(source, untracked).some((o) => /demolition/i.test(o.label))).toBe(false);
    const actualApproach = demo();
    actualApproach.forEach((f, i) => {
      f.cars[0].p = pos(Math.min(3100, -3250 + 1125 * i), 3990);
    });
    expect(options(actualApproach).some((o) => /demolition/i.test(o.label))).toBe(false);
    for (const change of [
      (f: Frame) => {
        f.cars[0].p[2] = null;
      },
      (f: Frame) => {
        f.cars[0].p = pos(-2150, 4060);
      },
      (f: Frame) => {
        f.cars[3].p[2] = 490;
      },
      (f: Frame) => {
        f.cars = f.cars.filter((c) => c.id !== "first");
      },
      (f: Frame) => {
        f.cars = f.cars.filter((c) => c.id !== "cover");
      },
    ]) {
      const variant = demo();
      variant.forEach(change);
      expect(options(variant).some((o) => /demolition/i.test(o.label))).toBe(false);
    }
    expect(
      analyzeWalkthrough(roster, source, [{ t: 1150, label: "Kickoff" }], true, 3).some((n) =>
        n.options.some((o) => /demolition/i.test(o.label))
      )
    ).toBe(false);
  });

  it("allows a boost steal in doubles only on a short, already homeward rotation with cover", () => {
    const doubles = () =>
      steal().map((f, i) => ({
        ...f,
        cars: f.cars
          .filter((c) => c.id !== "first" && c.id !== "third")
          .map((c) => (c.id === "player" ? { ...c, p: pos(2740, 5030 - i * 570) } : c)),
      }));
    const note = options(doubles(), roster, 2).find((o) => /steal/i.test(o.label))!;
    expect(note?.target).toEqual({ label: "Corner boost", p: pos(3072, 4096) });
    expect(note.path.at(-1)!.car[1]).toBeLessThanOrEqual(5030 - 3.5 * 570 + 200);
    const detour = doubles();
    detour.forEach((f) => {
      f.cars[0].p[0] -= 900;
    });
    expect(options(detour, roster, 2).some((o) => /steal/i.test(o.label))).toBe(false);
    const noCover = doubles().map((f) => ({ ...f, cars: f.cars.filter((c) => c.id !== "cover") }));
    expect(options(noCover, roster, 2).some((o) => /steal/i.test(o.label))).toBe(false);
  });

  it("resolves a plausible demo from one-second observations and rejects a teammate blocking the approach", () => {
    const positions = [
      [-3650, 3860],
      [-1500, 3930],
      [330, 3300],
      [1400, 2600],
      [2000, 1800],
    ];
    const build = () =>
      frames(1, 4, (s) => ({
        ball: ball(0, 2100 + 190 * s),
        cars: [
          car("player", pos(positions[s][0], positions[s][1])),
          car("first", pos(10, 2100 + 190 * s)),
          car("cover", pos(0, 350)),
          car("opponent", pos(750, 4070)),
          car("second", pos(-3300, 1200)),
          car("third", pos(3100, 3150)),
        ],
      }));
    const note = options(build()).find((o) => /demolition/i.test(o.label));
    expect(note?.target?.label).toBe("Possible demolition");
    const blocked = build();
    blocked.forEach((f) => f.cars[5].p = pos(-520, 3970));
    expect(options(blocked).some((o) => /demolition/i.test(o.label))).toBe(false);
  });
});
