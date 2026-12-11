import {
  analyzeWalkthrough,
  type WalkthroughCoachFrame,
  type WalkthroughCoachPlayer,
  type WalkthroughCoachPoint,
} from "../walkthroughCoaching";
import { WalkthroughTimeline } from "../walkthroughTimeline";

const roster: WalkthroughCoachPlayer[] = [
  { id: "blue", team: 0, linked: true },
  { id: "opponent", team: 1, linked: false },
];
function frames(
  ball: (s: number) => WalkthroughCoachPoint,
  car: (s: number) => WalkthroughCoachPoint,
  opponent: (s: number) => WalkthroughCoachPoint
): WalkthroughCoachFrame[] {
  return Array.from({ length: 17 }, (_, i) => ({
    t: i * 500,
    ball: ball(i / 2),
    cars: [
      { id: "blue", p: car(i / 2) },
      { id: "opponent", p: opponent(i / 2) },
    ],
  }));
}
const recovery = () =>
  frames(
    (s) => [0, -650 - 330 * s, 93],
    () => [350, 1450, 20],
    (s) => [500, -650 - 330 * s, 20]
  );
const looseBall = () =>
  frames(
    (s) => [0, 190 * s, 93],
    () => [0, -650, 20],
    (s) => [2400, 190 * s, 20]
  );

describe("walkthrough decisions and projected play", () => {
  it("keeps separately sampled replay demolitions even when the attacker has no location", () => {
    const timeline = new WalkthroughTimeline(6000, 1000);
    for (const [second, demos] of [0, 1, 2, 4, undefined, 5].entries()) {
      timeline.context(second * 1000, {
        kind: "playerContext", second, utc: new Date(second * 1000).toISOString(),
        selfTeam: 0, self: { X: 0, Y: 0, Z: 17 }, teammates: [],
        opponents: [{ slot: 0, car: demos === undefined ? { Score: 20 } : { Demos: demos } }],
      }, "owner", "Owner", "c0", new Map());
    }
    const match = timeline.finish();
    expect(match.events.map(e => [e.t, e.label])).toEqual([
      [1000, "Demolition"], [2000, "Demolition"], [3000, "2 demolitions"],
    ]);
    expect(match.frames.every(f => f.cars.length === 1)).toBe(true);
  });
  it("suggests a recovery for a linked car caught forward and preserves observations", () => {
    const source = recovery(),
      original = JSON.stringify(source);
    const notes = analyzeWalkthrough(roster, source, []);
    expect(notes.length).toBe(1);
    expect(notes[0]).toMatchObject({ playerId: "blue", kind: "decision" });
    expect(notes[0].options.some((option) => /rotate|cover/i.test(option.label))).toBe(true);
    for (const option of notes[0].options) {
      const start = source.find((f) => f.t === notes[0].t)!;
      expect(option.path[0]).toEqual({ t: start.t, car: start.cars[0].p, ball: start.ball });
      expect(option.path.at(-1)!.car[1]).toBeLessThan(start.cars[0].p[1]);
      expect(option.path.at(-1)!.t).toBeLessThanOrEqual(notes[0].t + 2500);
      expect(option.path.every((p, i) => i === 0 || p.t > option.path[i - 1].t)).toBe(true);
    }
    expect(JSON.stringify(source)).toBe(original);

    // Mirror the pitch to make the exact same play as Orange.
    const flip = (p: WalkthroughCoachPoint): WalkthroughCoachPoint => [-p[0], -p[1], p[2]];
    const flipped = source.map((f) => ({
      ...f,
      ball: flip(f.ball!),
      cars: f.cars.map((c) => ({ ...c, p: flip(c.p) })),
    }));
    const swapped = roster.map((p) => ({ ...p, team: (p.team === 0 ? 1 : 0) as 0 | 1 }));
    const orange = analyzeWalkthrough(swapped, flipped, []);
    expect(orange[0].title).toBe(notes[0].title);
    expect(orange[0].options[0].path.at(-1)!.car[1]).toBeGreaterThan(flipped[0].cars[0].p[1]);
  });

  it("compares the challenge to actual separation and projects a possible touch in 3D", () => {
    const source = looseBall(),
      [note] = analyzeWalkthrough(roster, source, []);
    expect(note.title).toBe("Step into the challenge");
    const [choice] = note.options;
    expect(choice.outcome).toContain("deflection");
    expect(choice.path.some((p) => Math.abs(p.ball[1] - (190 * p.t) / 1000) > 100)).toBe(true);
    const alreadyChallenged = frames(
      (s) => [0, 190 * s, 93],
      (s) => [0, Math.min(-650 + s * 1000, 190 * s), 20],
      (s) => [2400, 190 * s, 20]
    );
    expect(analyzeWalkthrough(roster, alreadyChallenged, [])).toEqual([]);
    // A teammate has first access. Do not mistake the linked car's support for a free challenge.
    source.forEach((f) => f.cars.push({ id: "mate", p: f.ball! }));
    const supported = analyzeWalkthrough([...roster, { id: "mate", team: 0, linked: false }], source, []);
    expect(supported.every((n) => n.options.every((o) => o.label !== "Step into the challenge"))).toBe(true);
  });

  it("praises the covered shot line and critiques timing only when a high pass is observed", () => {
    const source = frames(
      (s) => [0, -3050 - 730 * s, 315],
      () => [0, -4470, 20],
      () => [1500, -3200, 20]
    ).slice(0, 7);
    const [entry] = analyzeWalkthrough(roster, source, []);
    expect(entry).toMatchObject({ kind: "execution", title: "Good positioning, late takeoff" });
    expect(entry.options[0].outcome).toContain("possible deflection");
    expect(Math.max(...entry.options[0].path.map((p) => p.car[2]!))).toBeGreaterThan(200);
    source.forEach((f) => {
      f.ball![2] = null;
      f.cars[0].p[2] = null;
    });
    expect(analyzeWalkthrough(roster, source, []).some((n) => n.kind === "execution")).toBe(false);
  });

  it("does not cross missing observations, goals, discontinuities or unlinked identities", () => {
    const source = looseBall().slice(0, 7);
    expect(analyzeWalkthrough(roster, source, []).length).toBeGreaterThan(0);
    expect(analyzeWalkthrough(roster, source, [{ t: 1500, label: "Goal scored" }])).toEqual([]);
    expect(
      analyzeWalkthrough(
        roster,
        source.map((f, i) => ({ ...f, cut: i === 3 })),
        []
      )
    ).toEqual([]);
    expect(
      analyzeWalkthrough(
        roster,
        source.map((f, i) => ({ ...f, t: f.t + (i >= 3 ? 7000 : 0) })),
        []
      )
    ).toEqual([]);
    expect(
      analyzeWalkthrough(
        roster,
        source.map((f, i) => ({ ...f, ball: i === 3 ? null : f.ball })),
        []
      )
    ).toEqual([]);
    expect(
      analyzeWalkthrough(
        roster.map((p) => ({ ...p, linked: false })),
        source,
        []
      )
    ).toEqual([]);
    expect(
      analyzeWalkthrough(
        roster.map((p) => ({ ...p, team: null })),
        source,
        []
      )
    ).toEqual([]);
    expect(analyzeWalkthrough(roster, source, [], false)).toEqual([]);
    expect(
      analyzeWalkthrough(
        roster,
        frames(
          () => [0, 0, 93],
          () => [0, -650, 20],
          () => [2000, 0, 20]
        ),
        []
      )
    ).toEqual([]);
  });

  it("preserves unknown heights and gives only a planar approach when a touch cannot be measured", () => {
    const source = looseBall();
    source.forEach((f) => {
      f.ball![2] = null;
      f.cars[0].p[2] = null;
    });
    const [note] = analyzeWalkthrough(roster, source, []);
    expect(note.options).toHaveLength(1);
    expect(note.options[0].path.every((p) => p.car[2] === null && p.ball[2] === null)).toBe(true);
    expect(note.options[0].outcome).toContain("recorded path");
  });

  it("keeps a cover cue without drawing recovery through a car in a contested touch", () => {
    const source = frames(
      (s) => [-500, -1100 + 260 * s, 93],
      () => [0, 0, 20],
      (s) => [0, -1100 + 260 * s, 20]
    ).slice(0, 5);
    for (const frame of source) frame.cars.push(
      { id: "mate", p: [-350, frame.ball![1] + 100, 20] },
      { id: "defender", p: [2800, -500, 20] },
    );
    const twoTeams: WalkthroughCoachPlayer[] = [...roster,
      { id: "mate", team: 0, linked: false }, { id: "defender", team: 1, linked: false },
    ];
    const [note] = analyzeWalkthrough(twoTeams, source, [], true, 2);
    expect(note.options).toEqual([]);
    expect(note.roleWorkup?.support?.guide?.label).toBe("Goal-side cover");
  });

  it("weighs an approaching opponent's speed before recommending a challenge", () => {
    const source = frames(
      (s) => [0, 190 * s, 93],
      () => [0, -950, 20],
      (s) => [2700 - 2000 * s, 190 * s, 20]
    ).slice(0, 5);
    expect(analyzeWalkthrough(roster, source, [])).toEqual([]);
    // An otherwise identical opponent moving away should leave the challenge available.
    source.forEach((f) => {
      f.cars[1].p[0] = 700 + (2000 * f.t) / 1000;
    });
    expect(analyzeWalkthrough(roster, source, [])[0]?.title).toBe("Step into the challenge");
  });
});
