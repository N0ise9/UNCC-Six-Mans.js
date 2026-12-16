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

  it("keeps a different decision visible instead of filling the match with the same recovery", () => {
    const clips = [recovery(), recovery(), recovery(), looseBall(), recovery()];
    const source = clips.flatMap((clip, i) => clip.map(f => ({ ...f, t: f.t + 25000 * i })));
    const notes = analyzeWalkthrough(roster, source, [], true, 1);
    expect(notes.filter(n => n.tactic === "rotate")).toHaveLength(2);
    expect(notes.filter(n => n.tactic === "challenge")).toHaveLength(1);
  });

  it("compares the challenge with continuing on the current line and projects a possible touch in 3D", () => {
    const source = looseBall(),
      [note] = analyzeWalkthrough(roster, source, [], true, 1);
    expect(note.title).toBe("Step into the challenge");
    expect(note.context?.role).toBe("solo");
    expect(note.advanced).toContain("turn back");
    const [choice] = note.options;
    expect(choice.outcome).toContain("deflection");
    expect(choice.path.some((p) => Math.abs(p.ball[1] - (190 * p.t) / 1000) > 100)).toBe(true);
    const alreadyChallenged = frames(
      (s) => [0, 190 * s, 93],
      (s) => [0, Math.min(-650 + s * 1000, 190 * s), 20],
      (s) => [2400, 190 * s, 20]
    );
    const collected = analyzeWalkthrough(roster, alreadyChallenged, [], true, 1);
    expect(collected.every(n => !n.options.length && n.roleWorkup?.solo?.decision === "control")).toBe(true);
    // A teammate has first access. Do not mistake the linked car's support for a free challenge.
    source.forEach((f) => f.cars.push({ id: "mate", p: f.ball! }, { id: "other", p: [-3500, 3900, 17] }));
    const supported = analyzeWalkthrough([...roster, { id: "mate", team: 0, linked: false },
      { id: "other", team: 1, linked: false }], source, [], true, 2);
    expect(supported.every((n) => n.options.every((o) => o.label !== "Step into the challenge"))).toBe(true);
  });

  it("praises the covered shot line and critiques timing only when a high pass is observed", () => {
    const source = frames(
      (s) => [0, -3050 - 730 * s, 315],
      () => [0, -4470, 20],
      () => [1500, -3200, 20]
    ).slice(0, 7);
    const [entry] = analyzeWalkthrough(roster, source, []);
    expect(entry).toMatchObject({ kind: "execution", title: "You covered the line. Could you jump sooner?" });
    expect(analyzeWalkthrough(roster, source, [{ t: 1850, label: "Save", playerId: "blue" }])).toEqual([]);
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
    expect(analyzeWalkthrough(roster, source, [], true, 1).length).toBeGreaterThan(0);
    expect(analyzeWalkthrough(roster, source, [{ t: 1500, label: "Goal scored" }], true, 1)).toEqual([]);
    expect(
      analyzeWalkthrough(
        roster,
        source.map((f, i) => ({ ...f, cut: i === 3 })),
        [], true, 1
      )
    ).toEqual([]);
    expect(
      analyzeWalkthrough(
        roster,
        source.map((f, i) => ({ ...f, t: f.t + (i >= 3 ? 7000 : 0) })),
        [], true, 1
      )
    ).toEqual([]);
    expect(
      analyzeWalkthrough(
        roster,
        source.map((f, i) => ({ ...f, ball: i === 3 ? null : f.ball })),
        [], true, 1
      )
    ).toEqual([]);
    expect(
      analyzeWalkthrough(
        roster.map((p) => ({ ...p, linked: false })),
        source,
        [], true, 1
      )
    ).toEqual([]);
    expect(
      analyzeWalkthrough(
        roster.map((p) => ({ ...p, team: null })),
        source,
        [], true, 1
      )
    ).toEqual([]);
    expect(analyzeWalkthrough(roster, source, [], false, 1)).toEqual([]);
    expect(
      analyzeWalkthrough(
        roster,
        frames(
          () => [0, 0, 93],
          () => [0, -650, 20],
          () => [2000, 0, 20]
        ),
        [], true, 1
      )
    ).toEqual([]);
  });

  it("withholds a challenge on missing heights, unknown format or a missing defender", () => {
    const source = looseBall();
    expect(analyzeWalkthrough(roster, source, [])).toEqual([]);
    expect(analyzeWalkthrough(roster, source, [], true, 2)).toEqual([]);
    expect(analyzeWalkthrough(roster, source, [], true, 1)).toHaveLength(1);
    source.forEach((f) => {
      f.ball![2] = null;
      f.cars[0].p[2] = null;
    });
    expect(analyzeWalkthrough(roster, source, [], true, 1)).toEqual([]);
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
    expect(note.context?.role).toBe("last");
    expect(note.roleWorkup?.support).toBeUndefined();
    expect(note.roleWorkup?.last?.guide?.label).toBe("Goal-side cover");
  });

  it("weighs an approaching opponent's speed before recommending a challenge", () => {
    const source = frames(
      (s) => [0, 190 * s, 93],
      () => [0, -950, 20],
      (s) => [2700 - 2000 * s, 190 * s, 20]
    ).slice(0, 5);
    expect(analyzeWalkthrough(roster, source, [], true, 1)).toEqual([]);
    // An otherwise identical opponent moving away should leave the challenge available.
    source.forEach((f) => {
      f.cars[1].p[0] = Math.min(3900, 700 + (2000 * f.t) / 1000);
    });
    expect(analyzeWalkthrough(roster, source, [], true, 1)[0]?.title).toBe("Step into the challenge");
  });

  it("uses the projected interception rather than sending a player after a ball they cannot beat", () => {
    const source = frames(
      s => [0, 1200 * s, 93],
      () => [0, -100, 20],
      () => [0, 2850, 20]
    ).slice(0, 6);
    expect(analyzeWalkthrough(roster, source, [], true, 1).some(n => n.tactic === "challenge")).toBe(false);
    const partial = looseBall().slice(0, 5);
    partial[2].cars.pop();
    expect(analyzeWalkthrough(roster, partial, [], true, 1)).toEqual([]);
    expect(analyzeWalkthrough(roster.map(p => ({ ...p, tracked: p.linked })), looseBall(), [], true, 1)).toEqual([]);
  });

  it("keeps the same free-space cue across a shot, a loose touch and a controlled follow-up", () => {
    const source = frames(
      s => [0, Math.max(0, s - 0.5) * 1400, 93],
      () => [0, -120, 20],
      () => [0, 1700, 20]
    ).slice(0, 5);
    const points = analyzeWalkthrough(roster, source, [], true, 1);
    expect(points[0]).toMatchObject({ roleWorkup: { solo: { decision: "control" } }, options: [] });
    expect(points[0].evidence?.after).toContain("nearest opponent was 3 m");
    const shot = analyzeWalkthrough(roster, source, [{ t: 800, label: "Shot", playerId: "blue" }], true, 1);
    for (const f of source.slice(2)) f.cars[0].p[1] = f.ball![1] - 120;
    const controlled = analyzeWalkthrough(roster, source, [], true, 1);
    expect(controlled[0].evidence?.after).not.toBe(points[0].evidence?.after);
    for (const [note] of [shot, controlled]) {
      expect(note.t).toBe(points[0].t);
      expect(note.roleWorkup).toEqual(points[0].roleWorkup);
      expect(note.title).toBe(points[0].title);
      expect(note.recordedChoice).toBeUndefined();
    }
  });

  it("reinforces holding the shot line without inventing a teammate or repeating the same cue", () => {
    const source = Array.from({ length: 40 }, (_, i): WalkthroughCoachFrame => ({
      t: i * 1000, ball: [0, -1750, 93],
      cars: [{ id: "blue", p: [0, -3200, 17] }, { id: "opponent", p: [0, -1650, 17] }],
    }));
    const notes = analyzeWalkthrough(roster, source, [], true, 1);
    expect(notes).toHaveLength(1);
    expect(notes[0].recordedChoice).toContain("stayed between");
    expect(JSON.stringify(notes)).not.toMatch(/teammate|partner/);
  });
  it.each([0, 1] as const)("uses the measured next touch for side %s in a duel", nextTeam => {
    const timeline = new WalkthroughTimeline(3000, 1000);
    timeline.arena = "Stadium_P";
    for (let second = 0; second <= 3; second++) {
      timeline.context(second * 1000, {
        kind: "playerContext", second, utc: new Date(second * 1000).toISOString(),
        selfTeam: 0, teamSize: 1, opponentSize: 1, self: { X: 0, Y: -160, Z: 17 },
        teammates: [], opponents: [{ X: 0, Y: 2000, Z: 17, slot: 0 }], ball: { X: 0, Y: 0, Z: 93 },
      }, "blue", "Owner", "c0", new Map());
    }
    timeline.coachEvent(1100, {
      at: 1100, seq: 1, kind: "replayCoach", event: "touch", side: 0, nextTeam,
    }, "blue", "c0");
    const notes = timeline.finish().suggestions;
    expect(notes[0].recordedChoice).toContain(nextTeam === 0 ? "You reached" : "An opponent made");
    expect(JSON.stringify(notes)).not.toMatch(/teammate|partner/);
  });
});
