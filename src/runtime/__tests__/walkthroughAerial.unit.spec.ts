import { aerialChallenge } from "../walkthroughAerial";
import { analyzeWalkthrough, type Sample, type WalkthroughCoachPlayer } from "../walkthroughCoaching";

const players: WalkthroughCoachPlayer[] = [
  { id: "lead", team: 0, linked: true },
  { id: "cover", team: 0, linked: false },
  { id: "opponent", team: 1, linked: false },
  { id: "second", team: 1, linked: false },
];

function match(): Sample[] {
  return Array.from({ length: 6 }, (_, index) => {
    const s = index / 2,
      t = s * 1000;
    const ball: Sample["ball"] = [0, 500 - 600 * s, 300 + 800 * s - 325 * s * s];
    const car: Sample["car"] = [0, -1150, 20];
    return {
      ball,
      boost: 65,
      car,
      t,
      frame: {
        ball,
        t,
        cars: [
          { id: "lead", p: car, boost: 65 },
          { id: "cover", p: [350, -3900, 20] },
          { id: "opponent", p: [2450, 100, 20] },
          { id: "second", p: [3200, 4200, 20] },
        ],
      },
    };
  });
}

const assess = (samples: Sample[], side: 0 | 1 = 0) => {
  const roster = players.map<[string, WalkthroughCoachPlayer]>((p) => [
    p.id,
    side === 0 ? p : { ...p, team: p.team === 0 ? 1 : 0 },
  ]);
  return aerialChallenge(samples[0], samples[1], side, new Map(roster), "lead");
};

describe("walkthrough aerial challenges", () => {
  it("suggests a covered first-man interception and shows a reachable 3D preview", () => {
    const samples = match(),
      candidate = assess(samples);
    expect(candidate).toMatchObject({ tactic: "aerial", label: "Challenge the high ball early" });
    expect(candidate!.interceptAt).toBeGreaterThan(samples[1].t);
    expect(candidate!.target[2]).toBeGreaterThan(300);
    const notes = analyzeWalkthrough(
      players,
      samples.map((s) => s.frame),
      [], true, 2
    );
    const option = notes.flatMap((n) => n.options).find((o) => o.label === candidate!.label);
    expect(option).toBeDefined();
    expect(
      option!.path.some(
        (p) => p.car[2]! > 200 && Math.hypot(p.car[0] - p.ball[0], p.car[1] - p.ball[1], p.car[2]! - p.ball[2]!) <= 196
      )
    ).toBe(true);
  });

  it("works at the one-second walkthrough cadence and leaves an attempted aerial alone", () => {
    const sampled = match()
      .slice(0, 4)
      .map(({ frame }, second) => ({
        ...frame,
        t: second * 1000,
        ball: [0, 500 - 600 * second, Math.max(93, 300 + 800 * second - 325 * second ** 2)] as Sample["ball"],
      }));
    for (const f of sampled) f.cars[0].p[1] = -1400;
    const choices = () =>
      analyzeWalkthrough(players, sampled, [], true, 2)
        .flatMap((n) => n.options)
        .map((o) => o.label);
    expect(choices()).toContain("Challenge the high ball early");
    sampled[2].cars[0].p = [0, -950, 320];
    expect(choices()).not.toContain("Challenge the high ball early");
  });

  it("does not send the first car up when the covering teammate is leaving the lane", () => {
    const samples = match();
    samples[0].frame.cars[1].p = [0, -3900, 20];
    samples[1].frame.cars[1].p = [900, -3700, 20];
    expect(assess(samples)).toBeNull();
  });

  it("makes the same choice from the opposite end and across the midfield line", () => {
    const samples = match(),
      candidate = assess(samples)!;
    for (const sample of samples) {
      sample.ball[1] *= -1;
      for (const actor of sample.frame.cars) actor.p[1] *= -1;
    }
    const mirrored = assess(samples, 1)!;
    expect(mirrored.target).toEqual([candidate.target[0], -candidate.target[1], candidate.target[2]]);
    expect(mirrored.interceptAt).toBe(candidate.interceptAt);
    for (const sample of samples) {
      sample.ball[1] -= 2000;
      for (const actor of sample.frame.cars) actor.p[1] -= 2000;
    }
    expect(assess(samples, 1)?.tactic).toBe("aerial");
  });

  it.each([
    [
      "unknown car height",
      (s: Sample) => {
        s.car[2] = null;
      },
    ],
    [
      "unknown ball height",
      (s: Sample) => {
        s.ball[2] = null;
      },
    ],
    [
      "low ball",
      (s: Sample) => {
        s.ball[2] = 95;
      },
    ],
    [
      "unknown boost",
      (s: Sample) => {
        s.boost = undefined;
      },
    ],
    [
      "insufficient boost",
      (s: Sample) => {
        s.boost = 20;
      },
    ],
    [
      "already airborne",
      (s: Sample) => {
        s.car[2] = 180;
      },
    ],
    [
      "last defender",
      (s: Sample) => {
        s.frame.cars[1].p[1] = 900;
      },
    ],
    [
      "no visible opponent",
      (s: Sample) => {
        s.frame.cars.splice(2);
      },
    ],
    [
      "lost race",
      (s: Sample) => {
        s.frame.cars[2].p = [0, -550, 350];
      },
    ],
    [
      "teammate's aerial",
      (s: Sample) => {
        s.frame.cars.push({ id: "nearMate", p: [0, -550, 250] });
      },
    ],
    [
      "near a wall",
      (s: Sample) => {
        s.ball[0] = 4000;
      },
    ],
  ] as const)("withholds an aerial for %s", (_, alter) => {
    const samples = match();
    samples.forEach(alter);
    const roster = new Map([...players, { id: "nearMate", team: 0 as const, linked: false }].map((p) => [p.id, p]));
    expect(aerialChallenge(samples[0], samples[1], 0, roster, "lead")).toBeNull();
  });
});
