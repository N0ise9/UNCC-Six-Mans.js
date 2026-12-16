import {
  analyzeWalkthrough,
  type WalkthroughCoachFrame as Frame,
  type WalkthroughCoachPlayer as Player,
} from "../walkthroughCoaching";
import { readSituation } from "../walkthroughSituation";
import { explainRoles } from "../walkthroughRoles";

const doubles: Player[] = [
  { id: "me", team: 0, linked: true },
  { id: "mate", team: 0, linked: false },
  { id: "first", team: 1, linked: false },
  { id: "second", team: 1, linked: false },
];
const triples: Player[] = [
  ...doubles,
  { id: "cover", team: 0, linked: false },
  { id: "third", team: 1, linked: false },
];

// At 1 Hz only the second sample has both measured history and 1.5 s of follow-through.
function play(meY: number[], mateY: number[], firstX?: number[], secondX?: number[]): Frame[] {
  return meY.map((y, i) => ({
    t: 1000 * i,
    ball: [0, 800, 93],
    cars: [
      { id: "me", p: [0, y, 17] },
      { id: "mate", p: [180, mateY[i], 17] },
      { id: "first", p: [firstX?.[i] ?? 840, 800, 17] },
      { id: "second", p: [secondX?.[i] ?? -2950, 800, 17] },
    ],
  }));
}

const roster = (players: Player[]) => new Map(players.map(p => [p.id, p]));
const read = (frames: Frame[], players = doubles, t = 1000) =>
  readSituation(frames, t, roster(players), "me", 0, players.length / 2);
const coach = (frames: Frame[], players = doubles) =>
  analyzeWalkthrough(players, frames, [], true, players.length / 2);

function withCover(frames: Frame[]) {
  for (const f of frames) {
    f.cars.push({ id: "cover", p: [0, -2200, 17] }, { id: "third", p: [1750, 3000, 17] });
  }
  return frames;
}

describe("reading the teammate's route through a decision", () => {
  const push = () => play([200, 350, 640, 480], [-1400, -250, 620, 900]);
  const overlap = () => play([-1150, -550, 440, 660], [-250, 500, 840, 1100]);

  it("recognizes the first player's access when their only cover commits to the same ball", () => {
    const [note] = coach(push());
    expect(note).toMatchObject({
      t: 1000, playerId: "me", decision: "adapt", options: [],
      title: "Who covers when your teammate goes?",
      cue: expect.stringMatching(/first play/i),
      compare: expect.stringMatching(/once your teammate takes over/i),
      recordedChoice: expect.stringMatching(/both of you/i),
      evidence: {
        before: expect.stringMatching(/22 m behind/),
        at: expect.stringMatching(/12 m upfield/),
        after: expect.stringMatching(/1 s later/),
      },
    });
    expect(note.roleWorkup?.first).toMatchObject({ decision: "adapt", title: note.title });
  });

  it("keeps dropping behind a pushing partner in the recorded evidence on either team", () => {
    const frames = play([200, 0, -550, -790], [-1400, -250, 620, 900]);
    const [blue] = coach(frames);
    expect(blue).toMatchObject({
      decision: "adapt",
      title: "Who covers when your teammate goes?",
      recordedChoice: expect.stringMatching(/behind the ball/),
      compare: expect.stringMatching(/if your teammate keeps coming/i),
    });
    const joined = structuredClone(frames);
    joined[2].cars[0].p[1] = 640;
    expect(coach(joined)[0]).toMatchObject({
      title: blue.title, cue: blue.cue, compare: blue.compare,
      recordedChoice: expect.stringMatching(/both of you/i),
    });
    for (const f of frames) {
      f.ball![1] *= -1;
      for (const car of f.cars) car.p[1] *= -1;
    }
    const [orange] = coach(frames, doubles.map(p => ({ ...p, team: p.team === 0 ? 1 : 0 })));
    expect(orange).toMatchObject({ title: blue.title, evidence: blue.evidence, compare: blue.compare });
  });

  it("does not claim a loss of cover in triples with a defender still behind", () => {
    const frames = withCover(push());
    expect(read(frames, triples).adjustment).toBeUndefined();
    expect(coach(frames, triples).some(n => n.decision === "adapt")).toBe(false);
  });

  it("keeps a teammate's decision risk independent of who eventually recovers", () => {
    const frames = push();
    const actual = read(frames);
    const prefix = read(frames.slice(0, 2));
    const changed = push();
    changed[2].cars[1].p[1] = -1300;
    changed[2].ball = [140, 1300, 800];
    changed[2].cars[2].p[0] = 2750;
    const alternate = read(changed);
    expect(prefix.adjustment?.recordedChoice).toBeUndefined();
    expect(prefix.adjustment?.evidence.after).toBeUndefined();
    expect(alternate.adjustment?.recordedChoice).not.toEqual(actual.adjustment?.recordedChoice);
    for (const scene of [actual, alternate]) {
      expect(scene.adjustment).toMatchObject({
        title: prefix.adjustment!.title, cue: prefix.adjustment!.cue, compare: prefix.adjustment!.compare,
        advanced: prefix.adjustment!.advanced,
      });
      expect(explainRoles(frames[1], roster(doubles), "me", 0, 2, scene)).toEqual(
        explainRoles(frames[1], roster(doubles), "me", 0, 2, prefix)
      );
    }
  });

  it("distinguishes two converging challenges from a separate rebound lane", () => {
    const frames = overlap();
    expect(coach(frames)[0]).toMatchObject({
      title: "Leave room for the next touch",
      compare: expect.stringMatching(/between the ball and your goal/),
      recordedChoice: expect.stringMatching(/both cars/i),
    });
    expect(coach(withCover(overlap()), triples)[0].compare).toMatch(/side of the challenge/);
    frames[2].cars[0].p[0] = -1250;
    expect(read(frames).adjustment).toMatchObject({
      title: "Leave room for the next touch",
      evidence: { after: expect.stringMatching(/15 m apart/) },
    });
    expect(read(frames).adjustment?.recordedChoice).not.toMatch(/both cars/i);
    frames[1].cars[0].p[0] = -950;
    expect(read(frames).adjustment).toBeUndefined();
  });

  it.each([
    [-100, /delay the opponent/i],
    [-900, /close the gap while your teammate covers/i],
  ] as const)("waits for actual handoff when the partner's current depth is %i", (depth, advice) => {
    const frames = play([-750, -300, 0, 200], [650, depth, -1450, -1820]);
    expect(coach(frames)[0]).toMatchObject({
      decision: "adapt", title: "Time the handoff", compare: expect.stringMatching(advice),
    });
    frames[2].cars[1].p[1] = 320;
    expect(read(frames).adjustment).toMatchObject({
      title: "Time the handoff", compare: expect.stringMatching(advice),
      evidence: { after: expect.stringMatching(/farther upfield/) },
    });
    frames[1].cars[1].v = [0, 400, 0];
    expect(read(frames).adjustment).toBeUndefined();
  });

  it("does not turn ordinary zone coverage or a ball rolling to a waiting teammate into a push", () => {
    const wide = push();
    wide.forEach((f, i) => { f.cars[1].p[0] = [180, 1450, 2100, 2300][i]; });
    expect(read(wide).adjustment).toBeUndefined();
    const waiting = play([200, 350, -180, -450], [-250, -250, -250, -250]);
    waiting[0].ball![1] = 1950;
    waiting[2].ball![1] = -40;
    expect(read(waiting).adjustment).toBeUndefined();
    const braking = push();
    braking[1].cars[1].v = [0, -300, 0];
    expect(read(braking).adjustment).toBeUndefined();
  });

  it("does not stitch a push across a reset, missing opponent or jump in a teammate's track", () => {
    const interrupted = analyzeWalkthrough(doubles, push(), [{ t: 1500, label: "Goal" }], true, 2);
    expect(interrupted.some(n => n.decision === "adapt")).toBe(false);
    const missing = push();
    missing[1].cars.pop();
    const jumped = push();
    jumped[0].cars[1].p[1] = -4100;
    for (const frames of [missing, jumped]) expect(coach(frames).some(n => n.decision === "adapt")).toBe(false);
    const laterGap = push();
    laterGap[2].cars.pop();
    const [note] = coach(laterGap);
    expect(note.decision).toBe("adapt");
    expect(note.compare).toBe(coach(push())[0].compare);
    expect(note.evidence?.after).toBeUndefined();
    expect(note.recordedChoice).toBeUndefined();
  });
});

describe("pressure before and after possession", () => {
  const retreat = (second?: number[]) =>
    play([340, 600, 630, 640], [-1500, -1400, -1300, -1200], [1300, 850, 1800, 2350], second);

  it("records a defender turning away only after the turn became visible", () => {
    const frames = retreat();
    expect(read(frames)).toMatchObject({
      opponentRetreat: false, closing: true, space: false, intervention: false,
      evidence: { after: expect.stringMatching(/defender moved away/i) },
    });
    const later = read(frames, doubles, 2000);
    expect(later).toMatchObject({ opponentRetreat: true, closing: false, space: true, intervention: true });
    expect(explainRoles(frames[2], roster(doubles), "me", 0, 2, later)?.first).toMatchObject({
      decision: "control", title: "Take the space with the ball",
    });
    const observedRetreat = play([600, 630, 640, 650], [-1400, -1300, -1200, -1100], [850, 1800, 2350, 2500]);
    expect(coach(observedRetreat)[0]).toMatchObject({
      title: "Take the space with the ball", context: { role: "first" }, options: [],
    });
  });

  it("checks the other defender even when the first opponent has turned away", () => {
    const frames = retreat([-2900, -2500, -1150, -600]);
    expect(read(frames)).toMatchObject({
      opponentRetreat: false, closing: true, space: false, secondChallenge: false,
      evidence: { after: expect.stringMatching(/another opponent closed in/i) },
    });
    expect(read(frames, doubles, 2000)).toMatchObject({
      opponentRetreat: true, closing: true, space: false, secondChallenge: true,
    });
    const closing = play([600, 630, 640, 650], [-1400, -1300, -1200, -1100],
      [850, 1800, 2350, 2500], [-2500, -1150, -600, -350]);
    const [note] = analyzeWalkthrough(doubles, closing, [], true, 2, [{
      playerId: "me", average: null, observed: 1, scored: 0,
      touches: [{ t: 1000, detail: "Touch", score: null }],
    }]);
    expect(note).toMatchObject({
      title: "Play before the gap closes", detail: expect.stringMatching(/second opponent/i), options: [],
    });
  });

  it("does not grant lasting space if pressure returns after a brief opening", () => {
    const frames = retreat();
    expect(read(frames, doubles, 2000).space).toBe(true);
    frames[3].cars[2].p[0] = 480;
    expect(read(frames, doubles, 2000)).toMatchObject({ opponentRetreat: true, space: true });
    expect(read(frames, doubles, 3000)).toMatchObject({ opponentRetreat: false, closing: true, space: false });
  });

  it("checks for a short-lived second challenge between otherwise open observations", () => {
    const frames = play([340, 600, 630, 640], [-1500, -1400, -1300, -1200],
      [650, 1050, 1800, 2350], [-2250, -1800, -1880, -2220]);
    expect(read(frames).space).toBe(true);
    frames.splice(2, 0, {
      t: 1500, ball: [0, 800, 93],
      cars: [
        { id: "me", p: [0, 610, 17] },
        { id: "mate", p: [180, -1350, 17] },
        { id: "first", p: [1340, 800, 17] },
        { id: "second", p: [-1180, 800, 17] },
      ],
    });
    expect(read(frames)).toMatchObject({ secondChallenge: false, closing: false, space: true });
    expect(read(frames, doubles, 1500)).toMatchObject({ secondChallenge: true, closing: true, space: false });
    expect(read(frames, doubles, 2000).space).toBe(true);
  });

  it("requires history and reliable tracking for movement claims, and follow-through for recorded outcomes", () => {
    const frames = retreat();
    const untracked = doubles.map(p => ({ ...p, tracked: p.id !== "second" }));
    expect(read(frames.slice(0, 2)).closing).toBe(true);
    expect(read(frames.slice(0, 2)).evidence.after).toBeUndefined();
    for (const scene of [read(frames.slice(1)), read(frames, untracked)]) {
      expect(scene).toMatchObject({ space: false, opponentRetreat: false, closing: false });
      expect(scene.adjustment).toBeUndefined();
    }
  });

  it("does not infer a retreat from the ball moving away from a stationary defender", () => {
    const frames = retreat();
    for (const f of frames) f.cars[2].p[0] = 850;
    for (const f of frames.slice(2)) {
      f.ball![1] = 2100;
      f.cars[0].p[1] = 1900;
    }
    expect(read(frames).opponentRetreat).toBe(false);
  });

  it("checks the line to goal only from the approach, ignoring later deflections or touches", () => {
    const incoming = play([-3500, -3500, -3500], [1500, 1500, 1500]);
    incoming[0].ball = [0, -1150, 93];
    incoming[1].ball = [0, -2350, 93];
    incoming[2].ball = [0, -3550, 93];
    const before = read(incoming.slice(0, 2));
    expect(before.threat).toBe(true);
    expect(before.goalSeconds).toBeCloseTo(2770 / 1200);
    expect(read(incoming).evidence.after).toMatch(/toward your end/);
    incoming[2].ball = [1500, -900, 93];
    const touches = [{ t: 1100, score: null, detail: "Touch" }];
    const changed = readSituation(incoming, 1000, roster(doubles), "me", 0, 2, touches);
    expect(changed).toMatchObject({ threat: true, goalSeconds: before.goalSeconds, intervention: false });
    expect(changed.evidence.after).toMatch(/across the field/);
    touches[0].t = 950;
    expect(readSituation(incoming, 1000, roster(doubles), "me", 0, 2, touches))
      .toMatchObject({ threat: false, intervention: true });
    incoming[1].ball = [1450, -2350, 93];
    expect(read(incoming).threat).toBe(false);
  });

  it("only prefixes a buildup caution to the role's own advanced advice", () => {
    const frames = withCover(retreat());
    const scene = read(frames, triples);
    const workup = () => explainRoles(frames[1], roster(triples), "me", 0, 3, scene)!;
    const original = workup();
    const caution = "Watch whether the central defender has recovered.";
    scene.buildup = { caution, lostCover: true, vector: [3, 0.2, 0, 0.1, 0.3, 0] };
    for (const role of ["first", "support", "last"] as const) {
      expect(workup()[role]).toEqual({ ...original[role], advanced: caution + " " + original[role]!.advanced });
    }
    scene.buildup.caution = original.first!.advanced;
    expect(workup().first).toEqual(original.first);
  });

  it("checks which teammate stays with the ball before awarding space to the viewer", () => {
    const frames = play([600, 630, 640, 650], [-1400, -1300, -1200, -1100], [1400, 1800, 2350, 2500]);
    for (const f of frames) {
      const [me, mate] = f.cars;
      [me.p, mate.p] = [mate.p, me.p];
    }
    expect(read(frames)).toMatchObject({ teammateControl: true, space: false });
    frames[2].cars[1].p[1] = -400;
    expect(read(frames).teammateControl).toBe(true);
    expect(read(frames, doubles, 2000).teammateControl).toBe(false);
  });
});
