import {
  analyzeWalkthrough,
  type WalkthroughCoachFrame as Frame,
  type WalkthroughCoachPlayer as Player,
} from "../walkthroughCoaching";
import { readSituation } from "../walkthroughSituation";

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

const read = (frames: Frame[], players = doubles) =>
  readSituation(frames, 1000, new Map(players.map(p => [p.id, p])), "me", 0, players.length / 2);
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

  it("credits dropping behind a pushing partner on either team", () => {
    const frames = play([200, 0, -550, -790], [-1400, -250, 620, 900]);
    const [blue] = coach(frames);
    expect(blue).toMatchObject({
      decision: "adapt",
      title: "Good adjustment when cover moved up",
      recordedChoice: expect.stringMatching(/behind the ball/),
      compare: expect.stringMatching(/keep that separation/i),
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

  it("distinguishes two converging challenges from a separate rebound lane", () => {
    const frames = overlap();
    expect(coach(frames)[0]).toMatchObject({
      title: "Leave room for the next touch",
      compare: expect.stringMatching(/between the ball and your goal/),
      recordedChoice: expect.stringMatching(/both cars/i),
    });
    expect(coach(withCover(overlap()), triples)[0].compare).toMatch(/side of the challenge/);
    frames[2].cars[0].p[0] = -1250;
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
    missing[2].cars.pop();
    const jumped = push();
    jumped[0].cars[1].p[1] = -4100;
    for (const frames of [missing, jumped]) expect(coach(frames).some(n => n.decision === "adapt")).toBe(false);
  });
});

describe("pressure before and after possession", () => {
  const retreat = (second?: number[]) =>
    play([340, 600, 630, 640], [-1500, -1400, -1300, -1200], [1300, 850, 1800, 2350], second);

  it("follows a defender who was closing but disengaged after the decision", () => {
    const frames = retreat();
    expect(read(frames)).toMatchObject({
      opponentRetreat: true, closing: false, space: true, intervention: true,
      evidence: { after: expect.stringMatching(/defender moved away/i) },
    });
    expect(coach(frames)[0]).toMatchObject({
      title: "Take the space with the ball", context: { role: "first" }, options: [],
    });
  });

  it("checks the other defender even when the first opponent has turned away", () => {
    const frames = retreat([-2900, -2500, -1150, -600]);
    expect(read(frames)).toMatchObject({
      opponentRetreat: true, closing: true, space: false, secondChallenge: true,
      evidence: { after: expect.stringMatching(/another opponent closed in/i) },
    });
    const [note] = analyzeWalkthrough(doubles, frames, [], true, 2, [{
      playerId: "me", average: null, observed: 1, scored: 0,
      touches: [{ t: 1000, detail: "Touch", score: null }],
    }]);
    expect(note).toMatchObject({
      title: "Play before the gap closes", detail: expect.stringMatching(/second opponent/i), options: [],
    });
  });

  it("does not grant lasting space if pressure returns after a brief opening", () => {
    const frames = retreat();
    frames[3].cars[2].p[0] = 480;
    expect(read(frames)).toMatchObject({ opponentRetreat: true, space: false });
    expect(coach(frames).some(n => n.title === "Take the space with the ball")).toBe(false);
  });

  it("checks for a short-lived second challenge between otherwise open observations", () => {
    const frames = retreat([-2250, -1800, -1880, -2220]);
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
    expect(read(frames)).toMatchObject({ secondChallenge: true, closing: true, space: false });
  });

  it("withholds movement claims without history, follow-through or reliable opponent tracking", () => {
    const frames = retreat();
    const untracked = doubles.map(p => ({ ...p, tracked: p.id !== "second" }));
    for (const scene of [read(frames.slice(1)), read(frames.slice(0, 2)), read(frames, untracked)]) {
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

  it("checks which teammate stays with the ball before awarding space to the viewer", () => {
    const frames = retreat();
    for (const f of frames) {
      const [me, mate] = f.cars;
      [me.p, mate.p] = [mate.p, me.p];
    }
    expect(read(frames)).toMatchObject({ teammateControl: true, space: false });
    frames[2].cars[1].p[1] = -400;
    expect(read(frames).teammateControl).toBe(false);
  });
});
