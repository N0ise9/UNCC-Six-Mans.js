import { analyzeWalkthrough, type WalkthroughCoachFrame as Frame } from "../walkthroughCoaching";

const roster = [
  { id: "a", linked: true, team: 0 as const }, { id: "b", linked: false, team: 0 as const },
  { id: "x", linked: false, team: 1 as const }, { id: "y", linked: false, team: 1 as const },
];

it("rechecks the path through a first player touch at 0:36 as the closest defender drives away", () => {
  // Four one-second observations with the ball initially falling toward goal.
  const frames: Frame[] = [
    { ball: [70,-2550,900], cars: [
      { id: "a", p: [-1800,-4125,17] }, { id: "b", p: [40,-1500,1040] },
      { id: "x", p: [-20,-2290,945] }, { id: "y", p: [-300,1730,17] }], t: 35000 },
    { ball: [-484,-3489,93], cars: [
      { boost: 100, id: "a", p: [-865,-3632,140] }, { id: "b", p: [-2067,-740,351] },
      { id: "x", p: [-1086,-3389,74], v: [-633,-138,-134] }, { id: "y", p: [-993,735,17] }], t: 36000 },
    { ball: [1534,-3434,93], cars: [
      { id: "a", p: [203,-3494,61] }, { id: "b", p: [-3873,-1021,21] },
      { id: "x", p: [-1161,-3393,17] }, { id: "y", p: [622,155,91] }], t: 37000 },
    { ball: [3349,-3367,93], cars: [
      { id: "a", p: [2001,-3361,169] }, { id: "b", p: [-3434,-3211,67] },
      { id: "x", p: [342,-2735,43] }, { id: "y", p: [2773,-718,17] }], t: 38000 },
  ];
  const read = (nextTeam: 0 | 1) => analyzeWalkthrough(roster, frames, [], true, 2, [{
    average: null, observed: 1, playerId: "a", scored: 0,
    touches: [{ detail: "Touch", nextTeam, score: null, t: 35790 }],
  }]);
  const notes = read(1);
  expect(notes).toHaveLength(1);
  expect(notes[0]).toMatchObject({
    context: { role: "first" },
    evidence: { before: expect.stringContaining("toward your end"), at: expect.stringMatching(/0.21 s.*moving away/),
      after: expect.stringContaining("27 m") },
    options: [], t: 36000, title: "Take the space with the ball",
  });
  expect(notes[0].roleWorkup?.first?.compare).toContain("upfield");
  // The turnover belongs in the review. Seeing a different next touch or
  // the same defender turning back in does not change the read at 0:36.
  frames[2].cars[2].p[0] = 1200;
  const [other] = read(0);
  expect(other.title).toBe(notes[0].title);
  expect(other.roleWorkup).toEqual(notes[0].roleWorkup);
  expect(other.evidence?.after).not.toEqual(notes[0].evidence?.after);
  expect(notes[0].recordedChoice).toMatch(/opponent made the next touch/i);
  expect(other.recordedChoice).toMatch(/your side made the next touch/i);
});

it("requires an incoming shot, an uncovered net and enough time to reach the suggested position", () => {
  const cover = (x: number, wideAt = Infinity, keeper = false, start = -1150) => {
    const frames = [start, -2350, -3550, -4750].map((y, i): Frame => ({
      ball: [i >= wideAt ? 1500 : 0, y, 93],
      cars: [{ id: "a", p: [x,-3200,17] }, { id: "b", p: [0, keeper ? -4700 : 1900,17] },
        { id: "x", p: [2600,300,17] }, { id: "y", p: [-1600,800,17] }],
      t: i * 1000,
    }));
    return analyzeWalkthrough(roster, frames, [], true, 2).some(n => n.tactic === "cover" && n.t === 1000);
  };
  expect(cover(1300)).toBe(true);
  expect(cover(1300, 1)).toBe(false);
  expect(cover(1300, 2)).toBe(true);
  expect(cover(1300, Infinity, true)).toBe(false);
  // A later speed increase cannot convert a 3.46 s approach into an imminent shot.
  expect(cover(1300, Infinity, false, -1550)).toBe(false);
  expect(cover(3950)).toBe(false);
});
