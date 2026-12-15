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
  const notes = analyzeWalkthrough(roster, frames, [], true, 2, [{
    average: null, observed: 1, playerId: "a", scored: 0,
    touches: [{ detail: "Touch", nextTeam: 1, score: null, t: 35790 }],
  }]);
  expect(notes).toHaveLength(1);
  expect(notes[0]).toMatchObject({
    context: { role: "first" },
    evidence: { before: expect.stringContaining("toward your end"), at: expect.stringMatching(/0.21 s.*moving away/),
      after: expect.stringContaining("27 m") },
    options: [], t: 36000, title: "Take the space with the ball",
  });
  expect(notes[0].roleWorkup?.first?.compare).toContain("upfield");
});

it("requires continuing danger, an uncovered net and enough time to reach the suggested position", () => {
  const cover = (x: number, wide = false, keeper = false) => {
    const frames = [-1550, -2350, -3550, -4750].map((y, i): Frame => ({
      ball: [wide && i >= 2 ? 1500 : 0, y, 93],
      cars: [{ id: "a", p: [x,-3200,17] }, { id: "b", p: [0, keeper ? -4700 : 1900,17] },
        { id: "x", p: [2600,300,17] }, { id: "y", p: [-1600,800,17] }],
      t: i * 1000,
    }));
    return analyzeWalkthrough(roster, frames, [], true, 2).some(n => n.tactic === "cover");
  };
  expect(cover(1300)).toBe(true);
  expect(cover(1300, true)).toBe(false);
  expect(cover(1300, false, true)).toBe(false);
  expect(cover(3950)).toBe(false);
});
