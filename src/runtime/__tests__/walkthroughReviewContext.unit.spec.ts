import { reviewContext, type WalkthroughCoachFrame, type WalkthroughCoachPlayer } from "../walkthroughCoaching";

describe("whole-match coaching context", () => {
  const roster = new Map<string, WalkthroughCoachPlayer>(["a", "b", "c"].map(id =>
    [id, { id, linked: true, team: 0 }]
  ));
  const frame: WalkthroughCoachFrame = { t: 5000, ball: [0, 2200, 120], cars: [
    { id: "a", p: [0, 1400, 17] },
    { id: "b", p: [0, 300, 17] },
    { id: "c", p: [0, -1700, 17] },
  ] };
  it("distinguishes roles within the same attack without a permanent player label", () => {
    expect(reviewContext(frame, roster, "a", 0, 3)).toEqual({ role: "first", zone: "attacking end" });
    expect(reviewContext(frame, roster, "b", 0, 3)?.role).toBe("support");
    expect(reviewContext(frame, roster, "c", 0, 3)?.role).toBe("last");
    expect(reviewContext({ ...frame, ball: [0, -2300, 17] }, roster, "c", 0, 3))
      .toEqual({ role: undefined, zone: "defensive end" });
  });
  it("does not assign a team role from partial footage or an unknown format", () => {
    expect(reviewContext({ ...frame, cars: frame.cars.slice(0, 2) }, roster, "a", 0, 3))
      .toEqual({ zone: "attacking end" });
    expect(reviewContext(frame, roster, "a", 0, null)?.role).toBeUndefined();
    expect(reviewContext({ ...frame, ball: null }, roster, "a", 0, 3)).toBeUndefined();
  });
});
