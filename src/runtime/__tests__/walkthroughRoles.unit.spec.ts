import type { WalkthroughCoachFrame, WalkthroughCoachPlayer } from "../walkthroughCoaching";
import { explainRoles, reviewContext, reviewRotations } from "../walkthroughRoles";

const players: WalkthroughCoachPlayer[] = [
  { id: "a", linked: true, team: 0 },
  { id: "b", linked: false, team: 0 },
  { id: "c", linked: false, team: 0 },
  { id: "x", linked: false, team: 1 },
  { id: "y", linked: false, team: 1 },
  { id: "z", linked: false, team: 1 },
];
const roster = new Map(players.map(row=>[row.id,row]));
const at = (t: number, y: number): WalkthroughCoachFrame => ({
  t, ball: [0, 2500, 70],
  cars: [
    { id: "a", p: [0, y, 17] }, { id: "b", p: [600, 800, 17] }, { id: "c", p: [-720, -1400, 17] },
    { id: "x", p: [1250, 3950, 17] }, { id: "y", p: [-1320, 4200, 17] }, { id: "z", p: [-1500, 2100, 17] },
  ],
});
const format = (size: 1 | 2, t: number, y: number): WalkthroughCoachFrame => {
  const frame = at(t, y);
  frame.cars = frame.cars.filter(c => (size === 1 ? "ax" : "abxy").includes(c.id));
  return frame;
};
describe("role workups and observed handoffs", () => {
  it("keeps duel reads about the player's own shot, recovery and defending", () => {
    const solo = [0, 500, 1000].map(t => format(1, t, 2200));
    const tips = explainRoles(solo[0], roster, "a", 0, 1);
    expect(Object.keys(tips!)).toEqual(["solo"]);
    expect(tips?.solo).toMatchObject({ decision: "shot", guide: { label: "Open shot lane" } });
    expect(tips?.solo?.advanced).toMatch(/opponent.*m .*open net/);
    expect(JSON.stringify(tips)).not.toMatch(/teammate|partner|pass/i);
    expect(reviewRotations(players, solo, [], 1, 500)[0]).toMatchObject({
      rotations: [], spans: [{ role: "solo", t: 0 }],
    });

    const threat = format(1, 0, -3400);
    threat.ball = [0, -2000, 93];
    threat.cars[1].p = [0, -1880, 17];
    const defense = explainRoles(threat, roster, "a", 0, 1)?.solo;
    expect(defense?.decision).toBe("contain");
    expect(defense?.compare).toMatch(/between the ball and your goal/);
    expect(JSON.stringify(defense)).not.toMatch(/teammate|partner|pass/i);
    threat.ball[1] = -3900;
    threat.cars[0].p[1] = -4600;
    threat.cars[1].p[1] = -3780;
    expect(explainRoles(threat, roster, "a", 0, 1)?.solo?.compare).toMatch(/block it now/);
  });
  it("assigns only first and second/last in doubles and withholds close races", () => {
    const role = (frame: WalkthroughCoachFrame, id: string) => reviewContext(frame, roster, id, 0, 2)?.role;
    const frames = [2200, 2200, 2200, 900, -400, -400, -400].map((y, i) => format(2, i * 500, y));
    expect([role(frames[0], "a"), role(frames[0], "b")]).toEqual(["first", "last"]);
    expect(role(frames[3], "a")).toBeUndefined();
    expect(role(frames[3], "b")).toBeUndefined();
    expect([role(frames[6], "a"), role(frames[6], "b")]).toEqual(["last", "first"]);
    const row = reviewRotations(players, frames, [], 2, 500)[0];
    expect(row.spans.map(span => span.role)).toEqual(["first", "last"]);
    expect(row.rotations).toEqual([{ from: "first", role: "last", settleMs: 1000, t: 2000 }]);
    const tips = explainRoles(frames[0], roster, "a", 0, 2);
    expect(Object.keys(tips!)).toEqual(["first", "last"]);
    expect(JSON.stringify(tips)).not.toMatch(/third|first two players|teammates/);
  });
  it("distinguishes doubles cover from a third player's separate support in the same contest", () => {
    const frame = at(1000, 800);
    frame.cars[1].p = [0, 2400, 17];
    frame.cars[3].p = [0, 2590, 17];
    const doubles = { ...frame, cars: frame.cars.filter(c => !["c", "z"].includes(c.id)) };
    expect(reviewContext(doubles, roster, "a", 0, 2)?.role).toBe("last");
    const tip = explainRoles(doubles, roster, "a", 0, 2)?.last;
    expect(tip?.decision).toBe("contest");
    expect(tip?.cue).toMatch(/only other defender/);
    expect(tip?.advanced).toMatch(/clear/);
    expect(reviewContext(frame, roster, "a", 0, 3)?.role).toBe("support");
    expect(explainRoles(frame, roster, "a", 0, 3)?.support?.decision).toBe("contest");
  });
  it("keeps both interior players in support in fours without assuming permanent assignments", () => {
    const frame = at(0, 2200);
    frame.cars.push({ id: "d", p: [500, -300, 17] }, { id: "u", p: [-3500, 0, 17] });
    const four = new Map(roster);
    four.set("d", { id: "d", linked: false, team: 0 });
    four.set("u", { id: "u", linked: false, team: 1 });
    expect(["a", "b", "d", "c"].map(id => reviewContext(frame, four, id, 0, 4)?.role))
      .toEqual(["first", "support", "support", "last"]);
    expect(explainRoles(frame, four, "b", 0, 4)?.support?.advanced).toMatch(/other support/);
  });
  it("does not label two players as second when a single teammate is closest to both ball and goal", () => {
    const frame = at(0, -3150);
    frame.ball = [0, -2750, 93];
    frame.cars[1].p = [0, -500, 17];
    frame.cars[2].p = [3000, -2400, 17];
    expect(["a", "b", "c"].map(id => reviewContext(frame, roster, id, 0, 3)?.role))
      .toEqual([undefined, undefined, undefined]);
  });
  it("withholds shot cues from the wrong side, across a teammate, and from the air", () => {
    const frame = at(0, 2200);
    const shot = () => explainRoles(frame, roster, "a", 0, 3)?.first?.decision;
    expect(shot()).toBe("shot");
    frame.cars[0].p[1] = 2750;
    expect(shot()).toBe("control");
    frame.cars[0].p[1] = 2200;
    frame.cars[1].p = [0, 3450, 17];
    expect(shot()).not.toBe("shot");
    frame.cars[1].p[0] = 1500;
    frame.cars[0].p[2] = 900;
    expect(shot()).toBeUndefined();
    frame.cars[0].p[2] = 17;
    frame.cars[1].p[2] = null;
    expect(explainRoles(frame, roster, "a", 0, 3)).toBeUndefined();
  });
  it("does not create handoffs across duplicated cars, substitution, cuts or missing players", () => {
    const frames = [2200, 2200, 2200, 900, -400, -400, -400].map((y, i) => format(2, i * 500, y));
    const invalid: WalkthroughCoachFrame[] = [
      { ...frames[3], cars: frames[3].cars.slice(0, 1) },
      { ...frames[3], cars: [...frames[3].cars, frames[3].cars[0]] },
      { ...frames[3], cars: frames[3].cars.map(c => c.id === "b" ? { ...c, id: "c" } : c) },
      { ...frames[3], cut: true },
    ];
    for (const gap of invalid) {
      const interrupted = [...frames.slice(0, 3), gap, ...frames.slice(4)];
      expect(reviewRotations(players, interrupted, [], 2, 500)[0].rotations).toEqual([]);
    }
    const dupe = format(2, 0, 2200);
    dupe.cars[3].id = "x";
    expect(explainRoles(dupe, roster, "a", 0, 2)).toBeUndefined();
    expect(explainRoles(invalid[3], roster, "a", 0, 2)).toBeUndefined();
    expect(reviewRotations(players, frames, [], null, 500)).toEqual([]);
    expect(reviewRotations(players, frames, [], 5, 500)).toEqual([]);
  });
  it("offers different coaching at the same moment for first, second and third", () => {
    const workup = explainRoles(at(0, 2200), roster, "a", 0, 3);
    expect(workup?.first?.title).toMatch(/Shoot now/);
    expect(workup?.support?.title).toMatch(/Take over/);
    expect(workup?.last?.title).toMatch(/goal side/);
  });
  it("includes opposing control, aerials and loose balls without guessing missing opponents", () => {
    const contested = at(0, 1300);
    contested.cars[3].p = [0, 2540, 17];
    expect(explainRoles(contested, roster, "a", 0, 3)?.first?.title).toMatch(/Pressure the carrier/);
    expect(explainRoles(contested, roster, "a", 0, 3)?.support?.title).toMatch(/Cover the challenge/);
    expect(explainRoles(at(0, 1400), roster, "a", 0, 3)?.first?.title).toMatch(/loose ball/);
    const air = { ...contested, ball: [0, 2500, 680] as [number, number, number] };
    expect(explainRoles(air, roster, "a", 0, 3)?.support?.title).toMatch(/aerial/);
    expect(explainRoles({ ...contested, cars: contested.cars.slice(0,-1) }, roster, "a",0,3)).toBeUndefined();
  });
  it("measures a sustained handoff and ignores a one-frame role flip", () => {
    const frames = [at(0,2200),at(500,2200),at(1000,2200),at(1500,-3300),at(2000,2200),
      at(2500,-3300),at(3000,-3300),at(3500,-3300)];
    const row = reviewRotations(players,frames,[],3,500)[0];
    expect(row.rotations).toEqual([{ from:"first",role:"last",settleMs:1500,t:2500 }]);
    expect(row.spans.map(span=>span.role)).toEqual(["first","last"]);
    expect(reviewRotations(players,frames,[{t:2300,label:"Kickoff"}],3,500)[0].rotations).toEqual([]);
    expect(reviewRotations(players,frames.filter(f=>f.t!==2000 && f.t!==1500),[],3,500)[0].rotations).toEqual([]);
  });
});
