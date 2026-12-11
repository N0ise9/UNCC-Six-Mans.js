import type { WalkthroughCoachFrame, WalkthroughCoachPlayer } from "../walkthroughCoaching";
import { explainRoles, reviewRotations } from "../walkthroughRoles";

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
describe("role workups and observed handoffs", () => {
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
