import type { WalkthroughCoachFrame, WalkthroughCoachPlayer } from "../walkthroughCoaching";
import { analyzeRoleDecisions, reviewLastBack } from "../walkthroughRoleAnalysis";
import { explainRoles, reviewContext, reviewRotations } from "../walkthroughRoles";

const players: WalkthroughCoachPlayer[] = [
  { id: "a", linked: true, team: 0 }, { id: "b", linked: false, team: 0 }, { id: "c", linked: false, team: 0 },
  { id: "x", linked: false, team: 1 }, { id: "y", linked: false, team: 1 }, { id: "z", linked: false, team: 1 },
];
const frames = Array.from({length: 21}, (_,i): WalkthroughCoachFrame => ({
  t:i*500, ball:[0,2300,65],cars:[
    {id:"a",p:[0,2150,17]}, {id:"b",p:[800,1400,17]}, {id:"c",p:[-1000,300,17]},
    {id:"x",p:[1800,3000,17]}, {id:"y",p:[-1600,4200,17]}, {id:"z",p:[1300,4400,17]},
  ],
}));
const timeline = (role: "first"|"support"|"last") => [{
  playerId:"a",rotations:[],spans:[{t:0,end:10500,role}],
}];
describe("match-wide role decisions", () => {
  it("counts solo possessions without inventing teammate decisions or rotation handoffs", () => {
    const duels = frames.map(f => ({ ...f, cars: f.cars.filter(c => ["a", "x"].includes(c.id)) }));
    const roles = reviewRotations(players, duels, [], 1, 500);
    const result = analyzeRoleDecisions(players, duels, [], roles, 1, 500)[0];
    expect(result.groups).toHaveLength(1);
    expect(result.groups[0]).toMatchObject({
      examples: [{ roleWorkup: { solo: { decision: "shot" } } }],
      opportunities: 1, role: "solo", scenario: "onBall",
    });
    expect(roles[0].rotations).toHaveLength(0);
    expect(reviewLastBack(players, duels, [], 1, 500)).toEqual([]);
    expect(analyzeRoleDecisions(players, duels, [], timeline("first"), 1, 500)).toEqual([]);
  });
  it("attributes a contested follow-up to the last defender in doubles", () => {
    const doubles = frames.map(({ t, ball }): WalkthroughCoachFrame => ({
      ball, t, cars: [
        { id: "a", p: [0, 1000, 17] }, { id: "b", p: [0, 2150, 17] },
        { id: "x", p: [100, 2400, 17] }, { id: "y", p: [1300, 3500, 17] },
      ],
    }));
    const roles = reviewRotations(players, doubles, [], 2, 500);
    const result = analyzeRoleDecisions(players, doubles, [], roles, 2, 500)[0];
    expect(result.groups[0]).toMatchObject({
      choices: { heldGoalSide: 1 },
      examples: [{ roleWorkup: { last: { decision: "contest" } } }],
      opportunities: 1, role: "last", scenario: "contestedSupport",
    });
    expect(analyzeRoleDecisions(players, doubles, [], timeline("support"), 2, 500)).toEqual([]);
  });
  it("recognizes an uncovered defender even if the recovering partner is farther from the ball", () => {
    for (const side of [0, 1] as const) {
      const sign = side === 0 ? 1 : -1;
      const lineup = players.map(p => ({ ...p, team: (side ? 1 - p.team! : p.team) as 0 | 1 }));
      const roster = new Map(lineup.map(p => [p.id, p]));
      const defense = frames.map(({ t }): WalkthroughCoachFrame => ({
        ball: [0, -2200 * sign, 93], t, cars: [
          { id: "a", p: [0, -3400 * sign, 17] }, { id: "b", p: [0, 1500 * sign, 17] },
          { id: "x", p: [0, -2050 * sign, 17] }, { id: "y", p: [1300, 3500 * sign, 17] },
        ],
      }));
      const primary = reviewContext(defense[0], roster, "a", side, 2);
      expect(primary?.role).toBe("last");
      expect(reviewContext(defense[0], roster, "b", side, 2)?.role).not.toBe("last");
      expect(explainRoles(defense[0], roster, "a", side, 2)?.last?.decision).toBe("contain");
      const example = reviewLastBack(lineup, defense, [], 2, 500)[0].examples[0];
      expect(example).toMatchObject({ decision: "shadow", t: 0 });
      expect(example.cue).toMatch(/partner/);
      expect(example.advanced).toMatch(/shot line/);
    }
  });
  it("rejects episodes with measured breaks in an opponent's track", () => {
    const broken = frames.map((f, i) => ({
      ...f, cars: f.cars.map(c => c.id === "x" && i % 2 ? { ...c, p: [-3000, 0, 17] as typeof c.p } : c),
    }));
    expect(analyzeRoleDecisions(players, broken, [], timeline("first"), 3, 500)).toEqual([]);
  });
  it("only counts observed defending time while the linked player is on the field", () => {
    const substitution = frames.map(({ ball, t, cars }) => ({
      ball, t, cars: cars.filter(c => ![t < 2000 ? "c" : "a", "z"].includes(c.id)),
    }));
    expect(reviewLastBack(players, substitution, [], 2, 500)[0].observedSeconds).toBe(1);
  });
  it("counts one sustained episode and does not count the player's own shot as the follow-up shot", () => {
    const result=analyzeRoleDecisions(players,frames,[
      {t:1000,label:"Shot",playerId:"a"},{t:2000,label:"Shot",playerId:"b"},
    ],timeline("first"),3,500)[0];
    expect(result.groups[0]).toMatchObject({scenario:"onBall",opportunities:1,choices:{shot:1},
      afterChoice:{shot:{teamShot:1}}});
    const only=analyzeRoleDecisions(players,frames,[{t:1000,label:"Shot",playerId:"a"}],timeline("first"),3,500)[0];
    expect(only.groups[0].afterChoice).toEqual({shot:{similarTerritory:1}});
  });
  it("observes a separate support decision without claiming a pass was made", () => {
    const supportFrames=frames.map(f=>({...f,cars:f.cars.map(c=>c.id==="a" ? {...c,p:[0,1000,17] as const} :
      c.id==="b" ? {...c,p:[0,2120,17] as const} : c).map(c=>({...c,p:[...c.p] as [number,number,number]}))}));
    expect(analyzeRoleDecisions(players,supportFrames,[],timeline("support"),3,500)[0].groups[0]).toMatchObject({
      scenario:"attackingSupport",choices:{stayedAvailable:1},outcomes:{similarTerritory:1},
    });
    expect(analyzeRoleDecisions(players,supportFrames,[],timeline("last"),3,500)[0].groups[0].scenario)
      .toBe("protectCounter");
  });
  it("does not count missing teams or a window that would straddle a cut", () => {
    const sparse=frames.map(f=>({...f,cars:f.cars.slice(0,4)}));
    expect(analyzeRoleDecisions(players,sparse,[],timeline("first"),3,500)).toEqual([]);
    expect(analyzeRoleDecisions(players,frames.slice(0,4),[{t:1000,label:"Kickoff"}],timeline("first"),3,500))
      .toEqual([]);
  });
});
