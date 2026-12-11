import type { WalkthroughCoachFrame, WalkthroughCoachPlayer } from "../walkthroughCoaching";
import { analyzeRoleDecisions } from "../walkthroughRoleAnalysis";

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
