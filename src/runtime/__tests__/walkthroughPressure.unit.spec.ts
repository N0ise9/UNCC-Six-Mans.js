import { analyzeWalkthrough, type WalkthroughCoachFrame, type WalkthroughCoachPlayer } from "../walkthroughCoaching";
import { outletLaneOpen, projectedPathBlocked, readPressure } from "../walkthroughPressure";
import { explainRoles } from "../walkthroughRoles";

const players: WalkthroughCoachPlayer[] = [
  {id:"you",team:1,linked:true}, {id:"front",team:1,linked:false}, {id:"back",team:1,linked:false},
  {id:"opponent",team:0,linked:false}, {id:"other",team:0,linked:false}, {id:"goal",team:0,linked:false},
];
const roster = new Map(players.map(player=>[player.id,player]));
const contested: WalkthroughCoachFrame = {
  t:1000,ball:[-1600,-3400,165],cars:[
    {id:"you",p:[-800,-2000,17]}, {id:"front",p:[-1700,-3400,180]}, {id:"back",p:[-1200,200,17]},
    {id:"opponent",p:[-1510,-3410,70]}, {id:"other",p:[-3000,-3100,17]}, {id:"goal",p:[-1200,-4650,17]},
  ],
};
const frames: WalkthroughCoachFrame[] = [
  {...contested,t:0,ball:[-2190,-3200,1220],cars:contested.cars.map(c=>c.id==="front" ?
    {...c,p:[-2810,-3140,1350]} : c.id==="you" ? {...c,p:[-1580,-1590,17]} : c)},
  contested,
  {...contested,t:2000,ball:[-1730,-2910,103],cars:contested.cars.map(c=>c.id==="you" ? {...c,p:[-600,-990,17]} : c)},
  {...contested,t:3000,ball:[-1620,-2240,101]},
];
describe("possession and pass-lane safeguards", () => {
  it("rejects an alternative through another car but not a spatially separate line", () => {
    const nearby: WalkthroughCoachFrame[] = [0,500,1000].map(t=>({
      t,ball:[0,0,90],cars:[{id:"opponent",p:[400,0,17]}],
    }));
    const samples=nearby.map(frame=>({t:frame.t,ball:frame.ball!,car:[0,0,17] as [number,number,number],frame}));
    expect(projectedPathBlocked([{t:0,car:[0,0,17]},{t:500,car:[400,0,17]}],samples,roster,"you")).toBe(true);
    expect(projectedPathBlocked([{t:0,car:[0,0,17]},{t:500,car:[400,0,650]}],samples,roster,"you")).toBe(false);
  });
  it("sees a contested ball rather than recommending a pass to second man", () => {
    expect(readPressure(contested,roster,"you",1,3)).toMatchObject({contested:true,room:false});
    const review=analyzeWalkthrough(players,frames,[],true,3);
    expect(review.find(s=>s.t===1000)).toMatchObject({
      title:"Cover the next touch, not a pass",roleWorkup:{support:{guide:{label:"Goal-side cover"}}},
    });
    expect(review.flatMap(s=>s.options).some(s=>s.tactic==="support")).toBe(false);
  });
  it("keeps a supported outlet possible, but rejects an opponent in the passing lane", () => {
    expect(outletLaneOpen([0,0,17],[1800,0,17],[{id:"enemy",p:[850,1050,17]}])).toBe(true);
    expect(outletLaneOpen([0,0,17],[1800,0,17],[{id:"enemy",p:[850,50,17]}])).toBe(false);
    const frame: WalkthroughCoachFrame = { ...contested,ball:[0,0,100],cars:[
      {id:"you",p:[1600,0,17]}, {id:"front",p:[0,100,17]}, {id:"back",p:[0,2700,17]},
      {id:"opponent",p:[1000,0,17]}, {id:"other",p:[-2200,-500,17]}, {id:"goal",p:[-1200,-3400,17]},
    ] };
    const moved = {...frame,cars:frame.cars.map(c=>c.id==="opponent" ? {...c,p:[1100,-1400,17] as const} : c)
      .map(c=>({...c,p:[...c.p] as [number,number,number]}))};
    expect(explainRoles(frame,roster,"you",1,3)?.support?.compare).not.toContain("Offer the open outlet");
    expect(explainRoles(moved,roster,"you",1,3)?.support?.compare).toContain("Offer the open outlet");
    expect(readPressure({...frame,cars:frame.cars.slice(0,-1)},roster,"you",1,3)).toBeUndefined();
  });
});
