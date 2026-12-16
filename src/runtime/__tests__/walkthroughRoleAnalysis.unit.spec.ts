import type { WalkthroughCoachFrame, WalkthroughCoachPlayer } from "../walkthroughCoaching";
import { analyzeRoleDecisions, reviewLastBack } from "../walkthroughRoleAnalysis";
import { measuredPlay } from "../walkthroughMeasuredPlay";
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
// The ball rolls into the defensive half, the first player meets it at 0:36
// and the closest opponent turns away. A second defender can close the gap.
function collection(sign: number, pressure = false): WalkthroughCoachFrame[] {
  return [-1250, -1750, -2150, -2150, -1800, -1470, -1000, -600].map((y, i) => ({
    ball: [0, sign * y, 93],
    cars: [
      { id: "a", p: [0, sign * (i === 0 ? -2150 : y - 150), 17] },
      { id: "b", p: [-1000, sign * -4150, 17] },
      { id: "x", p: [[650, 900, 1260, 1760, 2110, 2550, 2880, 2990][i], sign * y, 17] },
      { id: "y", p: [pressure ? [3400, 2800, 2080, 1250, 550, 450, 320, 250][i] : 3400, sign * y, 17] },
    ],
    t: 35000 + i * 500,
  }));
}
describe("match-wide role decisions", () => {
  it("follows the ball through the 0:36 collection and drops the stale goal-line guide on either side", () => {
    for (const sign of [1, -1]) {
      const lineup = players.map(p => ({ ...p, team: (sign < 0 ? 1 - p.team! : p.team) as 0 | 1 }));
      const play = collection(sign);
      const roles = reviewRotations(lineup, play, [], 2, 500);
      const result = analyzeRoleDecisions(lineup, play, [], roles, 2, 500)[0];
      const clip = result.groups.find(g => g.role === "first" && g.scenario === "onBall")?.examples[0];
      expect(clip).toMatchObject({
        t: 36000,
        evidence: { before: expect.any(String), at: expect.any(String), after: expect.any(String) },
        roleWorkup: { first: { decision: "control" }, last: { decision: "control" } },
      });
      expect(clip?.roleWorkup?.first?.cue).toMatch(/backed off/);
      expect(clip?.roleWorkup?.first?.compare).toMatch(/upfield/);
      expect(clip?.roleWorkup?.first?.guide).toBeUndefined();
      expect(clip?.roleWorkup?.last?.guide).toBeUndefined();
    }
  });
  it("does not give the same free-space cue when a second challenger moves in", () => {
    const play = collection(1, true);
    const roles = reviewRotations(players, play, [], 2, 500);
    const clip = analyzeRoleDecisions(players, play, [], roles, 2, 500)[0].groups[0].examples[0];
    expect(clip.t).toBe(36000);
    expect(clip.roleWorkup?.first?.cue).toMatch(/closing/);
    expect(clip.roleWorkup?.first?.decision).toBe("control");
  });
  it("uses only measured evidence on the same side of a phase break, roster change or impossible jump", () => {
    const roster = new Map(players.map(p => [p.id, p]));
    for (const kind of ["cut", "missing", "jump", "sub", "kickoff", "gap", "goal", "untracked"]) {
      const play = collection(1);
      const events = [];
      const current = new Map(roster);
      if (kind === "cut") play[3].cut = true;
      if (kind === "missing") play[3].cars.pop();
      if (kind === "jump") play[3].cars[2].p[0] = -2750;
      if (kind === "sub") play[3].cars[2].id = "z";
      if (kind === "kickoff" || kind === "goal") events.push({ t: 36250, label: kind });
      if (kind === "gap") play.splice(3, 1);
      if (kind === "untracked") current.set("x", { ...roster.get("x")!, tracked: false });
      const check = measuredPlay(play, events, current, 2, 500);
      const scene = check.at(2, "a", 0, [{ t: 36300, score: null, detail: "Recorded touch" }]);
      expect(scene.evidence.after).toBeUndefined();
      // Missing later data limits the outcome. Only a missing earlier
      // observation or an untracked participant invalidates the opening.
      expect(scene.space).toBe(kind !== "untracked");
      expect(scene.opponentRetreat).toBe(kind !== "untracked");
      expect(check.at(3, "a", 0).evidence.before).toBeUndefined();
    }
  });
  it("reports a later recovery separately from the earlier last-back decision", () => {
    const play = collection(1);
    play[0].ball = [0, -1970, 93];
    play[0].cars[0].p[1] = -3350;
    play[0].cars[1].p = [-2000, -950, 17];
    play[0].cars[2].p = [50, -1830, 17];
    for (const [i, f] of play.entries()) {
      f.cars[1].p = [-2000, -950, 17];
      if (i === 1) f.cars[0].p[1] = -2700;
      if (i === 2) f.cars[0].p[1] = -2200;
    }
    const example = reviewLastBack(players, play, [], 2, 500)[0].examples[0];
    expect(example).toMatchObject({ decision: "challenge", t: 35000 });
    expect(example.evidence.after).toMatch(/space to take the ball upfield/);
    expect(example.alternative).toMatch(/Block an immediate shot/);
    expect(example.guide?.label).toBe("Goal-side cover");
    for (const f of play.slice(1)) f.cars[2].p[0] = 300;
    const contested = reviewLastBack(players, play, [], 2, 500)[0].examples[0];
    expect(contested.evidence.after).not.toMatch(/space to take the ball upfield/);
    expect(contested.alternative).toBe(example.alternative);
    expect(contested.guide).toEqual(example.guide);
  });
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
