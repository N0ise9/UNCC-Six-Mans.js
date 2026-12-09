import assert from "node:assert/strict";
import { test } from "node:test";
import { rankLineups } from "../cloudflare/public/companion-assets/analytics-lineups.mjs";

const player = (id, rates, games=12, counts=[games,games,games]) => {
  const reported = {}, totals = {games};
  ["goals","assists","saves"].forEach((key,i) => {
    reported[key] = counts[i];
    totals[key] = counts[i] ? rates[i]*counts[i] : null;
  });
  return {id,name:id,windows:{all:{reported,totals}}};
};
const club = [player("Striker",[4,1,0]),player("Passer",[1,4,1]),player("Keeper",[0,1,4]),
  player("Backup",[1,1,1]),player("New",[11,12,30],2),player("No reports",[0,0,0],12,[0,1,2])];

test("ranks team sizes with distinct complementary role holders and individual measurement evidence", () => {
  for (const size of [2,3,4]) {
    const r = rankLineups(club,"all",size);
    assert.equal(r.eligible,4);
    assert.equal(r.totalPlayers,6);
    assert.equal(r.poolSize,4);
    assert.equal(r.examined,[6,4,1][size-2]);
    assert.equal(r.ranked,r.examined);
    assert.equal(r.limited,false);
    const best = r.best[0];
    assert.equal(best.ids.length,size);
    assert.equal(best.games,12*size);
    assert.equal(best.minGames,12);
    assert.equal(new Set(best.roles.map(j=>j.playerId)).size,Math.min(3,size));
    for (const role of best.roles) {
      const evidence = club.find(p=>p.id===role.playerId).windows.all;
      assert.equal(role.reported,evidence.reported[role.key]);
      assert.equal(role.rate,evidence.totals[role.key]/role.reported);
      assert.ok(role.value >= 0 && role.value <= 100);
    }
    assert.ok(best.reasons.length >= 1);
    assert.ok(!r.worst.some(w=>r.best.some(b=>b.ids.join()===w.ids.join())));
    if (r.worst.length) assert.ok(best.score>r.worst[0].score);
    if (size===3) assert.deepEqual(best.roles.map(j=>j.playerId),["Striker","Passer","Keeper"]);
    if (size===4) {
      assert.deepEqual(r.worst,[]);
      assert.ok(best.reasons.some(s=>s.includes("Backup adds depth") && s.includes("12 games reporting")));
    }
  }
});

test("reports ties and missing evidence truthfully", () => {
  const equal = ["a","b","c","d"].map(id=>player(id,[0,0,0]));
  const all = rankLineups(equal,"all",3);
  assert.equal(all.tied,true);
  assert.deepEqual(all.worst,[]);
  assert.equal(all.best[0].score,50);
  assert.deepEqual(rankLineups([...equal].reverse(),"all",3),all);
  assert.equal(rankLineups(equal,"week",2).eligible,0);
  const missing = rankLineups(equal.map(p=>player(p.id,[2,2,0],7,[7,7,0])),"all",2);
  assert.equal(missing.examined,6);
  assert.equal(missing.ranked,0);
  assert.deepEqual(missing.best,[]);
  assert.equal(rankLineups(club,"all",3,{ids:[]}).examined,0);
});

test("filters restrict candidates without changing the guild baseline and retain independent role denominators", () => {
  const extra = player("Partial",[100,0,2],16,[3,0,14]);
  const r = rankLineups([...club,extra],"all",2,{ids:["Keeper","Partial"]});
  assert.equal(r.eligible,5);
  assert.equal(r.poolSize,2);
  assert.deepEqual(r.eligibleIds,["Backup","Keeper","Partial","Passer","Striker"]);
  const exact = r.best[0], scorer = exact.roles.find(j=>j.key==="goals");
  assert.equal(scorer.playerId,"Partial");
  assert.equal(scorer.rate,100);
  assert.equal(scorer.reported,3);
  assert.equal(scorer.value,68.8,"3 reports shrink an outlier relative to the full five-person peer group");
  assert.deepEqual(rankLineups([...club,extra].reverse(),"all",2,{ids:new Set(["Partial","Keeper"])}).best[0],exact);
});

test("a small server can explore tentative teams without inventing a fourth player or a ranking contrast", () => {
  const small = [player("A",[2,1,1],13),player("B",[9,0,2],1),player("C",[0,7,0],1),player("D",[0,0,0],0)];
  assert.equal(rankLineups(small,"all",2).eligible,1);
  const provisional = rankLineups(small,"all",3,{provisional:true});
  assert.equal(provisional.minimumGames,1);
  assert.equal(provisional.eligible,3);
  assert.equal(provisional.totalCombinations,1);
  assert.equal(provisional.tied,false);
  assert.deepEqual(provisional.worst,[]);
  assert.equal(provisional.best[0].provisional,2);
  assert.ok(provisional.best[0].roles.filter(r=>r.reported===1).every(r=>Math.abs(r.value-50)<4));
  assert.ok(provisional.best[0].reasons.some(s=>s.includes("fewer than three reporting games")));
  assert.equal(rankLineups(small,"all",4,{provisional:true}).ranked,0);
});

test("a narrow full-precision spread is distinguished from genuinely tied results", () => {
  const roster = [player("a",[1,1,1],5000),player("b",[1,1,1],10000),player("c",[1,1,1],15000),
    player("baseline",[0,0,0],8)];
  const result = rankLineups(roster,"all",2,{ids:["a","b","c"]});
  assert.equal(result.tied,false);
  assert.ok(result.scorePrecision > 1);
  assert.ok(result.best[0].score > result.worst[0].score);
});

test("samples large searches reproducibly and checks every small group", () => {
  const large = Array.from({length:38},(_,i)=>player(String(i).padStart(2,"0"),[i%3,i%5,i%7]));
  const result = rankLineups(large,"all",4);
  assert.equal(result.totalCombinations,73815);
  assert.equal(result.limited,true);
  assert.equal(result.examined,20000);
  assert.deepEqual(rankLineups([...large].reverse(),"all",4).best,result.best);
  for(const team of [...result.best,...result.worst]) assert.equal(new Set(team.ids).size,4);
  const pool=large.slice(0,6).map(p=>p.id);
  assert.equal(rankLineups(large,"all",4,{ids:pool}).examined,15);
});
