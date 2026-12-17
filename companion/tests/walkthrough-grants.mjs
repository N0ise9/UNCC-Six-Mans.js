import assert from "node:assert/strict";
import { createHash, randomUUID } from "node:crypto";
import { createRequire } from "node:module";
import { gunzipSync, gzipSync } from "node:zlib";

const require = createRequire(import.meta.url);
const { inspectPlayerContext, storePlayerContext } = require("../../src/runtime/playerContext.ts");
const { readCoachingMatch } = require("../../src/runtime/walkthrough.ts");
const tag = (capture, id) => createHash("sha256")
  .update("norm-walkthrough-player-v1\n" + capture.toLowerCase() + "\n" + id).digest("hex");

export async function testWalkthroughGrants(db, readPage, readMatch, indexContext) {
  const guild = "walkthrough-grants", base = Date.UTC(2026, 9, 1);
  const shared = "a".repeat(64);
  async function member(name, player, server = guild, discord = name) {
    const id = randomUUID(), link = randomUUID();
    await db.query(`INSERT INTO norm_stats.members(id,guild_id,discord_id,player_id,link,discord_username)
      VALUES($1,$2,$3,$4,$5,$6)`, [id,server,discord,player,link,name]);
    return {id, link, name, player, discord};
  }
  const recorder = await member("recorder","Steam|76561190000000001|0");
  const second = await member("second","Steam|76561190000000002|0");
  const guest = await member("guest","XboxOne|000123|0",guild,"700000000000000018");
  const score = await member("scoreboard","Epic|" + "A".repeat(32) + "|0");
  const late = await member("paired-later","PS4|15|0");
  const stale = await member("disconnected","Switch|16|0");
  const other = await member("other-guild","PSN|17|0",guild + "-other");
  const legacy = randomUUID(), captures = [randomUUID(),randomUUID()];
  const grants = new Map([[guest.link,base-1],[score.link,base-1],[late.link,base+5000]]);
  const seen = new Set();
  const paired = async links => {
    for (const l of links) seen.add(l);
    return links.filter(l => grants.has(l)).map(link => ({link,since:grants.get(link)}));
  };
  const upload = async (owner,capture,frames,format,check) => {
    const raw = frames.map(record=>JSON.stringify({capture,record})+"\n").join("");
    const batch = await inspectPlayerContext(gzipSync(raw).toString("base64"),format);
    return storePlayerContext(db,owner.id,randomUUID(),batch,check);
  };
  const point = (X,Y,Z) => ({X,Y,Z});
  const frame = (capture,s) => ({
    kind:"playerContext",source:"replay",utc:new Date(base+s*1000).toISOString(),second:s,selfTeam:1,
    self:point(500,-650-330*s,20),ball:point(0,-650-330*s,93),teammates:[],
    opponents:[{...point(350,1450,20),slot:0,walkthroughTag:tag(capture,"Xbox|123|0")},
      ...["Epic|"+"a".repeat(32)+"|0","PSN|15|0",stale.player,other.player,"Steam|76561190000000008|0"]
        .map((p,i)=>({car:{Score:20},slot:i+1,walkthroughTag:tag(capture,p)}))],
  });
  for (const [i,owner] of [recorder,second].entries()) {
    const capture = captures[i];
    await db.query(`INSERT INTO norm_stats.replay_summaries(member_id,capture,started_at,scoreboard,context)
      VALUES($1,$2,$3,'{}',$4)`,[owner.id,capture,new Date(base),{arena:"Stadium_P",durationMs:10000,sharedGame:shared}]);
    await upload(owner,capture,Array.from({length:i ? 1 : 9},(_,s)=>frame(capture,s)),11,paired);
  }
  assert.deepEqual([...seen].sort(),[guest.link,score.link,late.link,stale.link].sort());

  // New demolition observations can arrive after a richer full-roster capture. Keep
  // the measured counter on the matching slot without erasing other cars or names.
  const demoRows = [1,2,3].map(s => {
    const f = frame(captures[0],s);
    f.opponents = [{...f.opponents[0],car:{Demos:s-1}}];
    if (s===3) f.opponents[0].Y += 100;
    return f;
  });
  await upload(recorder,captures[0],demoRows,11,paired);

  // The exact same stable slot and measured position on a legacy frame carries no authority to identify it.
  const plain = frame(captures[0],9);
  plain.opponents = plain.opponents.map(({walkthroughTag,...observation})=>observation);
  await upload(recorder,captures[0],[plain],9,()=>assert.fail("Legacy context requested identities"));
  const unknown = frame(legacy,10);
  unknown.opponents = [{...point(350,1450,20),slot:0,walkthroughTag:tag(legacy,"Xbox|999|0")}];
  await upload(recorder,legacy,[unknown],11,()=>assert.fail("Unknown player reached the relay"));
  while (await indexContext(db)) { /* finish bounded context indexing */ }
  const rows = (await db.query(`SELECT e.gzip FROM norm_stats.player_context_evidence e WHERE e.member_id=ANY($1::uuid[])`,
    [[recorder.id,second.id]])).rows;
  const stored = rows.map(r=>gunzipSync(r.gzip).toString()).join("\n");
  assert.ok(stored.includes("walkthroughPlayer"));
  assert.ok(!stored.includes("walkthroughTag") && !stored.includes(guest.player) && !stored.includes(guest.link));
  assert.ok(!stored.includes(tag(captures[0],other.player)) && !stored.includes(tag(captures[0],"Xbox|123|0")));
  const mapping = await db.query("SELECT DISTINCT subject FROM norm_stats.walkthrough_players WHERE recorder=ANY($1::uuid[])",
    [[recorder.id,second.id]]);
  assert.deepEqual(mapping.rows.map(r=>r.subject).sort(),[guest.id,score.id].sort());
  const selected = (await readPage(db,guild)).matches.find(m=>m.recorder.includes("second"));
  const guestGames = () => readPage(db,guild,"?day=&size=&offset=0&player=" + guest.discord);
  assert.deepEqual((await guestGames()).matches,[selected],"An active guest grant can find the shared replay once");
  const detail = await readMatch(db,guild,selected.id);
  assert.deepEqual(detail.players.filter(p=>p.linked).map(p=>p.name).sort(),["guest","recorder","scoreboard","second"]);
  const id = detail.players.find(p=>p.name==="guest").id;
  assert.deepEqual(detail.events.filter(e=>e.label==="Demolition").map(e=>[e.t,e.playerId]),[[2000,id]]);
  assert.equal(detail.frames[0].cars.filter(c=>c.id===id).length,1,"Shared recorders yield one guest marker");
  assert.ok(detail.suggestions.some(s=>s.playerId===id),"A guest without an uploaded recording can receive coaching");
  assert.ok(!detail.frames.find(f=>f.t===9000).cars.some(c=>c.id===id));
  assert.ok(!JSON.stringify(detail).includes("walkthroughPlayer") && !JSON.stringify(detail).includes(guest.link));
  const chat=await readCoachingMatch(db,guild,guest.discord,{});
  assert.ok(chat?.moments.length,"A currently authorized guest can ask about their own decisions");
  assert.equal(await readCoachingMatch(db,guild,guest.discord,{recent:2}),null,"Two recorders share one guest game");
  assert.equal(await readCoachingMatch(db,guild,late.name,{}),null,"Pairing later cannot identify an anonymous car");
  const output=JSON.stringify(chat);
  for (const key of [guest.id,guest.link,guest.player,recorder.id,second.id,...captures])
    assert.ok(!output.includes(key),"The chat result must not contain internal player or recording identifiers");
  await db.query("UPDATE norm_stats.members SET link=NULL WHERE id=$1",[guest.id]);
  await db.query("UPDATE norm_stats.members SET link=$2 WHERE id=$1",[guest.id,randomUUID()]);
  assert.equal((await db.query("SELECT FROM norm_stats.walkthrough_players WHERE subject=$1",[guest.id])).rowCount,0);
  assert.ok(!(await readMatch(db,guild,selected.id)).players.some(p=>p.name==="guest"));
  assert.equal(await readCoachingMatch(db,guild,guest.discord,{}),null,"Re-pairing does not revive an old guest grant");
  assert.equal((await guestGames()).total,0,"Re-pairing does not revive previous search grants");
  console.info("Walkthrough names and coaches paired guests, strips unknown tags, and forgets withdrawn grants.");
}
