import assert from "node:assert/strict";
import {randomUUID,createHash} from "node:crypto";
import {gzipSync} from "node:zlib";

export async function testCoachingGames(writer,indexAnalyticsPage,buildRocketAnalytics) {
  const member=randomUUID(),capture=randomUUID(),guild="190000000000000041",user="190000000000000042";
  const start=Date.UTC(2026,0,7,14),utc=ms=>new Date(start+ms).toISOString();
  const vec=(y)=>({X:0,Y:y,Z:17});
  const frames=[[450,800],[450,300],[450,-50],[300,-100],[0,-150],[-400,-200],[-700,-220]].map(([car,ball],i)=>
    ({capture,seq:i,record:{kind:"replayPosition",utc:utc(i*250),Arena:"Stadium_P",segment:1,TeamNum:0,
      Location:vec(car),BallLocation:vec(ball),BlueCount:2,OrangeCount:2}}));
  const coach=(i,ms,event,fields)=>({capture,seq:1000000000+i,record:{kind:"replayCoach",utc:utc(ms),ms,event,...fields}});
  const sidecar=[coach(0,0,"start",{exactStart:true,sharedGame:"f".repeat(64)}),
    coach(1,500,"clock",{seconds:235,boost:12}),coach(2,750,"pickup",{TeamNum:0,pad:"small",Location:vec(-100)}),
    coach(3,1250,"clock",{seconds:234,boost:22})];
  const batch=async(entries)=>{
    const b=gzipSync(entries.map(e=>JSON.stringify(e)).join("\n")+"\n");
    await writer.query(`INSERT INTO norm_stats.telemetry_batches(member_id,id,record_count,source_hash,gzip)
      VALUES($1,$2,$3,$4,$5)`,[member,randomUUID(),entries.length,createHash("sha256").update(b).digest(),b]);
  };
  await writer.query("INSERT INTO norm_stats.members(id,guild_id,discord_id,player_id,link) VALUES($1,$2,$3,$4,$5)",
    [member,guild,user,"Steam|coach-fixture|0",randomUUID()]);
  try {
    await batch(frames);
    await batch(sidecar);
    // Retries can overlap and arrive out of order.
    await batch([sidecar[1],frames[4],frames[3]]);
    let pages=0;
    while(await indexAnalyticsPage(writer)) assert.ok(++pages<100);
    const report=async ms=>(await buildRocketAnalytics(writer,guild,"Coaching fixture",utc(ms))).players[0].coaching;
    const current=await report(2000);
    assert.equal(current.games.length,1);
    assert.deepEqual(current.games[0].recovery,{opportunities:1,completed:1,seconds:[0.8]});
    assert.equal(current.games[0].boostRoutes[0].meanGain,10);
    assert.equal(current.games[0].review[0].clock,235);
    assert.ok(!JSON.stringify(current).includes("f".repeat(64)));
    const past=await report(600);
    assert.equal(past.games[0].recovery.opportunities,1);
    assert.equal(past.games[0].recovery.completed,0);
    assert.deepEqual(past.games[0].review,[]);
    console.log("Verified overlapping archives, historical snapshot cutoff and timestamped coaching recovery in PostgreSQL.");
  } finally {
    await writer.query("DELETE FROM norm_stats.members WHERE id=$1",[member]);
  }
}
