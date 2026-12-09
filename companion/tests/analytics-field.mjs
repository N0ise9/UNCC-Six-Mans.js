import assert from 'node:assert/strict';
import {createHash, randomUUID} from 'node:crypto';
import {gzipSync} from 'node:zlib';

// Exercise the actual upgrade path with the same writer role used by the bot.
// All database handles are supplied by the disposable PostgreSQL integration harness.
export async function testFieldAnalytics({admin, writer, migrate, indexAnalyticsPage, buildRocketAnalytics, analyticsPages}) {
  const guild = '150000000000000001', away = '150000000000000002';
  const user = '150000000000000003', peer = '150000000000000004';
  const longRouteUser = '150000000000000005', missingUser = '150000000000000006', breaksUser = '150000000000000007';
  const member = randomUUID(), orange = randomUUID(), longRun = randomUUID(), missing = randomUUID(), otherGuild = randomUUID();
  const breaks = randomUUID();
  const history = randomUUID(), path = randomUUID(), otherPath = randomUUID();
  const day = new Date();
  day.setUTCHours(0,0,0,0);
  const time = (age, ms) => new Date(day.getTime() - age * 86400000 + ms).toISOString();
  const position = (x,y,z=17) => ({X:x,Y:y,Z:z});
  const cell = (x,y) => Math.min(14,Math.floor((y + 5120) / 10240 * 15)) * 12 +
    Math.min(11,Math.floor((4096 - x) / 8192 * 12));
  const count = bins => bins.reduce((total,[,n]) => total+n,0);
  const bin = (bins,key) => new Map(bins).get(key) ?? 0;
  const sample = (capture,seq,age,ms,self,game={}) => ({capture,seq,record:{
    kind:'sample',utc:time(age,ms),self,game:{Arena:'Stadium_P',PlaylistId:13,...game}
  }});
  const player = (id,server,discord) => writer.query(
    'INSERT INTO norm_stats.members(id,guild_id,discord_id,player_id,link) VALUES($1,$2,$3,$4,$5)',
    [id,server,discord,'Steam|' + discord + '|0',randomUUID()]);
  const legacy = (id,entry) => writer.query(
    'INSERT INTO norm_stats.records(member_id,capture,seq,payload) VALUES($1,$2,$3,$4)',
    [id,entry.capture,entry.seq,entry.record]);
  const archive = async (id,entries) => {
    const gzip = gzipSync(entries.map(row => JSON.stringify(row)).join('\n') + '\n');
    await writer.query(`INSERT INTO norm_stats.telemetry_batches(member_id,id,record_count,source_hash,gzip)
      VALUES($1,$2,$3,$4,$5)`,[id,randomUUID(),entries.length,createHash('sha256').update(gzip).digest(),gzip]);
  };
  const drain = async () => {
    let iterations = 0;
    while (await indexAnalyticsPage(writer)) assert.ok(++iterations < 100,'Spatial backlog did not drain');
  };
  const report = () => buildRocketAnalytics(writer,guild,'Field fixture');
  try {
    await player(member,guild,user);
    await player(orange,guild,peer);
    await player(longRun,guild,longRouteUser);
    await player(missing,guild,missingUser);
    await player(breaks,guild,breaksUser);
    await player(otherGuild,away,user);
    // A pre-upgrade build recorded the raw position, but its indexed frame retained only speed/boost/flags.
    const old = sample(history,2,8,500,{TeamNum:0,Location:position(-500,-1200),Speed:500,Boost:20});
    const oldLegacy = sample(history,3,8,1500,{TeamNum:0,Position:position(500,1200),Speed:500,Boost:20});
    await archive(member,[old]);
    await legacy(member,oldLegacy);
    await writer.query('UPDATE norm_stats.analytics_archives SET indexed=true WHERE member_id=$1',[member]);
    await writer.query('UPDATE norm_stats.analytics_legacy SET pending_from=NULL WHERE member_id=$1',[member]);
    const frames = Object.fromEntries([old,oldLegacy].map((row,i) => [String(i),{
      seq:row.seq,at:Date.parse(row.record.utc),boost:20,speed:500,flags:[null,null,null,null,null]
    }]));
    await writer.query(`INSERT INTO norm_stats.analytics_minutes(member_id,capture,minute,observations,measured,first_at,last_at)
      VALUES($1,$2,date_trunc('minute',$3::timestamptz),$4,ARRAY[2,40,2,2,1000,2]::float8[], $3,$5)`,
      [member,history,old.record.utc,{frames,events:{}},oldLegacy.record.utc]);

    await migrate('08-field-analytics.sql');
    // An operator can leave the previous Norm executable running while applying the schema.
    await writer.query('UPDATE norm_stats.analytics_archives SET indexed=true WHERE member_id=$1',[member]);
    await writer.query('UPDATE norm_stats.analytics_legacy SET pending_from=NULL WHERE member_id=$1',[member]);
    await migrate('08-field-analytics.sql');
    await drain();
    // Replacing just these observations must preserve the old scoreboard/playstyle values.
    const historical = (await report()).players.find(p => p.id===user);
    assert.equal(historical.styles.all.observedSeconds,2);
    assert.equal(historical.styles.all.boostAverage,20);
    assert.deepEqual([...historical.styles.all.field.occupancy].sort(),
      [[cell(-500,-1200),1],[cell(500,1200),1]].sort(),'Already indexed raw data must gain positions on upgrade');
    assert.deepEqual((await writer.query(
      'SELECT payload FROM norm_stats.records WHERE member_id=$1 AND capture=$2 AND seq=$3',
      [member,history,oldLegacy.seq])).rows[0].payload,oldLegacy.record);
    assert.equal((await writer.query(
      'SELECT gzip=($2::bytea) AS intact FROM norm_stats.telemetry_batches WHERE member_id=$1',
      [member,gzipSync(JSON.stringify(old)+'\n')])).rows[0].intact,true,'Migration must preserve the archived bytes');

    const blueFrame = (seq,sec,x,y) => sample(path,seq,1,sec*1000+200,{TeamNum:0,Location:position(x,y)});
    const blue = [blueFrame(2,0,-300,-3200),blueFrame(4,1,0,-3000),blueFrame(6,2,300,-2800),
      blueFrame(8,7,-200,700),blueFrame(10,8,0,900)];
    const hit = {capture:path,seq:5,record:{kind:'BallHit',utc:time(1,1450),Location:position(700,-3200)}};
    const pad = {capture:path,seq:9,record:{kind:'BoostPickup',utc:time(1,7450),Location:position(500,1200)}};
    await archive(member,[...blue,
      sample(path,1,1,10,{TeamNum:0,Location:position(-2200,2000)}),hit,pad,
      sample(path,11,1,9200,{TeamNum:0,Location:position(200,1100)},{bReplay:true}),
      sample(path,12,1,10200,{TeamNum:0,Location:position(200,1100),bDemolished:true}),
      sample(path,13,1,11200,{TeamNum:0,Location:position(200,1100)},{bHasWinner:true}),
      sample(path,14,1,12200,{TeamNum:0,Location:position(200,1100),bHasCar:false}),
      sample(path,15,1,13200,{TeamNum:0,Speed:1}),
      {capture:path,seq:16,record:{kind:'BallHit',utc:time(1,35000),Location:position(700,-3200)}},
      {capture:path,seq:17,record:{kind:'end',utc:time(1,36000),reason:'disconnected',partial:true}}
    ]);
    // Replays between source protocols and a second archive ID must not increase occupancy.
    await archive(member,[...blue,hit,pad]);
    for(const entry of [...blue,hit,pad]) await legacy(member,entry);
    for (const age of [30,90]) await legacy(member,sample(randomUUID(),1,age,500,{TeamNum:0,Location:position(0,0)}));
    await archive(orange,blue.map(({seq,record}) => sample(otherPath,seq,1,Date.parse(record.utc)-Date.parse(time(1,0)),{
      TeamNum:1,Position:position(-record.self.Location.X,-record.self.Location.Y)
    })));
    await archive(otherGuild,[sample(randomUUID(),1,1,0,{TeamNum:0,Position:position(3500,4500)})]);
    const longCapture = randomUUID();
    await archive(longRun,Array.from({length:145},(_,sec) => sample(longCapture,1+sec,1,sec*1000,
      {TeamNum:0,Position:position(sec*10-800,0)})));
    const bad = (seq,self,game) => sample(randomUUID(),seq,1,500,self,game);
    await archive(missing,[
      bad(1,{Location:position(0,0)},{}), bad(1,{TeamNum:0},{}),
      bad(1,{TeamNum:0,Location:position(100000,0)},{}),
      bad(1,{TeamNum:0,Location:position(0,0)},{Arena:'HoopsStadium_P'}),
      bad(1,{TeamNum:0,Location:position(0,0)},{Arena:undefined,PlaylistId:undefined})
    ]);
    // Each pair is adjacent in wall-clock time, but the player cannot have travelled continuously
    // between the two observations. These fixtures must never produce an example rotation path.
    const replayCapture=randomUUID(),swapCapture=randomUUID(),resetCapture=randomUUID(),arenaCapture=randomUUID();
    const trace = (capture,seq,ms,x,team=0,game={}) =>
      sample(capture,seq,1,ms,{TeamNum:team,Location:position(x,0)},game);
    await archive(breaks,[
      trace(replayCapture,1,200,0), trace(replayCapture,2,700,100,0,{bReplay:true}), trace(replayCapture,3,1200,200),
      trace(swapCapture,1,2200,0), trace(swapCapture,2,3200,0,1),
      trace(resetCapture,1,4200,-3000), trace(resetCapture,2,5200,3000),
      trace(arenaCapture,1,6200,0), trace(arenaCapture,2,7200,100,0,{Arena:'EuroStadium_P'}),
      trace(randomUUID(),1,8200,0), trace(randomUUID(),1,9200,50),
    ]);
    await drain();
    const indexed = await report();
    assert.equal(indexed.indexing,false);
    assert.equal(indexed.playerCount,5);
    const me = indexed.players.find(p => p.id===user);
    const teammate = indexed.players.find(p => p.id===peer);
    assert.ok(me && teammate);
    const field = me.styles.week.field;
    assert.equal(field.columns,12);
    assert.equal(field.rows,15);
    assert.deepEqual([field,me.styles.month.field,me.styles.quarter.field,me.styles.all.field].map(f => count(f.occupancy)),
      [5,7,8,9], 'Only observed seconds in each UTC window may contribute, including the partial game');
    assert.deepEqual(field.occupancy,teammate.styles.week.field.occupancy,'Mirrored orange and blue positions must align');
    const expected = new Map();
    for (const {record} of blue) {
      const key=cell(record.self.Location.X,record.self.Location.Y);
      expected.set(key,(expected.get(key) ?? 0)+1);
    }
    assert.deepEqual(new Map(field.occupancy),expected,'Both rotated axes and rate-independent occupancy');
    assert.equal(bin(field.touches,cell(700,-3200)),1);
    assert.equal(count(field.touches),1,'Ignore overlapping touches and touches that lack nearby team/arena context');
    assert.equal(bin(field.pickups,cell(500,1200)),1);
    assert.deepEqual(field.routes.map(route=>route.points.length).sort(),[2,3],'Never connect the gap in the partial capture');
    assert.deepEqual(field.routes.map(route=>route.points),teammate.styles.week.field.routes.map(route=>route.points));
    for (const route of field.routes) {
      assert.equal(route.points[0][0],0);
      for (let n=0;n<route.points.length;n++){
        const [elapsed,x,y]=route.points[n];
        assert.ok(x>=0 && x<=1 && y>=0 && y<=1,'Only normalized coordinates can leave the host');
        if (n) assert.equal(elapsed-route.points[n-1][0],1000);
      }
    }
    const longField=indexed.players.find(p=>p.id===longRouteUser).styles.week.field;
    assert.equal(count(longField.occupancy),145,'Route display bounds must never truncate the heatmap');
    assert.ok(longField.routes.length>0 && longField.routes.length<=3);
    assert.ok(longField.routes.every(route=>route.points.length>=2 && route.points.length<=60));
    const empty=indexed.players.find(p=>p.id===missingUser).styles.all.field;
    assert.equal(count(empty.occupancy),0);
    assert.deepEqual(empty.routes,[]);
    assert.deepEqual(indexed.players.find(p=>p.id===breaksUser).styles.week.field.routes,[],
      'Route examples must break at replay, side swap, teleport, arena change and separate recordings');
    assert.equal((await buildRocketAnalytics(writer,away)).players[0].styles.all.field.occupancy[0][0],cell(3500,4500));
    assert.equal(await indexAnalyticsPage(writer),false,'Completed migration should leave no indexing loop');
    await migrate('08-field-analytics.sql');
    assert.equal(await indexAnalyticsPage(writer),false,'Replaying the migration must not reset a completed backfill');
    assert.ok(analyticsPages(indexed).every(page => Buffer.byteLength(JSON.stringify(page)) < 950000));
    const timed = randomUUID(), timedUser = '150000000000000008', timedCapture = randomUUID();
    await player(timed,away,timedUser);
    const car = {TeamNum:0,Location:position(0,0),Boost:80};
    const contact = (seq,ms) => ({capture:timedCapture,seq,record:{
      kind:'BallHit',utc:time(0,ms),Location:position(0,0,400)
    }});
    await archive(timed,[
      sample(timedCapture,1,7,86399500,car), // Immediately before this week's UTC window.
      sample(timedCapture,2,0,10000,car),sample(timedCapture,3,0,11000,car),contact(4,11000),
      sample(timedCapture,5,0,22000,car),sample(timedCapture,6,0,23000,car),contact(7,23000),
      sample(timedCapture,8,0,60000,car),sample(timedCapture,9,-1,1000,car)
    ]);
    await drain();
    const atSnapshot = await buildRocketAnalytics(writer,away,'Fixture',time(0,20000));
    const stats = atSnapshot.players.find(p=>p.id===timedUser).styles;
    assert.equal(stats.all.observedSeconds,3);
    assert.equal(stats.week.observedSeconds,2);
    assert.equal(stats.week.contactHeightSamples,1);
    assert.equal(stats.week.to,time(0,11000));
    assert.equal(count(stats.week.field.occupancy),2);
    assert.equal(count(stats.week.field.touches),1);
    assert.deepEqual(stats.week.field.routes.map(r => r.points.length),[2]);
    const tripsMember=randomUUID(), tripsUser='150000000000000009', tripsCapture=randomUUID();
    await player(tripsMember,away,tripsUser);
    const trip=(capture,age,offset,ys,team=0)=>ys.map((y,i)=>sample(capture,offset+i,age,(offset+i)*1000,
      {TeamNum:team,Position:position(0,team===1 ? -y : y)}));
    const up=[-2200,-2200,0,0,2200,2200], back=[...up].reverse();
    // Day nine exercises the old stored route shape. The newer trip includes one-frame boundary jitter.
    const historicTrip=randomUUID();
    await archive(tripsMember,trip(historicTrip,9,1,up));
    const today=[...trip(tripsCapture,1,1,[-2200,-2200,0,-2200,-2200,0,0,2200,2200],1),
      ...trip(tripsCapture,1,15,back,1),...trip(tripsCapture,1,25,back,1)];
    await archive(tripsMember,today);
    await archive(tripsMember,today);
    await archive(tripsMember,trip(randomUUID(),2,1,up));
    await archive(tripsMember,trip(randomUUID(),2,10,[-2200,-2200,0,0]));
    await archive(tripsMember,trip(randomUUID(),2,14,[2200,2200]));
    await drain();
    await writer.query(`UPDATE norm_stats.analytics_minutes SET field_routes=(
      SELECT jsonb_agg(value-'zoneTrail') FROM jsonb_array_elements(field_routes))
      WHERE member_id=$1 AND capture=$2`,[tripsMember,historicTrip]);
    const tripStats=(await buildRocketAnalytics(writer,away)).players.find(p=>p.id===tripsUser).styles;
    assert.deepEqual(tripStats.week.field.travel,{sequences:4,patterns:[
      {zones:[1,4,7],passes:2,recordings:2},{zones:[7,4,1],passes:2,recordings:1}]});
    assert.deepEqual(tripStats.month.field.travel,{sequences:5,patterns:[
      {zones:[1,4,7],passes:3,recordings:3},{zones:[7,4,1],passes:2,recordings:1}]});
    assert.deepEqual(stats.week.field.travel,{sequences:0,patterns:[]});
    assert.ok(tripStats.all.field.routes.every(r=>!Object.hasOwn(r,'zoneTrail')));
    const padsMember=randomUUID(), padsUser='150000000000000010', padsGame=randomUUID(), liveCapture=randomUUID();
    const zeroMember=randomUUID(), zeroUser='150000000000000011';
    await player(padsMember,away,padsUser);
    await player(zeroMember,away,zeroUser);
    const pads=(memberId,game,age,arena,pickups,locations)=>writer.query(
      `INSERT INTO norm_stats.replay_summaries(member_id,capture,game_key,started_at,scoreboard,context)
       VALUES ($1,$2,$3,$4,'{}',$5)`,[memberId,randomUUID(),game,time(age,0),{boostPads:{arena,pickups,pads:locations}}]);
    const bluePad={capture:liveCapture,seq:5,record:{kind:'BoostPickup',utc:time(2,550),Location:position(100,-3000)}};
    await archive(padsMember,[sample(liveCapture,4,2,500,{TeamNum:0}),bluePad]);
    await legacy(padsMember,{capture:liveCapture,seq:0,record:{kind:'start',utc:time(2,0),version:1,
      session:liveCapture,gameKey:padsGame}});
    await pads(padsMember,padsGame,2,'Stadium_P',5,[[1,-100,3000,2],[0,100,-3000,1]]);
    await pads(padsMember,padsGame,2,'Stadium_P',4,[[1,-100,3000,1]]);
    const livePreferred=randomUUID(), secondGame=randomUUID();
    await writer.query(`INSERT INTO norm_stats.capture_summaries(member_id,capture,game_key,seq,finished)
      VALUES ($1,$2,$3,-1,false)`,[padsMember,livePreferred,secondGame]);
    await archive(padsMember,[
      sample(livePreferred,1,1,10500,{TeamNum:0}),sample(livePreferred,3,1,11500,{TeamNum:0}),
      ...[2,4].map((seq,i)=>({capture:livePreferred,seq,record:{kind:'BoostPickup',utc:time(1,10510+i*1000),
        Location:position(-200,3000)}}))]);
    await pads(padsMember,secondGame,1,'Stadium_P',3,[[0,0,0,1]]);
    await pads(padsMember,null,7,'HoopsStadium_P',3,[[0,50,30,3]]);
    await pads(padsMember,null,-1,'Stadium_P',10,[[0,0,0,10]]);
    await pads(zeroMember,null,2,'Stadium_P',0,[]);
    await drain();
    const padsSnapshot=await buildRocketAnalytics(writer,away);
    const padStats=padsSnapshot.players.find(p=>p.id===padsUser).styles;
    assert.deepEqual(padStats.week.field.pickups,[[cell(100,-3000),3],[cell(-200,3000),2]]);
    assert.deepEqual(padStats.week.field.boostPickups,{observed:8,liveMapped:2,replayMapped:3,replayGames:2});
    assert.deepEqual(padStats.all.field.boostPickups,{observed:11,liveMapped:2,replayMapped:3,replayGames:3});
    const zeroField=padsSnapshot.players.find(p=>p.id===zeroUser).styles.week.field;
    assert.deepEqual(zeroField.boostPickups,{observed:0,liveMapped:0,replayMapped:0,replayGames:1});
    assert.deepEqual(zeroField.pickups,[]);
    // Several imports or reconnects can fall in the same minute. UUID order does not indicate recency.
    for (let i=1;i<=4;i++) {
      const capture='80000000-0000-4000-8000-00000000000'+i;
      await archive(zeroMember,[sample(capture,0,2,i*10000,car),sample(capture,1,2,i*10000+1000,car)]);
    }
    await drain();
    const sharedMinute=(await buildRocketAnalytics(writer,away)).players.find(p=>p.id===zeroUser).styles.all.field;
    assert.deepEqual(sharedMinute.routes.map(r=>r.at),[40000,30000,20000].map(ms=>time(2,ms)));
    // Live and replay clocks disagree intentionally. Only an explicit game key can match them.
    const mappedMember=randomUUID(), mappedUser='150000000000000012';
    await player(mappedMember,away,mappedUser);
    const mappedGame=randomUUID(), replayOne=randomUUID(), replayTwo=randomUUID(), live=randomUUID();
    const replayTrack=(capture,ys,ms)=>ys.map((y,i)=>({capture,seq:i,record:{kind:'replayPosition',
      utc:time(2,ms+i*1000),Arena:'Stadium_P',TeamNum:0,segment:0,Location:position(0,y)}}));
    const saveReplayKey=(capture,game)=>writer.query(`INSERT INTO norm_stats.replay_summaries
      (member_id,capture,game_key,started_at,scoreboard,context) VALUES ($1,$2,$3,$4,'{}','{}')`,
      [mappedMember,capture,game,time(2,1000)]);
    await saveReplayKey(replayOne,mappedGame);
    await saveReplayKey(replayTwo,mappedGame);
    await legacy(mappedMember,{capture:live,seq:0,record:{kind:'start',utc:time(2,0),version:1,session:live,gameKey:mappedGame}});
    const unknown=randomUUID(), shortLive=randomUUID(), shortReplay=randomUUID(), secondMapped=randomUUID();
    await writer.query(`INSERT INTO norm_stats.capture_summaries(member_id,capture,game_key,seq,finished)
      VALUES ($1,$2,$3,-1,false)`,[mappedMember,shortLive,secondMapped]);
    await saveReplayKey(shortReplay,secondMapped);
    await archive(mappedMember,[...trip(live,2,1,up),{capture:live,seq:8,record:{kind:'BallHit',utc:time(2,5600),Location:position(0,0)}},
      ...replayTrack(replayOne,[...back,-2200],70000),...replayTrack(replayTwo,up,130000),
      ...trip(unknown,2,200,up),...trip(shortLive,2,400,up),...replayTrack(shortReplay,[0,0],500000)]);
    await drain();
    const fieldSources=(await buildRocketAnalytics(writer,away)).players.find(p=>p.id===mappedUser).styles.week.field;
    assert.deepEqual([fieldSources.liveSeconds,fieldSources.replaySeconds,count(fieldSources.occupancy)],[12,7,19],
      'A matched game contributes only its most complete source while unrelated recordings are kept');
    assert.equal(count(fieldSources.touches),1,'Keep the live-only contact when the replay supplies positions');
    assert.deepEqual(fieldSources.travel,{sequences:3,patterns:[{zones:[1,4,7],passes:2,recordings:2}]});
    assert.deepEqual(fieldSources.routes.map(r=>r.at),[time(2,400000),time(2,200000),time(2,70000)],
      'Recent rotation examples must use the same position sources as the heatmap and skip duplicate uploads');
    console.info('Rocket League field analytics passed populated-schema upgrade, both feed formats, rotation continuity and server isolation.');
  } finally {
    await admin.query('DELETE FROM norm_stats.members WHERE guild_id=ANY($1::text[])',[[guild,away]]);
  }
}
