import assert from 'node:assert/strict';
import {createHash,randomUUID} from 'node:crypto';
import {gunzipSync,gzipSync} from 'node:zlib';
import {startTestRelay} from '../cloudflare/test-fixture.mjs';
import {captureSyncOutput} from './batch-host.mjs';

// Exercise the same Worker, host poll, writer role and device/browser endpoints as a player.
export async function testAnalyticsHost(RocketStats, database, pool, key, indexAnalyticsPage, buildRocketAnalytics, analyticsPages) {
  const guild = '130000000000000001', away = '130000000000000002';
  const large = '130000000000000008';
  const reviewGuild = '130000000000000009';
  const me = '130000000000000003', peer = '130000000000000004', viewer = '130000000000000005';
  const mf = await startTestRelay(key,{requestLimit:300});
  const origin = (await mf.ready).origin;
  const config = {getGuildConfigResult: () => ({config:{enabled:true,rocketLeagueStats:true}})};
  const host = new RocketStats(config,{database,key,origin},id => id === guild ? 'Home Club' : 'Away Club');
  const json = async (path, body, auth) => fetch(origin + path,{
    method:'POST',headers:{'Content-Type':'application/json',...(auth ? {Authorization:'Bearer '+auth} : {})},
    body:JSON.stringify(body)
  });
  async function pair(server,user,name,player = 'Steam|' + user + '|0') {
    await host.authorize(server,user,player,name);
    const code = (await host.pair(server,user)).split(' ')[1];
    const response = await json('/v1/pair',{code,playerId:player});
    assert.equal(response.status,200);
    return (await response.json()).token;
  }
  async function upload(token, entries, replay = false) {
    const bytes = gzipSync(entries.map(entry => JSON.stringify(entry)).join('\n')+'\n');
    const route = { summary:'/v3/replay-batches/', mechanics:'/v4/replay-batches/', boost:'/v5/replay-batches/',
      walkthrough:'/v11/context-batches/',
      true:'/v2/replay-batches/' }[replay] ?? '/v2/batches/';
    const response = await fetch(origin+route+randomUUID(),{method:'PUT',
      headers:{Authorization:'Bearer '+token,'Content-Type':'application/gzip'},body:bytes});
    assert.equal(response.status,202);
  }
  const day = new Date();
  day.setUTCHours(0,0,0,0);
  const time = (age, ms=0) => new Date(+day - age * 86400000 + ms).toISOString();
  const frame = (capture,seq,age,ms,self,game={}) =>
    ({capture,seq,record:{utc:time(age,ms),kind:'sample',self,game}});
  const hit = (capture,seq,age,ms,speed,z) =>
    ({capture,seq,record:{utc:time(age,ms),kind:'BallHit',Location:{X:0,Y:0,Z:z},PostHitSpeed:speed}});
  async function session(url,server) {
    const landing = new URL(url);
    assert.equal(landing.origin,origin);
    const response = await json('/v2/analytics/session',{ticket:landing.hash.slice(1)});
    assert.equal(response.status,200);
    assert.deepEqual(await response.json(),{guild:server});
    return response.headers.get('set-cookie').split(';')[0];
  }
  async function page(cookie,server,status,headers={}) {
    const response = await fetch(origin+'/v2/analytics/data',{headers:{Cookie:cookie,'X-Analytics-Guild':server,...headers}});
    assert.equal(response.status,status);
    return response.json();
  }
  async function walkthrough(cookie,server,item,extra={}) {
    return fetch(origin+'/v2/analytics/walkthrough',{headers:{Cookie:cookie,'X-Analytics-Guild':server,
      'X-Walkthrough-Item':item,...extra}});
  }
  async function readWalkthrough(cookie,server,item) {
    assert.equal((await walkthrough(cookie,server,item)).status,202);
    await captureSyncOutput(()=>host.syncOnce());
    const response=await walkthrough(cookie,server,item);
    assert.equal(response.status,200);
    const first=await response.json(), chunks=[Buffer.from(first.data,'base64')];
    assert.equal(first.part,0);
    for (let i=1;i<first.parts;i++) {
      const next=await walkthrough(cookie,server,item,{'X-Analytics-Part':String(i),'X-Analytics-Request':first.request});
      assert.equal(next.status,200);
      const part=await next.json();
      assert.deepEqual([part.request,part.part,part.parts],[first.request,i,first.parts]);
      chunks.push(Buffer.from(part.data,'base64'));
    }
    return JSON.parse(gunzipSync(Buffer.concat(chunks)).toString('utf8'));
  }
  try {
    const ownerToken = await pair(guild,me,'striker'), peerToken = await pair(guild,peer,'keeper');
    const awayToken = await pair(away,me,'outside club');
    const replayCapture = randomUUID();
    const replay = [0,1,2,3].map(second => ({capture:replayCapture,seq:second,record:{
      kind:'replayPosition',utc:time(1,second*1000+200),TeamNum:0,Arena:'Stadium_P',segment:second<2 ? 0 : 1,
      Location:{X:second*100,Y:1000,Z:12},BallLocation:{X:second*100,Y:800,Z:300}
    }}));
    await upload(peerToken,replay,true);
    await upload(peerToken,replay,true);
    const oldHostPage = await json('/v2/admin/pull',{},key);
    assert.equal(oldHostPage.status,200);
    assert.deepEqual((await oldHostPage.json()).items,[],'Older hosts must leave replay-only uploads pending');
    const latest = randomUUID(), older = randomUUID(), legacy = randomUUID();
    const first = frame(latest,1,1,10,{Boost:10,Speed:100,bOnGround:true,Goals:1,Shots:3});
    const lastInSecond = frame(latest,2,1,900,{Boost:40,Speed:200,bOnGround:false,bSupersonic:true,Goals:2,Shots:3});
    const next = frame(latest,3,1,1100,{Boost:0,Speed:400,bBoosting:false,Goals:2,Shots:3});
    const contact = hit(latest,4,1,1200,1000,450);
    await upload(ownerToken,[first,lastInSecond,next,contact]);
    await upload(ownerToken,[lastInSecond,next,contact,
      frame(latest,5,1,1900,{Boost:95,Speed:999,Goals:2,Shots:3},{bReplay:true}),
      frame(latest,6,1,2200,{Boost:93,bDemolished:true,Goals:2,Shots:3}),
      frame(latest,7,1,3300,{Boost:99,bHasCar:false,Goals:2,Shots:3}),
      frame(latest,8,1,4400,{Boost:95,Speed:999,Goals:2,Shots:3},{bHasWinner:true})]);
    await upload(ownerToken,[frame(older,1,7,10,{Boost:80,Speed:600,bBoosting:true,Goals:1,Shots:2}),
      hit(older,2,7,500,1200,200)]);
    await upload(peerToken,[frame(randomUUID(),1,1,10,{Boost:75,Speed:200,Goals:0,Saves:3,Shots:1})]);
    await upload(awayToken,[frame(randomUUID(),1,1,10,{Goals:22,Shots:22})]);
    await captureSyncOutput(() => host.syncOnce());
    const member = (await pool.query('SELECT id FROM norm_stats.members WHERE guild_id=$1 AND discord_id=$2',
      [guild,me])).rows[0].id;
    // The older client could already have committed overlapping events and samples before upgrading.
    for (const entry of [first,lastInSecond,contact,frame(legacy,1,90,20,{Boost:100,Speed:800,Goals:3,Shots:5})]) {
      await pool.query('INSERT INTO norm_stats.records(member_id,capture,seq,payload) VALUES ($1,$2,$3,$4)',
        [member,entry.capture,entry.seq,entry.record]);
    }
    let indexedPages = 0;
    while (await indexAnalyticsPage(pool)) assert.ok(++indexedPages < 100,'Fixture index backlog did not drain');
    const opened = await json('/v2/analytics/open',{},ownerToken);
    assert.equal(opened.status,200);
    const device = await session((await opened.json()).url,guild);
    // Discord viewers can compare other players in their server before pairing their own device.
    const discord = await session(await host.openAnalytics(guild,viewer),guild);
    await page(discord,away,401);
    await page(device,guild,202);
    await captureSyncOutput(() => host.syncOnce());
    const {snapshot,viewer:deviceViewer} = await page(device,guild,200);
    const otherView = await page(discord,guild,200);
    assert.equal(deviceViewer,me);
    assert.equal(otherView.viewer,viewer);
    assert.deepEqual(otherView.snapshot,snapshot);
    assert.equal(snapshot.indexing,false);
    assert.equal(snapshot.guild.name,'Home Club');
    assert.equal(snapshot.playerCount,2);
    assert.deepEqual(snapshot.players.map(p => p.name).sort(),['keeper','striker']);
    assert.equal((await walkthrough(discord,away,'catalog/')).status,401);
    const catalog=await readWalkthrough(discord,guild,'catalog/');
    const recording=catalog.matches.find(m=>m.recorder==='keeper' && m.source==='replay');
    assert.ok(recording,'A viewer without a paired device can browse a peer’s indexed match');
    assert.ok(catalog.matches.every(m=>m.recorder!=='outside club'));
    const detail=await readWalkthrough(discord,guild,'game/'+recording.id);
    const actor=detail.players.find(p=>p.linked && p.name==='keeper');
    assert.ok(actor,'The projection labels the linked recorder with their Discord name');
    assert.ok(detail.frames.some(f=>f.cars.some(c=>c.id===actor.id && c.p[0]===200 && c.p[2]===12) && f.ball?.[2]===300),
      'The host returns measured car and ball coordinates through the authenticated browser session');
    assert.ok(detail.frames.some(f=>f.cut),'Segment discontinuities reach the playback client');
    const striker = snapshot.players.find(p => p.id === me), keeper = snapshot.players.find(p => p.id === peer);
    assert.equal(keeper.windows.week.totals.saves,3);
    assert.equal(keeper.windows.week.totals.games,1,'Importing replay positions must not create a second game');
    assert.equal(keeper.styles.week.observedSeconds,1);
    assert.equal(keeper.styles.week.recordings,1,'Replay-only tracking must not pad live style coverage');
    const importedField = keeper.styles.week.field;
    assert.deepEqual([importedField.liveSeconds,importedField.replaySeconds],[0,4]);
    assert.equal(importedField.occupancy.reduce((n,row)=>n+row[1],0),4);
    assert.deepEqual(importedField.routes.map(route=>[route.source,route.points.length]),[['replay',2],['replay',2]]);
    assert.equal((await pool.query('SELECT count(*)::int AS n FROM norm_stats.capture_summaries WHERE capture=$1',
      [replayCapture])).rows[0].n,0);
    assert.deepEqual(striker.windows.all.shooting,{games:3,goals:6,shots:10});
    const {week,month,quarter,all} = striker.styles;
    assert.deepEqual([week.observedSeconds,month.observedSeconds,quarter.observedSeconds,all.observedSeconds],[2,3,3,4]);
    assert.deepEqual([week.boostAverage,month.boostAverage,all.boostAverage],[20,40,55]);
    assert.equal(week.lowBoostPercent,50);
    assert.deepEqual(week.boostBands,[1,1,0,0]);
    assert.deepEqual(all.boostBands,[1,1,0,2]);
    assert.equal(all.speedAverage,500);
    assert.equal(week.flagSamples.ground,1);
    assert.equal(week.groundPercent,0);
    // False and absent are distinct, including on older indexed observations.
    assert.deepEqual(week.flagTrueSeconds,{boosting:0,ground:0,wall:0,powerslide:0,supersonic:1});
    assert.equal(week.flagSamples.supersonic,1);
    assert.equal(week.flagSamples.boosting,1);
    assert.equal(week.flagSamples.wall,0);
    assert.equal(week.lowBoostSeconds,1);
    assert.equal(week.highContactCount,1);
    assert.equal(week.supersonicPercent,100);
    assert.equal(week.boostingPercent,0);
    assert.equal(all.boostingPercent,50);
    assert.equal(week.contacts,1);
    assert.equal(all.events.BallHit,2);
    assert.equal(all.contactSpeedAverage,1100);
    assert.equal(all.highContactPercent,50);
    // A previously uploaded position track gains its scoreboard when the original replay is re-read.
    // The host acknowledges retried uploads, but exposes the game and its measured values only once.
    const matchKey = randomUUID(), anotherLive = randomUUID();
    const replayBoard = {capture:replayCapture,seq:2147483647,record:{
      kind:'replaySummary',utc:time(1),gameKey:matchKey,self:{Score:543,Goals:2,Shots:4,Assists:0,Saves:1},
      Arena:'Stadium_P',durationMs:340000,BlueCount:2,OrangeCount:2
    }};
    const mechanicRecord = {capture:replayCapture,seq:2147483646,record:{
      kind:'replayMechanics',utc:time(1),gameKey:matchKey,counts:{AirDribble:2,OwnGoal:0}
    }};
    await upload(peerToken,[mechanicRecord],'mechanics');
    const scoresOnly = await json('/v2/admin/pull',{replayPositions:true,replaySummaries:true},key);
    assert.deepEqual((await scoresOnly.json()).items,[]);
    await captureSyncOutput(() => host.syncOnce());
    const early = (await buildRocketAnalytics(pool,guild)).players.find(player=>player.id===peer);
    assert.equal(early.windows.week.totals.games,1,'A mechanics upload alone must not manufacture a scoreboard');
    const boost = {capture:replayCapture,seq:2147483645,record:{kind:'replayBoost',utc:time(1),
      gameKey:matchKey,Arena:'Stadium_P',pickups:8,pads:[[0,-3072,0,5],[0,3072,0,2]]}};
    await upload(peerToken,[boost],'boost');
    const oldHost = await json('/v2/admin/pull',{replayPositions:true,replaySummaries:true,replayMechanics:true},key);
    assert.deepEqual((await oldHost.json()).items,[]);
    await captureSyncOutput(() => host.syncOnce());
    await upload(peerToken,[replayBoard],'summary');
    await upload(peerToken,[replayBoard],'summary');
    const positionsOnlyHost = await json('/v2/admin/pull',{replayPositions:true},key);
    assert.deepEqual((await positionsOnlyHost.json()).items,[],'An older replay host must leave scoreboards queued');
    await captureSyncOutput(() => host.syncOnce());
    const getKeeper = async () => (await buildRocketAnalytics(pool,guild)).players.find(player=>player.id===peer);
    const recovered = await getKeeper();
    assert.equal(recovered.windows.week.totals.games,2);
    assert.equal(recovered.windows.week.totals.finished,0);
    assert.deepEqual(recovered.windows.week.totals,{games:2,finished:0,score:543,goals:2,shots:5,assists:0,saves:4,touches:null,demos:null});
    assert.equal(recovered.recent.find(game=>game.source==='replay').at,time(1));
    assert.deepEqual(recovered.recent.find(game=>game.source==='replay').replay,
      {arena:'Stadium_P',durationMs:340000,blue:2,orange:2});
    await upload(peerToken,[{...mechanicRecord,record:{...mechanicRecord.record,counts:{Whiff:1}}}],'mechanics');
    await captureSyncOutput(() => host.syncOnce());
    const stored = await pool.query('SELECT scoreboard,context FROM norm_stats.replay_summaries WHERE capture=$1',[replayCapture]);
    assert.deepEqual(stored.rows.map(row=>row.context.mechanics),[{AirDribble:2,OwnGoal:0,Whiff:1}]);
    assert.equal(stored.rows[0].scoreboard.Goals,2);
    assert.deepEqual(stored.rows[0].context.boostPads,{arena:'Stadium_P',pads:boost.record.pads,pickups:8});
    assert.deepEqual((await host.playstyle(guild,peer)).lifetimeReplayBoostPickups,{measuredGames:1,observedPickups:8});
    assert.match(await host.stats(guild,peer),/Saved replays supplied the scoreboard for 1 of these games/);
    // A late-arriving live capture wins even when its measured counter is zero. Replay fills missing fields.
    await upload(peerToken,[{capture:anotherLive,seq:0,record:{kind:'start',utc:time(1),version:1,session:anotherLive,gameKey:matchKey}},
      frame(anotherLive,1,1,300,{Goals:0,Touches:7}),{capture:anotherLive,seq:2,record:{kind:'end',utc:time(1,500),partial:false,reason:'match-ended'}}]);
    await captureSyncOutput(() => host.syncOnce());
    const merged = await getKeeper();
    assert.deepEqual(merged.windows.week.totals,{games:2,finished:1,score:543,goals:0,shots:5,assists:0,saves:4,touches:7,demos:null});
    assert.equal(merged.recent.find(game=>game.source==='both').finished,true);
    assert.match(await host.stats(guild,peer),/0 goals · 5 shots · 0 assists · 4 saves/);
    const another = await session(await host.openAnalytics(away,me),away);
    await page(another,away,202);
    await captureSyncOutput(() => host.syncOnce());
    assert.deepEqual((await page(another,away,200)).snapshot.players.map(p => p.name),['outside club']);
    assert.equal((await walkthrough(another,away,'game/'+recording.id)).status,202);
    await captureSyncOutput(()=>host.syncOnce());
    assert.equal((await walkthrough(another,away,'game/'+recording.id)).status,404,'Another guild cannot resolve a copied recording ID');

    await host.unlink(guild,me);
    await captureSyncOutput(() => host.syncOnce());
    await page(device,guild,401);
    assert.equal((await json('/v2/analytics/open',{},ownerToken)).status,401);
    await page(discord,guild,202);
    await captureSyncOutput(() => host.syncOnce());
    assert.deepEqual((await page(discord,guild,200)).snapshot.players.map(p => p.name),['keeper']);
    assert.equal((await page(another,away,200)).snapshot.players[0].windows.all.totals.goals,22);

    // One recorder sees both teams. The opposing player has synced to this guild, but uploads no file.
    const reviewer = 'Steam|76561198000000101|0', challenger = 'Epic|' + 'a'.repeat(32) + '|0';
    const unsynced = 'Steam|76561198000000103|0';
    const reviewToken = await pair(reviewGuild,me,'reviewer',reviewer);
    await pair(reviewGuild,peer,'challenger',challenger);
    await host.authorize(reviewGuild,viewer,unsynced,'unsynced observer');
    const cap = randomUUID(), start = Date.now();
    const tag = identity => createHash('sha256')
      .update('norm-walkthrough-player-v1\n'+cap+'\n'+identity).digest('hex');
    const location = (X,Y,Z) => ({X,Y,Z});
    const samples = Array.from({length:8},(_,second)=>({capture:cap,record:{
      kind:'playerContext',source:'replay',second,utc:new Date(start+1000*second).toISOString(),
      self:location(0,-1600,20),selfTeam:0,teamSize:2,opponentSize:1,
      teammates:[{...location(1400,-2300,20),slot:1,walkthroughTag:tag(unsynced)}],
      opponents:[{...location(220,1300,22),slot:0,walkthroughTag:tag(challenger)}],
      ball:location(0,900+200*second,90)
    }}));
    await upload(reviewToken,samples,'walkthrough');
    await captureSyncOutput(()=>host.syncOnce());
    while (await indexAnalyticsPage(pool)) { /* Drain the isolated test index. */ }
    const loggedIn = await session(await host.openAnalytics(reviewGuild,viewer),reviewGuild);
    const list = await readWalkthrough(loggedIn,reviewGuild,'catalog/');
    assert.equal(list.matches.length,1);
    const watched = await readWalkthrough(loggedIn,reviewGuild,'game/'+list.matches[0].id);
    assert.deepEqual(watched.players.filter(p=>p.linked).map(p=>p.name).sort(),['challenger','reviewer']);
    const opponent = watched.players.find(p=>p.name==='challenger');
    assert.equal(opponent.team,1);
    assert.ok(watched.frames.every(f=>f.cars.some(c=>c.id===opponent.id && c.p[0]===220)));
    const rows = await pool.query('SELECT gzip FROM norm_stats.player_context_evidence WHERE capture=$1',[cap]);
    assert.ok(rows.rowCount>0);
    for (const row of rows.rows) {
      const stored = gunzipSync(row.gzip).toString('utf8');
      assert.ok(!stored.includes(tag(challenger)) && !stored.includes(tag(unsynced)) && !stored.includes(unsynced));
    }
    await host.unlink(reviewGuild,peer);
    await captureSyncOutput(()=>host.syncOnce());
    const withdrawn = await readWalkthrough(loggedIn,reviewGuild,'game/'+list.matches[0].id);
    assert.ok(!withdrawn.players.some(p=>p.name==='challenger'));

    // UTF-8 display names, every recent game and every player must survive the bounded Worker/D1 transport.
    await pool.query(`INSERT INTO norm_stats.members(id,guild_id,discord_id,player_id,discord_username,link)
      SELECT gen_random_uuid(),$1,(140000000000000000+n)::text,'Steam|'||(140000000000000000+n)::text||'|0',
        repeat('🏎',8)||n::text,gen_random_uuid() FROM generate_series(1,310) n`,[large]);
    await pool.query(`INSERT INTO norm_stats.capture_summaries(member_id,capture,sample_at,scoreboard,finished,finished_at)
      SELECT m.id,gen_random_uuid(),now()-(n+1)*interval '5 days',jsonb_build_object('Goals',1,'Shots',2,'Saves',2),true,
        now()-(n+1)*interval '5 days'
      FROM norm_stats.members m CROSS JOIN generate_series(0,11) n WHERE guild_id=$1`,[large]);
    const expected = await buildRocketAnalytics(pool,large);
    assert.equal(expected.players.length,310);
    const pages = analyticsPages(expected);
    assert.ok(pages.length>1 && pages.every(p => Buffer.byteLength(JSON.stringify(p))<950000 && p.players.length>0));
    assert.deepEqual(pages.flatMap(p => p.players),expected.players);
    for (const p of pages) {
      assert.equal(p.playerCount,310);
      assert.equal(p.generatedAt,expected.generatedAt);
      assert.deepEqual(p.guild,expected.guild);
    }
    const largeSession = await session(await host.openAnalytics(large,viewer),large);
    await page(largeSession,large,202);
    await captureSyncOutput(() => host.syncOnce());
    const firstPart = await page(largeSession,large,200);
    assert.equal(firstPart.parts,pages.length);
    assert.equal(firstPart.part,0);
    const ids = firstPart.snapshot.players.map(p => p.id);
    for(let n=1;n<firstPart.parts;n++) {
      const nextPart = await page(largeSession,large,200,{'X-Analytics-Part':String(n),'X-Analytics-Request':firstPart.request});
      assert.equal(nextPart.request,firstPart.request);
      assert.equal(nextPart.part,n);
      assert.equal(nextPart.snapshot.playerCount,310);
      ids.push(...nextPart.snapshot.players.map(p => p.id));
    }
    assert.deepEqual(ids,expected.players.map(p => p.id));
    assert.equal(new Set(ids).size,310);
    console.info('Analytics dashboard passed PostgreSQL/Worker end to end, indexed archive and legacy overlap, peer comparisons, UTC windows, unlink isolation, and a complete 310-player multipart roster.');
  } finally {
    await host.dispose();
    await mf.dispose();
    await pool.query('DELETE FROM norm_stats.members WHERE guild_id=ANY($1::text[])',[[guild,away,large,reviewGuild]]);
  }
}
