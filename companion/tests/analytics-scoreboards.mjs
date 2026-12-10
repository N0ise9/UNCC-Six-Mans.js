import assert from 'node:assert/strict';
import {createHash,randomUUID} from 'node:crypto';
import {gzipSync} from 'node:zlib';

// The caller supplies its disposable PostgreSQL fixture. No configured bot database is used.
export async function testAnalyticsScoreboards(pool, buildRocketAnalytics, analyticsPages, readRocketPlaystyle, indexAnalyticsPage) {
  const guild = '120000000000000001', discord = '120000000000000002', empty = '120000000000000003';
  const member = randomUUID(), other = randomUUID(), revoked = randomUUID(), game = randomUUID();
  const day = new Date();
  day.setUTCHours(0, 0, 0, 0);
  const at = (age, ms = 0) => new Date(+day - age * 86400000 + ms).toISOString();
  const who = async (id, server, user, name, link) =>
    pool.query(`INSERT INTO norm_stats.members(id,guild_id,discord_id,player_id,discord_username,link)
      VALUES ($1,$2,$3,$4,$5,$6)`, [id,server,user,'Steam|' + user + '|0',name,link]);
  const summary = async (id, capture, key, time, board, finished, seq=8, finishTime=finished ? time : null) =>
    pool.query(`INSERT INTO norm_stats.capture_summaries(member_id,capture,game_key,sample_at,scoreboard,finished,seq,finished_at)
      VALUES ($1,$2,$3,$4,$5,$6,$7,$8)`, [id,capture,key,time,board,finished,seq,finishTime]);
  const record = async (capture, seq, payload) =>
    pool.query('INSERT INTO norm_stats.records(member_id,capture,seq,payload) VALUES ($1,$2,$3,$4)',
      [member,capture,seq,payload]);
  const start = (capture, key, time) => record(capture, 0,
    {kind:'start',utc:time,version:1,session:capture,gameKey:key});
  const sample = (capture, self, time) => record(capture, 1, {kind:'sample',utc:time,game:{},self});
  const emptyMember = randomUUID();
  try {
    await who(member,guild,discord,'player one',randomUUID());
    await who(emptyMember,guild,empty,'new player',randomUUID());
    await who(other,'120000000000000004',discord,'other guild only',randomUUID());
    await who(revoked,guild,'120000000000000005','revoked player',null);
    await summary(other,randomUUID(),null,at(1),{Goals:99},true);
    await summary(revoked,randomUUID(),null,at(1),{Goals:100},true);

    // The game key is stored only in the legacy start for this capture. Its latest scoreboard is
    // archived in v2. A separate reconnect contributed the finish and an older scoreboard.
    const mixed = randomUUID(), reconnect = randomUUID();
    await start(mixed,game,at(1));
    await sample(mixed,{Goals:1,Shots:2},at(1,1));
    await summary(member,mixed,null,at(1,10),{Goals:4,Shots:8,Saves:0,Touches:6},false);
    await start(reconnect,game,at(1,2));
    await sample(reconnect,{Goals:2,Shots:3},at(1,3));
    await record(reconnect,2,{kind:'end',utc:at(1,11),partial:false,reason:'match-ended'});
    // Watching and seeking the game later can send partial captures of an older scoreboard.
    await summary(member,randomUUID(),game,at(1,1200000),{Goals:0,Shots:1,Score:2},false);
    // Independent recordings with sparse scoreboards, including a genuine observed zero.
    await summary(member,randomUUID(),null,at(6),{Shots:1,Saves:2},false);
    await summary(member,randomUUID(),null,at(7),{Goals:0,Assists:1},true);
    await summary(member,randomUUID(),null,at(40),{Goals:2,Shots:3},true);
    await summary(member,randomUUID(),null,at(420),{Goals:1,Shots:2},true);
    await summary(member,randomUUID(),null,at(-1),{Goals:999},true);

    const position = (id,key,age,second,spacing,opponent,back,forward,ball) => pool.query(`
      INSERT INTO norm_stats.player_context_frames(member_id,game_key,second,source,recorded_at,teammate_count,
        opponent_count,teammate_distance,opponent_distance,last_back,furthest_forward,ball_distance)
      VALUES ($1,$2,$3,'replay',$4,1,2,$5,$6,$7,$8,$9)`,
      [id,key,second,at(age,1000*second),spacing,opponent,back,forward,ball]);
    await position(member,game,1,0,1500,0,true,false,100);
    await position(member,game,1,1,500,null,false,false,null);
    await position(member,randomUUID(),8,0,null,1200,null,null,null);
    await position(member,randomUUID(),100,0,100,900,false,true,null);
    await position(member,randomUUID(),-1,0,999999,999999,false,true,999999);
    await position(other,game,1,0,999999,999999,true,false,999999);
    await position(revoked,game,1,0,999999,999999,true,false,999999);

    const snapshot = await buildRocketAnalytics(pool,guild,'Fixture League');
    assert.deepEqual(snapshot.guild,{id:guild,name:'Fixture League'});
    assert.equal(snapshot.playerCount,2);
    assert.deepEqual(snapshot.players.map(player => player.id),[discord,empty]);
    const [player,newPlayer] = snapshot.players;
    assert.equal(player.name,'player one');
    assert.deepEqual(player.context.week,{
      games:1,teammateSpacingSeconds:2,averageTeammateDistanceM:10,opponentDistanceSeconds:1,averageNearestOpponentM:0,
      rotationSeconds:2,lastBackSeconds:1,furthestForwardSeconds:0,ballDistanceSeconds:1,averageBallDistanceM:1,
      teammateBallDistanceSeconds:0,averageNearestTeammateBallM:null,opponentBallDistanceSeconds:0,averageNearestOpponentBallM:null,
    });
    assert.equal(player.context.month.games,2);
    assert.equal(player.context.month.averageNearestOpponentM,6);
    assert.equal(player.context.all.games,3);
    assert.equal(player.context.all.averageTeammateDistanceM,7);
    assert.equal(newPlayer.context,undefined);
    assert.equal(player.windows.week.totals.games,2);
    assert.equal(player.windows.month.totals.games,3);
    assert.equal(player.windows.quarter.totals.games,4);
    assert.deepEqual(player.windows.all.totals,
      {games:5,finished:4,goals:7,shots:14,saves:2,assists:1,touches:6,demos:null,score:null});
    assert.deepEqual(player.windows.all.reported,{goals:4,shots:4,saves:2,assists:1,touches:1,demos:0,score:0});
    assert.deepEqual(player.windows.all.shooting,{games:3,goals:7,shots:13});
    assert.equal(player.recent[0].at,at(1,10));
    assert.equal(player.recent[0].finished,true);
    assert.equal(player.recent[0].saves,0);
    assert.equal(player.recent[1].finished,false);
    assert.equal(player.recent[1].goals,null);
    assert.equal(player.months.reduce((n,month) => n + month.games,0),4);
    assert.deepEqual(player.months.map(m => m.month),player.months.map(m => m.month).sort());
    assert.equal(newPlayer.windows.all.totals.games,0);
    assert.equal(newPlayer.windows.all.totals.goals,null);
    assert.equal(newPlayer.styles.all.observedSeconds,0);
    assert.equal(newPlayer.styles.all.boostAverage,null);
    assert.ok(!JSON.stringify(snapshot).includes('other guild only'));
    assert.ok(!JSON.stringify(snapshot).includes('revoked player'));
    assert.ok(!JSON.stringify(snapshot).includes(mixed));
    const replay = (capture,key,board) => pool.query(
      'INSERT INTO norm_stats.replay_summaries(member_id,capture,game_key,scoreboard,started_at) VALUES ($1,$2,$3,$4,$5)',
      [member,capture,key,board,at(1)]);
    // Join across legacy, reconnect, and live summaries regardless of which held the original key.
    await replay(randomUUID(),game,{Goals:9,Assists:2,Saves:14,Score:100});
    await replay(randomUUID(),game,{Goals:9,Assists:2,Saves:14,Score:100});
    await replay(randomUUID(),null,{Goals:0,Score:400});
    await replay(randomUUID(),null,{TeamNum:0});
    const enriched = (await buildRocketAnalytics(pool,guild)).players[0];
    assert.deepEqual(enriched.windows.all.totals,
      {games:6,finished:4,goals:7,shots:14,saves:2,assists:3,touches:6,demos:null,score:500});
    assert.deepEqual(enriched.windows.all.reported,
      {goals:5,shots:4,saves:2,assists:2,touches:1,demos:0,score:2});
    assert.equal(enriched.recent.filter(g=>g.source==='both').length,1);
    assert.equal(enriched.recent.find(g=>g.source==='replay').shots,null);
    // A partial scoreboard can credit more goals than shots. Preserve both counters
    // while keeping the unusable pair out of shooting comparisons and projections.
    await summary(member,randomUUID(),null,at(1),{Goals:3,Shots:1},false);
    const partial = (await buildRocketAnalytics(pool,guild)).players[0].windows.all;
    assert.equal(partial.totals.goals,enriched.windows.all.totals.goals+3);
    assert.equal(partial.totals.shots,enriched.windows.all.totals.shots+1);
    assert.deepEqual(partial.shooting,enriched.windows.all.shooting);
    // A scoreboard, a live match, and multiple imports of its replay describe one player's game.
    // Some decoders had enough evidence for only a subset of the moves, including measured zeroes.
    const mechanics = (id, key, time, counts) => pool.query(
      "INSERT INTO norm_stats.replay_summaries(member_id,capture,game_key,started_at,scoreboard,context) VALUES ($1,$2,$3,$4,'{}',$5)",
      [id,randomUUID(),key,time,{mechanics:counts}]);
    await mechanics(member,game,at(1,10),{AirDribble:2,OwnGoal:0});
    await mechanics(member,game,at(1,20),{AirDribble:3,Whiff:1,Flick:0});
    await mechanics(member,null,at(8),{Whiff:0,DoubleTouch:1});
    await mechanics(member,null,at(-1),{AirDribble:100});
    await mechanics(other,null,at(1),{OwnGoal:99});
    await mechanics(revoked,null,at(1),{OwnGoal:99});
    const [withMechanics,unmeasured] = (await buildRocketAnalytics(pool,guild)).players;
    assert.deepEqual(withMechanics.mechanics.week,{
      AirDribble:{count:3,games:1},OwnGoal:{count:0,games:1},Whiff:{count:1,games:1}});
    assert.deepEqual(withMechanics.mechanics.all,{...withMechanics.mechanics.week,
      Whiff:{count:1,games:2},DoubleTouch:{count:1,games:1}});
    assert.deepEqual(withMechanics.mechanics.month,withMechanics.mechanics.all);
    assert.equal(unmeasured.mechanics,undefined);
    assert.deepEqual(withMechanics.windows.all,partial);
    const conversation = await readRocketPlaystyle(pool,guild,discord);
    assert.deepEqual(conversation.positioning,{last30Days:player.context.month,lifetime:player.context.all});
    assert.deepEqual((await readRocketPlaystyle(pool,guild,'120000000000000005')).positioning,
      {last30Days:null,lifetime:null});
    assert.deepEqual(conversation.lifetimeReplayMechanics,{
      AirDribble:{count:3,measuredGames:1,perGame:3},DoubleTouch:{count:1,measuredGames:1,perGame:1},
      Whiff:{count:1,measuredGames:2,perGame:0.5},OwnGoal:{count:0,measuredGames:1,perGame:0}});
    assert.deepEqual((await readRocketPlaystyle(pool,guild,empty)).lifetimeReplayMechanics,{});
    await mechanics(member,null,at(1),{Flick:0,HalfFlip:0});
    await mechanics(member,null,at(1),{Flick:2});
    assert.deepEqual((await readRocketPlaystyle(pool,guild,discord)).lifetimeReplayMechanics.Flick,
      {count:2,measuredGames:2,perGame:1});
    const unknown = await buildRocketAnalytics(pool,'120000000000000000');
    assert.equal(unknown.playerCount,0);
    assert.deepEqual(unknown.players,[]);
    assert.deepEqual(analyticsPages(unknown),[unknown]);
    // Exercise the historical snapshot cutoff on a single mixed game. The later capture
    // holds the shared game key, while the earlier legacy upload supplies the visible score.
    const cutoffGame=randomUUID(), cutoffCapture=randomUUID(), laterCapture=randomUUID();
    const futureReplay=randomUUID(), earlierReplay=randomUUID();
    await record(cutoffCapture,1,{kind:'sample',utc:at(630,1000),game:{},self:{Goals:1}});
    await record(cutoffCapture,2,{kind:'sample',utc:at(630,3000),game:{},self:{Goals:2}});
    await record(cutoffCapture,3,{kind:'end',utc:at(630,3200),partial:false,reason:'match-ended'});
    await summary(member,cutoffCapture,cutoffGame,at(630,3400),{Goals:3},false);
    await summary(member,laterCapture,cutoffGame,at(630,3600),{Goals:4},true);
    const datedReplay=(capture,time,board,blue)=>pool.query(`INSERT INTO norm_stats.replay_summaries
      (member_id,capture,game_key,started_at,scoreboard,context) VALUES ($1,$2,$3,$4,$5,$6)`,
      [member,capture,cutoffGame,time,board,{blue}]);
    await datedReplay(earlierReplay,at(630,500),{Shots:3,Assists:0},1);
    await datedReplay(futureReplay,at(630,3800),{Shots:10,Saves:5},2);
    const historicalSnapshot=async ms=>(await buildRocketAnalytics(pool,guild,'Historical fixture',at(630,ms)))
      .players.find(p=>p.id===discord).recent;
    const [beforeLive]=await historicalSnapshot(500);
    assert.equal(beforeLive.source,'replay');
    assert.equal(beforeLive.goals,null);
    const during=await historicalSnapshot(1500);
    assert.equal(during.length,1);
    assert.deepEqual([during[0].source,during[0].goals,during[0].shots,during[0].assists,during[0].saves,
      during[0].replay.blue,during[0].finished],['both',1,3,0,null,1,false]);
    const [after]=await historicalSnapshot(3800);
    assert.deepEqual([after.source,after.goals,after.shots,after.assists,after.saves,after.replay.blue,after.finished],
      ['both',4,10,0,5,2,true]);
    const separate=randomUUID();
    await summary(member,separate,null,at(630,4000),{Goals:8},true,5,at(630,8000));
    assert.equal((await historicalSnapshot(7000))[0].finished,false,'A valid earlier scoreboard cannot confirm a future finish');
    assert.equal((await historicalSnapshot(8000))[0].finished,true,'The actual end is inclusive');
    // The previous executable stored the finish flag while its raw batch was waiting to be indexed.
    const handoff=randomUUID(), exact=at(630,10000).replace('.000Z','.000456Z');
    await summary(member,handoff,null,at(630,9000),{Goals:9},true,7,null);
    const archivedEnd={capture:handoff,seq:8,record:{kind:'end',utc:exact,partial:false,reason:'match-ended'}};
    const archive=gzipSync(JSON.stringify(archivedEnd)+'\n');
    await pool.query(`INSERT INTO norm_stats.telemetry_batches(member_id,id,record_count,source_hash,gzip)
      VALUES($1,$2,1,$3,$4)`,[member,randomUUID(),createHash('sha256').update(archive).digest(),archive]);
    assert.equal((await historicalSnapshot(10000))[0].finished,false,'An unindexed old-host end cannot finish a snapshot early');
    while (await indexAnalyticsPage(pool)) { /* drain the fixture archive */ }
    assert.equal((await historicalSnapshot(10000))[0].finished,false,'Preserve submillisecond finish time on archive recovery');
    assert.equal((await historicalSnapshot(10001))[0].finished,true,'Old-host finish recovered from its validated archive');
    assert.ok((await pool.query('SELECT finished_at=$3::timestamptz AS precise FROM norm_stats.capture_summaries WHERE member_id=$1 AND capture=$2',
      [member,handoff,exact])).rows[0].precise);
    await pool.query('UPDATE norm_stats.capture_summaries SET finished_at=NULL WHERE member_id=$1 AND capture=$2',[member,handoff]);
    assert.equal((await historicalSnapshot(10000))[0].finished,false,'A fully indexed old-host finish uses an upper time bound');
    assert.equal((await historicalSnapshot(10001))[0].finished,true,'An already-indexed old-host finish stays visible after restart');
  } finally {
    await pool.query('DELETE FROM norm_stats.members WHERE id=ANY($1::uuid[])',[[member,other,revoked,emptyMember]]);
  }
}
