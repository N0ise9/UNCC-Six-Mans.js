import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { gzipSync, gunzipSync } from 'node:zlib';
import { performance } from 'node:perf_hooks';
import { mock } from 'node:test';
import { startTestRelay } from '../cloudflare/test-fixture.mjs';

const guild = '555555555555555555';
const steamId = '76561198000000011';
const otherGuild = '666666666666666666';
const config = {getGuildConfigResult: () => ({config: {enabled: true, rocketLeagueStats: true}})};
export async function captureSyncOutput(work) {
  const info = mock.method(console, 'info', () => {});
  try {
    await work();
    return info.mock.calls.map(({arguments: args}) => {
      assert.equal(args.length, 1);
      const [header, ...players] = args[0].split('\n');
      const timestamp = / \((\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z)\) \| Data Sync \|$/.exec(header);
      assert.ok(timestamp, 'sync header includes the UTC timestamp and Data Sync label');
      assert.equal(new Date(timestamp[1]).toISOString(), timestamp[1]);
      return [header.slice(0, timestamp.index), ...players.sort()].join('\n');
    }).sort();
  } finally { info.mock.restore(); }
}
function game(seconds, rate, userIndex) {
  const capture = randomUUID(), gameKey = randomUUID();
  const start = Date.UTC(2026,1,1);
  const stamp = ms => new Date(start + ms).toISOString();
  const records = [];
  const add = r => records.push(JSON.stringify({capture, seq:records.length, record:r}));
  add({kind:'start', utc:stamp(0), version:1, session:capture, gameKey});
  let seed = 2026 + userIndex;
  function random() { seed = (Math.imul(1664525, seed) + 1013904223) >>> 0; return seed / 4294967296; }
  for (let i=0; i<seconds*rate; i++) {
    const utc = stamp(1000*i/rate);
    add({kind:'sample',utc,self:{TeamNum:0,Goals:userIndex+1,Shots:7,Boost:Math.floor(random()*101),
      Speed:Math.round(random()*8280)/100,bOnGround:i%3!==0},
      game:{TimeSeconds:seconds-Math.floor(i/rate),ballSpeed:Math.round(random()*21600)/100,ballTeam:i%2}});
    if (i%(rate*10)===0) add({kind:'BallHit',utc,PostHitSpeed:123.4});
  }
  add({kind:'end',utc:stamp(seconds*1000),partial:false,reason:'match-ended'});
  const raw = records.join('\n')+'\n';
  return { count:records.length, bytes:gzipSync(raw), size:Buffer.byteLength(raw) };
}

async function exercise(hostType, database, pool, origin, rates, seconds, key, legacy = false) {
  const guildName = id => id === guild ? 'Home\nServer' : 'Away Server';
  const host = new hostType(config, {database,key,origin}, guildName);
  const post = (path,body,token) => fetch(origin+path,{method:'POST',body:JSON.stringify(body),
    headers:{'content-type':'application/json',...(token ? {Authorization:'Bearer '+token} : {})}});
  const submit = (token,id,body) => fetch(origin+'/v2/batches/'+id,{method:'PUT',body,
    headers:{'content-type':'application/gzip',Authorization:'Bearer '+token}});
  const pending = [];
  const archiveExamples = new Map();
  const users = rates.length;
  let firstBody;
  let raw = 0, zipped = 0, count = 0;
  const started = performance.now();
  try {
    for (let i=0; i<users; i++) {
      const user = String(800000000000000000n+BigInt(i));
      const player = i === 2 ? 'Steam|'+steamId+'|0' : 'Steam|fixture'+i+'|0';
      const server = i % 3 === 2 ? otherGuild : guild;
      const username = i === 1 ? 'second.player' : i === 2 ? 'away_player' : undefined;
      await host.authorize(server,user,player,username);
      if (i === 2) await host.updateSteamName(player, 'Demo Striker');
      const code = (await host.pair(server,user)).split(' ')[1];
      const paired = await post('/v1/pair',{code,playerId:player});
      assert.equal(paired.status,200);
      const {token,protocol} = await paired.json();
      assert.equal(protocol,2);
      const rate = rates[i];
      const id = randomUUID(), batch = game(seconds,rate,i);
      if (i === 0) firstBody = batch.bytes;
      if (!archiveExamples.has(rate)) archiveExamples.set(rate, {id, bytes: batch.bytes});
      assert.ok(batch.bytes.length<1048576 && batch.size<32*1048576);
      assert.equal((await submit(token,id,batch.bytes)).status,202);
      pending.push({token,id,user,server});
      zipped += batch.bytes.length; raw += batch.size; count += batch.count;
    }
    const first = pending[0];
    const invalidId = randomUUID(), invalid = gzipSync(JSON.stringify({capture:randomUUID(),seq:1,
      record:{kind:'sample',utc:new Date().toISOString(),self:{Name:'not permitted'},game:{}}})+'\n');
    assert.equal((await submit(first.token,invalidId,invalid)).status,202);
    assert.equal((await submit(first.token,first.id,firstBody)).status,202);
    assert.equal((await submit(first.token,first.id,invalid)).status,409);
    // No client receives a committed receipt merely for passing the public ingress.
    const receipts = async (token,ids) => (await post('/v2/receipts',{ids},token)).json();
    assert.deepEqual((await receipts(first.token,[first.id])).committed,[]);
    // Fail the network acknowledgement after PostgreSQL commits; redelivery must be idempotent.
    const realFetch = globalThis.fetch;
    try {
      globalThis.fetch = (url, init) => String(url) === origin+'/v2/admin/ack'
        ? Promise.resolve(new Response('', {status:503})) : realFetch(url, init);
      const committed = await captureSyncOutput(() => assert.rejects(host.syncOnce(), /relay is unavailable/));
      assert.ok(committed.length > 0, 'commits are logged even when the relay acknowledgement fails');
    } finally { globalThis.fetch = realFetch; }
    let delivered = 0;
    const redelivery = await captureSyncOutput(async () => { delivered = await host.syncOnce(); });
    assert.deepEqual(redelivery, [], 'redelivered and rejected batches have no new records to log');
    for (let n=0; n<=users+1 && delivered<users+1; n++) {
      await captureSyncOutput(async () => { delivered += await host.syncOnce(); });
    }
    assert.equal(delivered,users+1);
    for (let i=0;i<pending.length;i++) {
      const {token,id,user,server} = pending[i];
      assert.deepEqual((await receipts(token,[id])).committed,[id]);
      const report = await host.stats(server,user);
      assert.match(report,new RegExp('(?:^|\\n)'+(i+1)+' goals'));
      if (i === 2) assert.ok(report.includes(`Steam: Demo Striker (${steamId})`));
    }
    // The same Discord member's synced totals belong to the server they paired with.
    assert.match(await host.stats('777777777777777777', first.user), /No Rocket League stats have synced/);
    const style = await host.playstyle(guild, first.user);
    assert.equal(style.coverage.source, 'recent uploads');
    assert.equal(style.coverage.observedPlaytime, seconds === 300 ? '5 minutes' : '3 seconds');
    assert.equal(style.coverage.startAndFinishedEndSeen, 1);
    assert.equal(style.coverage.firstSampleUtc, '2026-02-01T00:00:00.000Z');
    assert.equal(style.carSnapshots.boostAmountOutOf100.samples, seconds);
    assert.equal(style.contactObservations.postHitBallSpeedKmh.average, 123.4);
    assert.equal(style.recordedPlayerEvents.BallHit, Math.ceil(seconds / 10));
    assert.equal((await host.playstyle('777777777777777777', first.user)).coverage.observedPlaytime, '0 seconds');
    assert.deepEqual((await receipts(first.token,[invalidId])).rejected,[invalidId]);
    assert.equal((await submit(first.token,first.id,firstBody)).status,200);
    assert.equal((await submit(first.token,first.id,invalid)).status,409);
    assert.equal((await submit(first.token,invalidId,invalid)).status,422);
    assert.equal((await submit(first.token,invalidId,firstBody)).status,409);
    const totals = (await pool.query('SELECT count(*) AS n,sum(record_count) AS entries FROM norm_stats.telemetry_batches')).rows[0];
    assert.equal(Number(totals.n),users); assert.equal(Number(totals.entries),count);
    assert.equal((await pool.query(`SELECT count(*)::int AS n FROM norm_stats.capture_summaries
      WHERE finished AND finished_at=$1::timestamptz`,[new Date(Date.UTC(2026,1,1)+seconds*1000)])).rows[0].n,users);
    for (const [rate, example] of archiveExamples) {
      const stored = (await pool.query('SELECT gzip FROM norm_stats.telemetry_batches WHERE id=$1',[example.id])).rows[0];
      assert.ok(gunzipSync(stored.gzip).equals(gunzipSync(example.bytes)),
        `The ${rate} Hz archive should preserve every record and its timestamp.`);
    }
    // Losing the relay receipt after a host commit must not duplicate the archive or totals.
    const member = (await pool.query('SELECT link FROM norm_stats.members WHERE guild_id=$1 AND discord_id=$2',
      [guild,first.user])).rows[0];
    const different = await host.importBatch(member.link,first.id,game(1,60,0).bytes.toString('base64'));
    assert.equal(different,'rejected');
    assert.equal((await submit(pending[3].token,randomUUID(),invalid)).status,202);
    assert.deepEqual(await captureSyncOutput(() => host.syncOnce()), [], 'rejected-only poll');
    // Two batches from one member, a teammate and a second guild must share only the appropriate log blocks.
    const small = [0,0,1,2].map(index => game(1,30,index));
    const clients = [first, first, pending[1], pending[2]];
    for (const [index, client] of clients.entries()) {
      assert.equal((await submit(client.token,randomUUID(),small[index].bytes)).status,202);
    }
    if (legacy) {
      const row = {capture:randomUUID(),seq:0,record:{kind:'BallHit',utc:new Date().toISOString()}};
      assert.equal((await post('/v1/records',{records:[row]},first.token)).status,200);
    }
    const logs = await captureSyncOutput(() => host.syncOnce());
    const single = batch => `${batch.count} new records, 1 batch (${batch.bytes.length} compressed bytes)`;
    const firstCount = small[0].count + small[1].count + Number(legacy);
    const firstSize = small[0].bytes.length + small[1].bytes.length;
    const firstPlayer = `${firstCount} new records, 2 batches (${firstSize} compressed bytes)`;
    assert.deepEqual(logs, [
      `Away Server (${otherGuild})\naway_player (${pending[2].user}) | ${single(small[3])} | Steam: Demo Striker (${steamId})`,
      `Home Server (${guild})\n${first.user} | ${firstPlayer}\nsecond.player (${pending[1].user}) | ${single(small[2])}`
    ]);
    assert.deepEqual(await captureSyncOutput(() => host.syncOnce()), [], 'empty poll');
    console.info(`Imported ${count} validated records from ${users} paired device(s), ${zipped} bytes sent, ${raw} bytes decoded in ${((performance.now()-started)/1000).toFixed(1)}s.`);
  } finally {
    for (const {server,user} of pending) await host.unlink(server,user);
    await host.dispose();
  }
}

export async function testBatchHost(hostType,database,pool,standalone,key) {
  await exercise(hostType,database,pool,standalone,[30,45,60,90,120],3,key,true);
  // All thirty simulated PCs share the test machine's IP and complete five minutes in seconds.
  const mf=await startTestRelay(key, {requestLimit:600});
  try { await exercise(hostType,database,pool,(await mf.ready).origin,Array(30).fill(120),300,key); }
  finally { await mf.dispose(); }
}
