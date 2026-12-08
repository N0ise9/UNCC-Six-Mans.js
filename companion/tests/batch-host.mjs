import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { gzipSync, gunzipSync } from 'node:zlib';
import { performance } from 'node:perf_hooks';
import { startTestRelay } from '../cloudflare/test-fixture.mjs';

const guild = '555555555555555555';
const config = {getGuildConfigResult: () => ({config: {enabled: true, rocketLeagueStats: true}})};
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
      Speed:Math.round(random()*220000)/100,bOnGround:i%3!==0},
      game:{TimeSeconds:seconds-Math.floor(i/rate),ballSpeed:Math.round(random()*600000)/100,ballTeam:i%2}});
    if (i%(rate*10)===0) add({kind:'BallHit',utc,PostHitSpeed:1234});
  }
  add({kind:'end',utc:stamp(seconds*1000),partial:false,reason:'match-ended'});
  const raw = records.join('\n')+'\n';
  return { count:records.length, bytes:gzipSync(raw), size:Buffer.byteLength(raw) };
}

async function exercise(hostType, database, pool, origin, rates, seconds, key) {
  const host = new hostType(config, {database,key,origin});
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
      const user = String(800000000000000000n+BigInt(i)), player = 'Steam|fixture'+i+'|0';
      await host.authorize(guild,user,player);
      const code = (await host.pair(guild,user)).split(' ')[1];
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
      pending.push({token,id,user});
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
      await assert.rejects(host.syncOnce(), /relay is unavailable/);
    } finally { globalThis.fetch = realFetch; }
    let delivered = 0;
    for (let n=0; n<=users+1 && delivered<users+1; n++) delivered += await host.syncOnce();
    assert.equal(delivered,users+1);
    for (let i=0;i<pending.length;i++) {
      const {token,id,user} = pending[i];
      assert.deepEqual((await receipts(token,[id])).committed,[id]);
      assert.match(await host.stats(guild,user),new RegExp('(?:^|\\n)'+(i+1)+' goals'));
    }
    // The same Discord member's synced totals belong to the server they paired with.
    assert.match(await host.stats('777777777777777777', first.user), /No Rocket League stats have synced/);
    const style = await host.playstyle(guild, first.user);
    assert.equal(style.coverage.source, 'recent uploads');
    assert.equal(style.coverage.observedSeconds, seconds);
    assert.equal(style.coverage.startAndFinishedEndSeen, 1);
    assert.equal(style.coverage.firstSampleUtc, '2026-02-01T00:00:00.000Z');
    assert.equal(style.carSnapshots.boostAmountOutOf100.samples, seconds);
    assert.equal(style.contactObservations.reportedPostHitBallSpeed.average, 1234);
    assert.equal(style.recordedPlayerEvents.BallHit, Math.ceil(seconds / 10));
    assert.equal((await host.playstyle('777777777777777777', first.user)).coverage.observedSeconds, 0);
    assert.deepEqual((await receipts(first.token,[invalidId])).rejected,[invalidId]);
    assert.equal((await submit(first.token,first.id,firstBody)).status,200);
    assert.equal((await submit(first.token,first.id,invalid)).status,409);
    assert.equal((await submit(first.token,invalidId,invalid)).status,422);
    assert.equal((await submit(first.token,invalidId,firstBody)).status,409);
    const totals = (await pool.query('SELECT count(*) AS n,sum(record_count) AS entries FROM norm_stats.telemetry_batches')).rows[0];
    assert.equal(Number(totals.n),users); assert.equal(Number(totals.entries),count);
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
    console.info(`Imported ${count} validated records from ${users} paired device(s), ${zipped} bytes sent, ${raw} bytes decoded in ${((performance.now()-started)/1000).toFixed(1)}s.`);
  } finally {
    for (const {user} of pending) await host.unlink(guild,user);
    await host.dispose();
  }
}

export async function testBatchHost(hostType,database,pool,standalone,key) {
  await exercise(hostType,database,pool,standalone,[30,45,60,90,120],3,key);
  // All thirty simulated PCs share the test machine's IP and complete five minutes in seconds.
  const mf=await startTestRelay(key, {requestLimit:600});
  try { await exercise(hostType,database,pool,(await mf.ready).origin,Array(30).fill(120),300,key); }
  finally { await mf.dispose(); }
}
