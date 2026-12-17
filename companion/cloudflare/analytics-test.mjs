import assert from "node:assert/strict";
import { randomBytes, randomUUID } from "node:crypto";
import { once } from "node:events";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { startTestRelay } from "./test-fixture.mjs";

const key = randomBytes(32).toString("base64url");
async function fixture() {
  if (!process.argv.includes("--sqlite")) {
    const mf = await startTestRelay(key, { requestLimit: 500 });
    return { dispatch: mf.dispatchFetch.bind(mf), db: await mf.getD1Database("DB"), endpoint: "https://norm.test", close: () => mf.dispose() };
  }
  const { createRelay } = await import("../relay/server.mjs");
  const { DatabaseSync } = await import("node:sqlite");
  const temp = mkdtempSync(path.join(tmpdir(), "norm-analytics-relay-")), filename = path.join(temp, "queue.sqlite");
  const server = createRelay({ filename, adminKey: key });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  const endpoint = "http://127.0.0.1:" + server.address().port;
  const db = new DatabaseSync(filename);
  return { dispatch: fetch, endpoint, db, async close() {
    await new Promise(resolve => server.close(resolve));
    db.close();
    rmSync(temp, { recursive: true, force: true });
  } };
}
const { dispatch, endpoint, db, close } = await fixture();
async function call(path, status, { body, token, cookie, guild, part, request, refresh, origin, item, agent, method = "POST" } = {}) {
  const res = await dispatch(endpoint + path, { method, headers: {
    ...(body ? { "Content-Type": "application/json" } : {}), ...(token ? { Authorization: "Bearer " + token } : {}),
    ...(agent ? { "User-Agent": agent } : {}), ...(cookie ? { Cookie: cookie } : {}), ...(guild ? { "X-Analytics-Guild": guild } : {}), ...(origin ? { Origin: origin } : {}),
    ...(part !== undefined ? { "X-Analytics-Part": String(part) } : {}), ...(request ? { "X-Analytics-Request": request } : {}),
    ...(refresh ? { "X-Analytics-Refresh": refresh } : {}), ...(item ? {"X-Walkthrough-Item":item} : {})
  }, ...(body ? { body: JSON.stringify(body) } : {}) });
  const data = await res.json();
  assert.equal(res.status, status, path + " " + JSON.stringify(data).slice(0, 200));
  assert.equal(res.headers.get("Cache-Control"), "no-store");
  return { data, headers: res.headers };
}
const admin = (path, body, status = 200) => call("/v2/admin/" + path, status, { body, token: key }).then(r => r.data);
const page = (cookie, status, guild, part, request) => call("/v2/analytics/data", status, { method: "GET", cookie, guild, part, request });
const result = (job, snapshot, status = 200) => admin("analytics/result", { ...job, snapshot }, status);
const makeSnapshot = guild => ({ version: 1, guild: { id: guild, name: "Fixture server" }, players: [] });
const alpha = "111111111111111111", beta = "222222222222222222", user = "333333333333333333", other = "444444444444444444";
const open = (guild, viewer = user) => admin("analytics/open", { guild, user: viewer });
async function redeem({ url }, expectedGuild) {
  const landing = new URL(url);
  assert.equal(landing.origin, endpoint);
  assert.equal(landing.pathname, "/analytics");
  assert.match(landing.hash, /^#[A-Za-z0-9_-]{43}$/);
  const body = { ticket: new URL(url).hash.slice(1) };
  await call("/v2/analytics/session", 403, { body, origin: "https://elsewhere.test" });
  const res = await call("/v2/analytics/session", 200, { body, origin: endpoint });
  assert.deepEqual(res.data, { guild: expectedGuild });
  const header = res.headers.get("set-cookie");
  for (const flag of ["Path=/", "Secure", "HttpOnly", "SameSite=Strict"]) assert.ok(header.includes(flag));
  await call("/v2/analytics/session", 401, { body });
  return header.split(";")[0];
}
async function device(overrides = {}) {
  const member = { guild: alpha, user, link: randomUUID(), playerId: "Steam|12345|0", ...overrides };
  const enrollment = await call("/v1/admin/enroll", 200, { body: member, token: key });
  const paired = await call("/v1/pair", 200, { body: { code: enrollment.data.code, playerId: member.playerId } });
  return { token: paired.data.token, link: member.link };
}
try {
  const paired = await device();
  const profile = (token,status=200) => call("/v2/device/profile",status,{method:"GET",token}).then(r=>r.data);
  const versionReports = async () => (await admin("pull", {companionVersions:true})).companionVersions;
  const report = (version,token=paired.token,status=200) => call("/v2/device/profile",status,{
    method:"GET",token,agent:"NormCompanionApp/"+version
  });
  assert.equal(await versionReports(),undefined);
  await report("3.7.7.0","x".repeat(43),401);
  await report("invalid");
  assert.equal(await versionReports(),undefined);
  const privateProfile = await report("3.7.7.0");
  assert.equal(privateProfile.data.companionVersion,undefined);
  const [firstReport] = await versionReports();
  assert.deepEqual(firstReport, {link:paired.link,guild:alpha,version:"3.7.7",at:firstReport.at});
  assert.ok(Number.isSafeInteger(firstReport.at));
  await report("3.7.7.0");
  assert.deepEqual(await versionReports(),[firstReport],"Do not refresh the same metadata on every sync");
  assert.equal((await admin("pull", {})).companionVersions,undefined,"Older bots are unchanged");
  await call("/v2/admin/device/versions/ack",401,{token:paired.token,body:{versions:[firstReport]}});
  await report("3.7.8.0");
  await admin("device/versions/ack",{versions:[firstReport]});
  const [nextReport] = await versionReports();
  assert.equal(nextReport.version,"3.7.8","A stale acknowledgment must not lose a new report");
  await admin("device/versions/ack",{versions:[nextReport]});
  assert.equal(await versionReports(),undefined);
  const readSettings = async () => (await admin("pull", {companionSettings:true})).companionSettings;
  const launch = Date.now() - 1000;
  const settings = {startWithWindows:true,browserLinks:false,keepRecordings:false,captureRate:120,
    replayImport:true,replayAutosave:true,replayAutosaveVerified:false,replayKey:"Use game binding",matchContext:true};
  const sendSettings = (body, status=200, token=paired.token) =>
    call("/v2/device/settings",status,{body,token});
  assert.equal(await readSettings(),undefined);
  await sendSettings({launch,settings},401,"x".repeat(43));
  await sendSettings({launch,settings:{...settings,secret:"private"}},400);
  await sendSettings({launch,settings:{...settings,replayKey:"F12"}},400);
  await sendSettings({launch,settings:{...settings,replayAutosaveVerified:"yes"}},400);
  await sendSettings({launch,settings:{...settings,captureRate:121}},400);
  assert.equal(await readSettings(),undefined);
  await sendSettings({launch,settings});
  const [firstSettings] = await readSettings();
  assert.deepEqual(firstSettings.settings,settings);
  assert.equal(firstSettings.link,paired.link);
  assert.equal(firstSettings.guild,alpha);
  await sendSettings({launch,settings:{...settings,replayAutosaveVerified:true}});
  assert.deepEqual(await readSettings(),[firstSettings],"The same launch is idempotent");
  assert.equal((await admin("pull", {})).companionSettings,undefined);
  assert.equal((await profile(paired.token)).companionSettings,undefined);
  const receipt = ({link,guild,launch,at}) => ({link,guild,launch,at});
  await call("/v2/admin/device/settings/ack",401,{token:paired.token,body:{snapshots:[receipt(firstSettings)]}});
  await sendSettings({launch:launch+1,settings:{...settings,replayAutosaveVerified:true,replayKey:"Grave / Tilde (` / ~)"}});
  await admin("device/settings/ack",{snapshots:[receipt(firstSettings)]});
  const [latest] = await readSettings();
  assert.equal(latest.launch,launch+1);
  assert.equal(latest.settings.replayAutosaveVerified,true);
  await admin("device/settings/ack",{snapshots:[receipt(latest)]});
  await sendSettings({launch,settings});
  assert.equal(await readSettings(),undefined,"An older launch cannot replace the existing snapshot");
  if (process.argv.includes("--versions-only")) {
    console.log("Companion version report, privacy, deduplication and acknowledgment checks passed.");
  } else {
  const bound = {link:paired.link,guild:alpha,user,playerId:"Steam|12345|0",discordUsername:"testuser",platformUsername:"Steam player"};
  const expected = {playerId:bound.playerId,discordId:user,discordUsername:null,platformUsername:null};
  assert.equal((await profile(null,401)).error, "invalid_device");
  assert.deepEqual(await profile(paired.token),expected);
  assert.equal((await admin("pull",{})).profileRequests,undefined);
  assert.deepEqual((await admin("pull",{deviceProfiles:true})).profileRequests,[paired.link]);
  assert.equal((await admin("pull",{deviceProfiles:true})).profileRequests,undefined,"Profile requests are leased");
  await call("/v2/admin/device/profiles",401,{body:{profiles:[bound]},token:paired.token});
  await call("/v2/device/profile?user="+other,400,{method:"GET",token:paired.token});
  await admin("device/profiles",{profiles:[{...bound,discordUsername:"invalid\nname"}]},400);
  await admin("device/profiles",{profiles:[{...bound,user:other},{...bound,guild:beta},{...bound,playerId:"Epic|other|0"}]});
  assert.deepEqual(await profile(paired.token),expected,"A mismatched identity cannot populate this profile");
  await admin("device/profiles",{profiles:[bound]});
  assert.deepEqual(await profile(paired.token),{...expected,discordUsername:bound.discordUsername,platformUsername:bound.platformUsername});
  const another = await device({user:other,playerId:"Epic|other|0"});
  assert.deepEqual(await profile(another.token),{...expected,playerId:"Epic|other|0",discordId:other});
  await call("/v1/admin/revoke",200,{body:{link:another.link},token:key});
  assert.equal((await profile(another.token,401)).error,"invalid_device");
  assert.equal((await admin("pull",{deviceProfiles:true})).profileRequests,undefined,"Revocation cascades and fresh names do not requeue");
  await db.prepare("UPDATE device_profiles SET refreshed=unixepoch()-901").run();
  assert.equal((await profile(paired.token)).discordUsername,bound.discordUsername);
  assert.deepEqual((await admin("pull",{deviceProfiles:true})).profileRequests,[paired.link]);
  await admin("device/profiles",{profiles:[{...bound,discordUsername:"renamed",platformUsername:null}]});
  assert.deepEqual(await profile(paired.token),{...expected,discordUsername:"renamed"});
  await call("/v2/analytics/open", 401, { body: {} });
  await call("/v2/analytics/open", 400, { token: paired.token, body: { guild: beta, user: other } });
  await call("/v2/admin/analytics/open", 401, { token: paired.token, body: { guild: beta, user: other } });
  await page(null, 401);
  assert.equal((await admin("pull", { analytics: true })).analytics, undefined);
  const landing = (await call("/v2/analytics/open", 200, { token: paired.token })).data;
  assert.equal((await admin("pull", {})).analytics, undefined); // Older hosts keep pulling telemetry normally.
  const a = (await admin("pull", { analytics: true })).analytics;
  assert.equal(a.guild, alpha);
  const own = await redeem(landing, alpha);
  await page(own, 401, beta);
  assert.equal((await page(own, 202, alpha)).headers.get("retry-after"), "15");
  assert.equal((await admin("pull", { analytics: true })).analytics, undefined);
  assert.deepEqual(await result({ ...a, request: randomUUID() }, makeSnapshot(alpha)), { accepted: false });
  await admin("analytics/result", { ...a, snapshot: makeSnapshot(beta) }, 400);
  const snapshot = { ...makeSnapshot(alpha), players: [{ name: "a".repeat(36_000) }] };
  assert.deepEqual(await result(a, snapshot), { accepted: true });
  const second = await redeem(await open(beta), beta);
  const both = own + "; " + second;
  await page(both, 401);
  assert.deepEqual((await page(both, 200, alpha)).data, { viewer: user, part:0, parts:1, request:a.request, snapshot });
  await page(both, 202, beta);
  const b = (await admin("pull", { analytics: true })).analytics;
  assert.equal(b.guild, beta);
  await result(b, null);
  await page(second, 503, beta);
  const sameGuild = await redeem(await open(alpha, other), alpha);
  assert.deepEqual((await page(sameGuild, 200)).data.viewer, other);
  assert.equal((await admin("pull", { analytics: true })).analytics, undefined);
  await db.prepare(`UPDATE analytics_snapshots SET expires=0 WHERE guild='${alpha}'`).run();
  await page(own, 202, alpha);
  await page(sameGuild, 202, alpha);
  const refreshJob = (await admin("pull", { analytics:true })).analytics;
  assert.equal(refreshJob.guild,alpha);
  assert.notEqual(refreshJob.request,a.request);
  assert.equal((await admin("pull", { analytics:true })).analytics,undefined);
  const refreshed = {...snapshot,generatedAt:"2026-12-09T06:05:00Z"};
  await result(refreshJob,refreshed);
  assert.deepEqual((await page(own,200,alpha)).data.snapshot,refreshed);
  assert.deepEqual((await page(sameGuild,200,alpha)).data.snapshot,refreshed);
  await call("/v1/admin/revoke", 200, { body: { link: paired.link }, token: key });
  await page(own, 401);
  await page(sameGuild, 202);
  const pending = (await admin("pull", { analytics: true })).analytics;
  await admin("analytics/clear", { guild: alpha, dataOnly: true });
  assert.deepEqual(await result(pending, snapshot), { accepted: false });
  await page(sameGuild, 202);
  await admin("analytics/clear", { guild: alpha });
  await page(sameGuild, 401);
  await page(second, 503);
  const gamma = "555555555555555555";
  const wide = await redeem(await open(gamma), gamma);
  const first = (await admin("pull", { analytics: true })).analytics;
  assert.equal(first.guild, gamma);
  const pages = [0,1,2].map(i => ({ ...makeSnapshot(gamma), generatedAt:"2026-12-09T06:00:00Z", players:[{id:String(i)}] }));
  await result({ ...first, part:2, parts:3 }, pages[2]);
  await page(wide, 202, gamma);
  await result({ ...first, part:2, parts:3 }, { ...pages[2], players:[] }, 409);
  await result({ ...first, part:1, parts:2 }, pages[1], 409);
  await result({ ...first, part:1, parts:3 }, { ...pages[1], generatedAt:"2026-12-09T06:10:00Z" }, 409);
  await result({ ...first, part:0, parts:129 }, pages[0], 400);
  // Simulate an interrupted upload. The next lease gets a fresh generation and drops partial pages.
  await db.prepare("UPDATE analytics_snapshots SET eligible=0 WHERE state='pending'").run();
  const retry = (await admin("pull", { analytics: true })).analytics;
  assert.equal(retry.guild, gamma); assert.notEqual(retry.request, first.request);
  assert.deepEqual(await result({ ...first, part:1, parts:3 }, pages[1]), {accepted:false});
  for (const i of [1,1,0]) assert.deepEqual(await result({ ...retry, part:i, parts:3 }, pages[i]), {accepted:true});
  await page(wide, 202, gamma);
  await result({ ...retry, part:2, parts:3 }, pages[2]);
  await result({ ...retry, part:1, parts:3 }, pages[1]); // Retry after a lost final acknowledgement.
  await result({ ...retry, part:1, parts:3 }, { ...pages[1], players:[] }, 409);
  assert.deepEqual((await page(wide, 200, gamma)).data, {viewer:user, part:0, parts:3, request:retry.request, snapshot:pages[0]});
  for (const i of [1,2]) {
    assert.deepEqual((await page(wide, 200, gamma, i, retry.request)).data, {viewer:user, part:i, parts:3, request:retry.request, snapshot:pages[i]});
  }
  await page(wide, 400, gamma, 1); // A follow-up must pin the report generation.
  await page(wide, 409, gamma, 1, a.request);
  await page(second, 401, gamma, 1, retry.request);
  await page(wide, 400, gamma, 3, retry.request);
  const manual = (status, cookie=wide, extra={}) => call("/v2/analytics/data",status,{
    method:"GET",cookie,guild:gamma,refresh:"1",...extra
  });
  await manual(401,second);
  await manual(403,wide,{origin:"https://elsewhere.test"});
  await manual(400,wide,{part:1,request:retry.request});
  await manual(200);
  assert.equal((await admin("pull",{analytics:true})).analytics,undefined,"a recent report is already fresh");
  await db.prepare(`UPDATE analytics_snapshots SET expires=unixepoch()+200 WHERE guild='${gamma}'`).run();
  await manual(401,second);
  await page(wide,200,gamma);
  assert.equal((await admin("pull",{analytics:true})).analytics,undefined,"ordinary page opens reuse the cached report");
  await Promise.all([manual(202),manual(202)]);
  const requestedRefresh = (await admin("pull",{analytics:true})).analytics;
  assert.equal(requestedRefresh.guild,gamma);
  assert.equal((await admin("pull",{analytics:true})).analytics,undefined,"all viewers share the regeneration");
  assert.deepEqual((await page(wide,200,gamma,1,retry.request)).data.snapshot,pages[1]);
  await page(second,401,gamma,1,retry.request);
  await result(requestedRefresh,makeSnapshot(gamma));
  assert.equal((await manual(200)).data.request,requestedRefresh.request);
  assert.deepEqual((await page(wide,200,gamma,2,retry.request)).data.snapshot,pages[2]);
  await admin("analytics/clear", { guild: gamma, dataOnly:true });
  await page(wide, 409, gamma, 1, retry.request);
  await page(wide, 202, gamma);
  await admin("analytics/result", { ...a, snapshot: { ...snapshot, padding: "x".repeat(1024 * 1024) } }, 413);
  const expired = await open(beta, other);
  await db.prepare("UPDATE analytics_access SET expires=0 WHERE session=0").run();
  await call("/v2/analytics/session", 401, { body: { ticket: new URL(expired.url).hash.slice(1) } });
  if (process.argv.includes("--sqlite")) db.prepare("UPDATE analytics_access SET expires=0 WHERE guild=?").run(beta);
  else await db.prepare("UPDATE analytics_access SET expires=0 WHERE guild=?").bind(beta).run();
  await page(second, 401);
  const walkCookie = await redeem(await open(alpha),alpha);
  const item = "game/" + "a".repeat(32);
  const walk = (status, options={}) => call("/v2/analytics/walkthrough",status,{method:"GET",cookie:walkCookie,guild:alpha,item,...options});
  await walk(401,{guild:beta});
  await walk(400,{item:"bad/category"});
  const search = "catalog/?day=2026-11-01&size=2&offset=40&player=" + alpha;
  await walk(401,{guild:beta,item:search});
  for (const invalid of [search.replace("11-01","11-31"),search.replace("size=2","size=0"),
    search.replace("offset=40","offset=-40"),search+"x",search.replace("catalog/","catalog/1."+"b".repeat(32))]) {
    await walk(400,{item:invalid});
  }
  await walk(202,{item:search});
  const filtered = (await admin("pull",{walkthrough:true})).walkthrough;
  assert.equal(filtered.item,search);
  assert.equal((await admin("walkthrough/result",{...filtered,part:0,parts:1,data:"YQ=="})).accepted,true);
  assert.equal((await walk(200,{item:search})).data.request,filtered.request);
  await walk(202,{item:"catalog/"});
  const unfiltered = (await admin("pull",{walkthrough:true})).walkthrough;
  assert.equal(unfiltered.item,"catalog/","Unfiltered pages never return a cached filtered job");
  assert.equal((await admin("walkthrough/result",{...unfiltered,status:"missing"})).accepted,true);
  const patterns = "training/2/ssl";
  await walk(401,{guild:beta,item:patterns});
  for(const invalid of ["training/0/all","training/5/ssl","training/2/other","training/2/ssl/game"])
    await walk(400,{item:invalid});
  await walk(202,{item:patterns});
  const training = (await admin("pull",{walkthrough:true})).walkthrough;
  assert.equal(training.item,patterns);
  assert.equal((await admin("walkthrough/result",{...training,part:0,parts:1,data:"YQ=="})).accepted,true);
  assert.equal((await walk(200,{item:patterns})).data.request,training.request);
  await walk(202);
  await walk(202);
  assert.equal((await admin("pull",{})).walkthrough,undefined);
  const walkJob = (await admin("pull",{walkthrough:true})).walkthrough;
  assert.equal(walkJob.guild,alpha);
  assert.equal(walkJob.item,item);
  assert.equal((await admin("pull",{walkthrough:true})).walkthrough,undefined);
  const writePart = (part,data,overrides={}) => admin("walkthrough/result",{...walkJob,part,parts:2,data,...overrides});
  assert.equal((await writePart(1,"Yg==",{guild:beta})).accepted,false);
  assert.equal((await writePart(1,"Yg==")).accepted,true);
  await walk(202);
  assert.equal((await writePart(0,"YQ==")).accepted,true);
  const walked = (await walk(200)).data;
  assert.deepEqual(walked,{part:0,parts:2,request:walkJob.request,data:"YQ=="});
  await walk(400,{part:1});
  await walk(409,{part:1,request:randomUUID()});
  assert.equal((await walk(200,{part:1,request:walked.request})).data.data,"Yg==");
  await admin("analytics/clear",{guild:alpha,dataOnly:true});
  await walk(409,{part:1,request:walked.request});
  assert.equal((await writePart(0,"YQ==")).accepted,false);
  console.log("Guild analytics passed one-time access, server isolation, lease, bounded results, stale results, revocation and expiration.");
  }
} finally { await close(); }
