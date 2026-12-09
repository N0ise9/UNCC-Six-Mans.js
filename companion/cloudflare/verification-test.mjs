import assert from "node:assert/strict";
import { randomBytes, randomUUID } from "node:crypto";
import { startTestRelay } from "./test-fixture.mjs";

const key = randomBytes(32).toString("base64url");
const epicId = "abcdef0123456789abcdef0123456789";
const epicClient = "fixtureClient";
let steamValid = true, validAudience = true, steamCalls = 0, epicCalls = 0;
const outboundService = async req => {
  if (req.url === "https://steamcommunity.com/openid/login") {
    ++steamCalls;
    const form = new URLSearchParams(await req.text());
    assert.equal(form.get("openid.mode"), "check_authentication");
    assert.equal(form.get("openid.sig"), "signed-by-steam-fixture");
    return new Response("ns:http://specs.openid.net/auth/2.0\nis_valid:" + steamValid + "\n");
  }
  assert.equal(req.url, "https://api.epicgames.dev/epic/oauth/v2/token"); ++epicCalls;
  assert.equal(req.headers.get("Authorization"), "Basic " + Buffer.from(epicClient+":fixtureSecret").toString("base64"));
  const form = new URLSearchParams(await req.text());
  assert.equal(form.get("code"), "epic_fixture_code");
  assert.equal(form.get("redirect_uri"), origin + "/verify/callback/epic");
  return Response.json({client_id:validAudience ? epicClient : "unrelated-client", account_id:epicId,
    access_token:"synthetic", token_type:"bearer", expires_in:3600});
};
const mf = await startTestRelay(key, { requestLimit: 1000, providers: {
  EPIC_CLIENT_ID: epicClient, EPIC_CLIENT_SECRET:"fixtureSecret"
}, outboundService});
const db = await mf.getD1Database("DB");
const origin = "https://norm.test";
const member = {guild:"111111111111111111",user:"222222222222222222"};
const fragment = href => new URL(href).hash.slice(1);
const post = (path, data, headers={}) => mf.dispatchFetch(origin + path, {method:"POST",
  headers:{"Content-Type":"application/json",...headers}, body:JSON.stringify(data)});
async function read(response, status) {
  const r = await response;
  assert.equal(r.status, status);
  return r.json();
}
const admin = (path, data, status=200) => read(post("/v2/admin/" + path, data, {Authorization:"Bearer "+key}),status);
const paired = async link => (await admin("device/paired",{guild:member.guild,links:[link]})).paired;
const browser = (path,data,cookie="",status=200) => read(post("/verify/"+path,data,{Origin:origin, Cookie:cookie}),status);
const device = (path,handoff,status=200) => read(post("/v2/verify/"+path,{handoff}),status);
const grant = (s,playerId,link,status=200) => admin("verify/confirm",{...member,id:s.id,link,playerId},status);

async function begin(provider) {
  const s = await admin("verify",member), ticket=fragment(s.url);
  assert.equal(new URL(s.url).pathname, "/verify/"+s.id);
  assert.notEqual(ticket,fragment(s.finishUrl));
  assert.ok((await (await mf.dispatchFetch(s.url.split("#")[0])).text()).includes("Sign in with Steam"));
  const data = {id:s.id,ticket,provider};
  assert.equal((await post("/verify/begin",data,{Origin:"https://unrelated.test"})).status,403);
  assert.deepEqual(await browser("inspect",{id:s.id,ticket}),member);
  const r=await post("/verify/begin",data,{Origin:origin});
  assert.equal(r.status,200);
  const rawCookie=r.headers.get("Set-Cookie"); assert.match(rawCookie,/Secure; HttpOnly; SameSite=Lax/);
  const cookie=rawCookie.split(";")[0], providerUrl=new URL((await r.json()).url);
  const state=provider==="steam" ? new URL(providerUrl.searchParams.get("openid.return_to")).searchParams.get("state") : providerUrl.searchParams.get("state");
  return {...s,cookie,state};
}
function callback(s,provider) {
  const url=new URL("/verify/callback/"+provider,origin), p=url.searchParams;
  p.set("state",s.state);
  if (provider==="epic") p.set("code","epic_fixture_code");
  else {
    const claimed="https://steamcommunity.com/openid/id/76561198012345678";
    const fields={ns:"http://specs.openid.net/auth/2.0",mode:"id_res",op_endpoint:"https://steamcommunity.com/openid/login",
      claimed_id:claimed,identity:claimed,return_to:url.href,response_nonce:new Date().toISOString().slice(0,19)+"Znonce",
      assoc_handle:"fixture",signed:"op_endpoint,return_to,response_nonce,assoc_handle,claimed_id,identity",sig:"signed-by-steam-fixture"};
    for(const [k,v] of Object.entries(fields)) p.set("openid."+k,v);
  }
  return url;
}
const get = async (url,cookie,status=200) => {
  const r=await mf.dispatchFetch(url.href,{headers:{Cookie:cookie}});
  assert.equal(r.status,status);
};

async function testSelfReportedEpic() {
  const link = randomUUID(), playerId = "Epic|" + epicId + "|0";
  const target = { ...member, link, playerId };
  const claimed = (path, handoff, status = 200) => read(post("/v2/verify/" + path, { handoff, acceptSelfReported: true }), status);
  const issue = async () => {
    const { url } = await admin("epic-link", target);
    assert.equal(new URL(url).pathname, "/verify/epic-companion");
    assert.equal(new URL(url).search, "");
    return fragment(url);
  };
  assert.equal((await post("/v2/admin/epic-link", target)).status, 401);
  for (const invalid of [epicId, playerId.toUpperCase(), playerId + "\n", playerId.slice(0,-1) + "1", "Steam|76561198012345678|0"]) {
    await admin("epic-link", { ...target, playerId: invalid }, 400);
  }
  const old = await issue(), handoff = await issue();
  await claimed("redeem", old, 403);
  // A renewed ticket can outlive the expiry initially assigned to an unused link.
  await db.prepare("UPDATE links SET expires=0 WHERE link=?").bind(link).run();
  await (await mf.getWorker()).scheduled({ cron: "*/15 * * * *", scheduledTime: Date.now() });
  await admin("epic-link", { ...target, user: "333333333333333333" }, 403);
  await admin("epic-link", { ...target, guild: "444444444444444444" }, 403);
  await admin("epic-link", { ...target, playerId: "Epic|" + "a".repeat(32) + "|0" }, 403);
  const page = await mf.dispatchFetch(origin + "/verify/epic-companion");
  assert.equal(page.status, 200);
  assert.match(await page.text(), /self-reported/);
  assert.equal((await post("/verify/epic-claim", { ticket: handoff })).status, 403);
  assert.deepEqual(await browser("epic-claim", { ticket: handoff }), { ...member, playerId });
  assert.equal(await db.prepare("SELECT id FROM verification WHERE link=?").bind(link).first(), null);
  await device("preview", handoff, 426);
  await device("redeem", handoff, 426);
  await read(post("/v2/verify/redeem", { handoff, acceptSelfReported: "true" }), 426);
  assert.deepEqual(await claimed("preview", handoff), { playerId, source: "self-reported" });
  assert.deepEqual(await paired(link),[]);
  const beforeClaim = Date.now();
  const attempts = await Promise.all([0,1].map(() => post("/v2/verify/redeem", { handoff, acceptSelfReported: true })));
  assert.deepEqual(attempts.map(r => r.status).sort(), [200,403]);
  const issued = await attempts.find(r => r.ok).json();
  assert.equal(issued.protocol,2);
  assert.equal(issued.playerId,playerId);
  assert.equal(issued.source,"self-reported");
  const [claimedGrant] = await paired(link);
  assert.equal(claimedGrant.link,link);
  assert.ok(claimedGrant.since >= beforeClaim && claimedGrant.since <= Date.now());
  await claimed("preview", handoff, 403);
  await browser("epic-claim", { ticket: handoff }, "", 403);
  const receipts = () => post("/v2/receipts", { ids: [] }, { Authorization: "Bearer " + issued.token });
  assert.equal((await receipts()).status,200);
  const expired = await issue();
  await db.prepare("UPDATE epic_claim_handoffs SET expires=0 WHERE link=?").bind(link).run();
  await claimed("preview", expired, 403);
  await claimed("redeem", expired, 403);
  const revoked = await issue();
  await read(post("/v1/admin/revoke", { link }, { Authorization: "Bearer " + key }),200);
  await claimed("redeem", revoked, 403);
  assert.equal((await receipts()).status,401);
  await admin("epic-link", target,403);
}
try {
  assert.equal((await post("/v2/admin/verify", member)).status,401);
  const steam=await begin("steam"), url=callback(steam,"steam"), claim="Steam|76561198012345678|0", link=randomUUID();
  const status=()=>admin("verify/status",{...member,id:steam.id});
  const invalid=new URL(url); invalid.searchParams.set("openid.return_to","https://unrelated.test");
  await get(invalid,steam.cookie,403);
  invalid.searchParams.set("openid.return_to",url.searchParams.get("openid.return_to"));
  invalid.searchParams.set("openid.signed","return_to");
  await get(invalid,steam.cookie,403);
  await get(url,"",403); assert.equal(steamCalls,0);
  steamValid=false; await get(url,steam.cookie,403);
  steamValid=true; await get(url,steam.cookie); await get(url,steam.cookie,403);
  assert.equal(steamCalls,2);
  assert.deepEqual(await status(),{status:"pending"});
  const finish={ticket:fragment(steam.finishUrl)};
  await browser("finish",finish,"",403);
  await browser("finish",{ticket:fragment(steam.url)},steam.cookie,403);
  await grant(steam,claim,link,403);
  assert.deepEqual(await browser("review",finish,steam.cookie),{...member,playerId:claim});
  await browser("finish",finish,steam.cookie);
  assert.deepEqual(await status(),{status:"verified",playerId:claim});
  await admin("verify/status",{...member,user:"999999999999999999",id:steam.id},404);
  await grant(steam,"Steam|76561198999999999|0",link,403);
  const bridge=fragment((await grant(steam,claim,link)).url);
  await browser("launch",{ticket:bridge},"",403);
  await device("redeem",bridge,403);
  const {handoff}=await browser("launch",{ticket:bridge},steam.cookie);
  assert.deepEqual(await device("preview",handoff),{playerId:claim});
  assert.deepEqual(await paired(link),[]);
  const beforePair = Date.now();
  const results=await Promise.all([post("/v2/verify/redeem",{handoff}),post("/v2/verify/redeem",{handoff})]);
  assert.deepEqual(results.map(r=>r.status).sort(),[200,403]);
  const issued=await results.find(r=>r.ok).json();
  assert.equal(issued.playerId,claim);assert.equal(issued.protocol,2);assert.match(issued.token,/^[A-Za-z0-9_-]{43}$/);
  const [verifiedGrant] = await paired(link);
  assert.equal(verifiedGrant.link,link);
  assert.ok(verifiedGrant.since >= beforePair && verifiedGrant.since <= Date.now());
  const receipts=()=>post("/v2/receipts",{ids:[]},{Authorization:"Bearer "+issued.token});
  assert.equal((await receipts()).status,200);
  await device("preview",handoff,403);
  const another=fragment((await grant(steam,claim,link)).url);
  const old=await browser("launch",{ticket:another},steam.cookie);
  assert.equal((await post("/v1/admin/revoke",{link},{Authorization:"Bearer "+key})).status,200);
  assert.equal((await receipts()).status,401);
  await device("redeem",old.handoff,403);await grant(steam,claim,link,403);

  const epic=await begin("epic"), epicURL=callback(epic,"epic"), epicClaim="Epic|"+epicId+"|0";
  validAudience=false;await get(epicURL,epic.cookie,403);
  validAudience=true;await get(epicURL,epic.cookie);assert.equal(epicCalls,2);
  await browser("finish",{ticket:fragment(epic.finishUrl)},epic.cookie);
  assert.deepEqual(await admin("verify/status",{...member,id:epic.id}),{status:"verified",playerId:epicClaim});
  const newer=await begin("epic");
  await admin("verify/status",{...member,id:epic.id},404);
  await admin("verify/cancel",{...member,id:epic.id});
  assert.deepEqual(await admin("verify/status",{...member,id:newer.id}),{status:"pending"});
  await db.prepare("UPDATE verification SET expires=0 WHERE id=?").bind(newer.id).run();
  await get(callback(newer,"epic"),newer.cookie,403);
  assert.equal(epicCalls,2);
  await testSelfReportedEpic();
  console.info("Passed Steam/Epic proof, self-reported Epic pairing, private handoffs, expiry, replay and revocation.");
} finally {await mf.dispose();}
