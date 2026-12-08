import assert from "node:assert/strict";
import { randomBytes, randomUUID } from "node:crypto";
import { gzipSync } from "node:zlib";
import { startTestRelay } from "./test-fixture.mjs";

// Advance by batches, not realtime: 30 already-authorized players, 288 five-minute windows.
// A small representative payload exercises daily request/queue quotas; large payload paging
// has a separate regression in test.mjs. This local emulator does not report production CPU costs.
const admin = randomBytes(32).toString("base64url");
const mf = await startTestRelay(admin, { requestLimit: 1000000 });
const totals = {};
async function call(method, path, data, token = admin) {
  const kind = path.startsWith("/v2/batches/") ? "upload" : path.split("/").at(-1);
  totals[kind] = (totals[kind] ?? 0) + 1;
  const result = await mf.dispatchFetch("https://norm.test" + path, {
    method, headers: { ...(token ? { Authorization: "Bearer " + token } : {}),
      "Content-Type": Buffer.isBuffer(data) ? "application/gzip" : "application/json" },
    body: Buffer.isBuffer(data) ? data : JSON.stringify(data),
  });
  assert.ok(result.ok, path + " " + result.status);
  return result.json();
}
try {
  const players = [];
  for (let n=0; n<30; n++) {
    const grant = { guild: "111111111111111111", user: String(222222222222222200n + BigInt(n)),
      link: randomUUID(), playerId: "Steam|" + (1000 + n) + "|0" };
    const { code } = await call("POST", "/v1/admin/enroll", grant);
    const { token } = await call("POST", "/v1/pair", { code, playerId: grant.playerId }, null);
    players.push({ token, id: null, capture: randomUUID() });
  }
  // Stagger 30 players over five minutes. The host polls once per minute.
  for (let window=0; window<288; window++) {
    for (let minute=0; minute<5; minute++) {
      const group = players.slice(minute*6, minute*6+6);
      await Promise.all(group.map(async p => {
        if (p.id) {
          const state = await call("POST", "/v2/receipts", { ids: [p.id] }, p.token);
          assert.deepEqual(state.committed, [p.id]);
        }
        p.id = randomUUID();
        const row = { capture: p.capture, seq: window + 1, record: {
          kind: "sample", utc: new Date().toISOString(), self: { Goals: 2 }, game: { blueScore: 2 } } };
        const data = gzipSync(JSON.stringify(row) + "\n");
        const answer = await call("PUT", "/v2/batches/" + p.id, data, p.token);
        assert.equal(answer.status, "pending");
      }));
      const page = await call("POST", "/v2/admin/pull", {});
      assert.equal(page.items.length, group.length);
      assert.equal(page.more, false);
      await call("POST", "/v2/admin/ack", { items: page.items.map(({link,id}) => ({link,id,status:"committed"})) });
    }
  }
  for (const p of players) {
    const state = await call("POST", "/v2/receipts", { ids: [p.id] }, p.token);
    assert.deepEqual(state.committed, [p.id]);
  }
  assert.deepEqual(totals, { enroll:30, pair:30, upload:8640, pull:1440, ack:1440, receipts:8640 });
  const db = await mf.getD1Database("DB");
  const budget = await db.prepare("SELECT accepted,bytes_waiting FROM queue_budget").first();
  assert.deepEqual(budget, { accepted:8640,bytes_waiting:0 });
  console.info("30-player, 24-hour cadence simulation passed.", totals);
} finally { await mf.dispose(); }
