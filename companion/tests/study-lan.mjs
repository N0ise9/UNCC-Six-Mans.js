import assert from "node:assert/strict";
import path from "node:path";
import test from "node:test";
import { lanCommands, listenForTraining, parseLanRoute } from "../../scripts/study-controls.mjs";

const bot = "b-4be0aa2c1bbc0061";
const save = "/lan/save/norm-230012/" + bot;

test("LAN routes accept only two exact bot or generation identifiers", () => {
  assert.deepEqual(parseLanRoute("/lan/list"), ["list"]);
  assert.deepEqual(parseLanRoute(save), ["save", "norm-230012", bot]);
  assert.deepEqual(parseLanRoute("/lan/save/norm/norm"), ["save", "norm", "norm"]);
  assert.deepEqual(parseLanRoute("/lan/save/" + bot + "/norm-1"), ["save", bot, "norm-1"]);
  for (const bad of ["/lan/list/", "/lan/list?param", "/lan/save", save + "/norm", "/lan/save/norm",
    "/lan/save/norm/%6eorm", "/lan/save/nexto/norm", "/lan/save/norm-0/norm", "/lan/save/norm-02/norm",
    "/lan/save/--help/norm", "/lan/save/norm-1234567890123456/norm", "/lan/save/norm/norm&dir",
    "/lan/save/b-4be0aa2c1bbc0061a/norm", "/lan/save/b-4BE0AA2C1BBC0061/norm", "/start"])
    assert.equal(parseLanRoute(bad), null, bad);
});

test("LAN control uses authenticated empty POSTs and fixed Python arguments", async t => {
  const calls = [];
  const output = { host: true, blue: "norm-230012", orange: bot, bots: [], generations: [] };
  const lan = lanCommands(async (python, args, options) => {
    calls.push({ python, args, options });
    return { stdout: JSON.stringify(output), stderr: "private logs" };
  });
  const server = await listenForTraining(assert.fail, assert.fail, lan);
  t.after(() => server.close());
  const { port, token } = server.config;
  const headers = { Origin: "null", "X-Norm-Token": token };
  const post = (route, options = {}) => fetch("http://127.0.0.1:" + port + route, { method: "POST", headers, ...options });
  for (const bad of [{ headers: { Origin: "null" } }, { method: "GET" }, { body: "{}" },
    { headers: { ...headers, Origin: "http://localhost" } }, { headers: { ...headers, "X-Norm-Token": "stale" } }])
    assert.equal((await post(save, bad)).status, 403);
  assert.equal((await post("/lan/save/norm/invalid")).status, 403);
  assert.equal((await post(save, { method: "OPTIONS", headers: { Origin: "null",
    "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "x-norm-token" } })).status, 204);
  assert.equal(calls.length, 0);
  assert.deepEqual(await (await post("/lan/list")).json(), output);
  assert.deepEqual(await (await post(save)).json(), output);
  assert.deepEqual(calls.map(c => c.args), [["-B", "lan_lineup.py", "list"], ["-B", "lan_lineup.py", "save", "norm-230012", bot]]);
  for (const { python, options } of calls) {
    assert.equal(python, path.join(options.cwd, ".local", "test311", "Scripts", "python.exe"));
    assert.equal(path.basename(options.cwd), "practice");
    assert.equal(options.timeout, 105000);
    assert.equal(options.windowsHide, true);
    assert.equal(options.shell, false);
  }
});

test("a LAN request blocks competing scans and saves, leaving other controls usable", { timeout: 5000 }, async t => {
  const wait = Promise.withResolvers(), started = Promise.withResolvers();
  const lan = lanCommands(async (_, args) => {
    if (args[2] === "list") {
      started.resolve();
      await wait.promise;
      throw Error("private backend failure");
    }
    return { stdout: JSON.stringify({ error: "Generation unavailable." }) };
  });
  const server = await listenForTraining(async () => "stopped", async () => ({ state: "idle" }), lan);
  t.after(() => { wait.resolve(); server.close(); });
  const { port, token } = server.config;
  const send = route => fetch("http://127.0.0.1:" + port + route, {
    method: "POST", headers: { Origin: "null", "X-Norm-Token": token },
  });
  const pending = send("/lan/list");
  await started.promise;
  assert.equal((await send("/lan/list")).status, 409);
  assert.equal((await send(save)).status, 409);
  assert.deepEqual(await (await send("/watch/status")).json(), { state: "idle" });
  assert.deepEqual(await (await send("/stop")).json(), { state: "stopped" });
  wait.resolve();
  const failed = await pending;
  assert.equal(failed.status, 503);
  assert.equal(await failed.text(), "");
  assert.deepEqual(await (await send(save)).json(), { error: "Generation unavailable." });
});
