import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import { PassThrough } from "node:stream";
import test from "node:test";
import { listenForTraining } from "../../scripts/study-controls.mjs";
import { resourceReader } from "../../scripts/study-resources.mjs";

function fixture(t) {
  t.mock.timers.enable({ apis: ["setTimeout", "Date"], now: 10000 });
  const children = [];
  const read = resourceReader({
    now: () => Date.now(),
    cpu: () => ({ total: 4 * Date.now(), idle: 3 * Date.now(), cores: 4 }),
    launch() {
      const p = new EventEmitter();
      p.stdout = new PassThrough();
      p.kill = () => {
        p.killed = true;
        p.stdout.end();
        p.emit("close");
      };
      children.push(p);
      return p;
    },
  });
  t.after(() => read.close());
  return { read, children };
}

test("resource reads share one GPU monitor, respect partial lines and use CPU deltas", t => {
  const { read, children } = fixture(t);
  assert.equal(children.length, 0);
  const first = read();
  assert.equal(first.cpuPercent, null);
  assert.equal(first.gpuPercent, null);
  assert.ok(first.ramTotalBytes > 0 && first.ramUsedBytes >= 0 && first.ramUsedBytes <= first.ramTotalBytes);
  children[0].stdout.write("0, 105");
  assert.equal(read().vramUsedBytes, null);
  children[0].stdout.write("0, 16303\r\n");
  t.mock.timers.tick(1000);
  const sample = read();
  assert.equal(sample.cpuPercent, 25);
  assert.equal(sample.gpuPercent, 0);
  assert.equal(sample.vramUsedBytes, 1050 * 2 ** 20);
  assert.equal(sample.vramTotalBytes, 16303 * 2 ** 20);
  assert.equal(sample.sampledAt, 11000);
  assert.equal(children.length, 1);
  children[0].stdout.write("100, 101, 100\n");
  assert.equal(read().gpuPercent, 100);
  assert.equal(read().vramTotalBytes, null);
  children[0].stdout.write("[N/A], 1200, 16303\n");
  assert.equal(read().gpuPercent, null);
  assert.equal(read().vramUsedBytes, 1200 * 2 ** 20);
  t.mock.timers.tick(12001);
  assert.equal(children[0].killed, true);
  assert.equal(read().vramTotalBytes, null);
  assert.equal(children.length, 2);
  read.close();
  assert.equal(children[1].killed, true);
});

test("driver failures and stalled streams expire GPU statistics and back off", t => {
  const { read, children } = fixture(t);
  read();
  children[0].stdout.write("65, 7, 100\n");
  assert.equal(read().gpuPercent, 65);
  children[0].emit("error", new Error("Unavailable"));
  t.mock.timers.tick(1000);
  assert.equal(read().gpuPercent, null);
  assert.equal(read().cpuPercent, 25);
  assert.equal(children.length, 1);
  t.mock.timers.tick(30000);
  read();
  assert.equal(children.length, 2);
  children[1].stdout.write("75, 5, 200\n");
  assert.equal(read().gpuPercent, 75);
  t.mock.timers.tick(5100);
  assert.equal(read().gpuPercent, null);
  assert.ok(children[1].killed);
  assert.equal(children.length, 2);
});

test("only authenticated dashboard reads can start monitoring, even when training controls are busy", async t => {
  let started, finish;
  const busy = new Promise(resolve => { started = resolve; });
  const stop = new Promise(resolve => { finish = resolve; });
  const read = t.mock.fn(() => ({ cpuPercent: 30, gpuPercent: 0 }));
  read.close = t.mock.fn();
  const host = await listenForTraining(() => {
    started();
    return stop;
  }, null, null, null, null, null, read);
  t.after(() => {
    finish("stopped");
    host.close();
    assert.equal(read.close.mock.callCount(), 1);
  });
  const { token, port } = host.config;
  const headers = { Origin: "null", "X-Norm-Token": token };
  const post = (route, options = {}) => fetch("http://127.0.0.1:" + port + route, {
    method: "POST", headers, ...options,
  });
  for (const route of ["/resources/", "/resources?x=1", "/resources/cpu"])
    assert.equal((await post(route)).status, 403);
  for (const options of [{ method: "GET" }, { body: "x" }, { headers: { Origin: "null" } },
    { headers: { ...headers, Origin: "http://localhost" } }])
    assert.equal((await post("/resources", options)).status, 403);
  assert.equal((await post("/resources", { method: "OPTIONS", headers: {
    Origin: "null", "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "x-norm-token",
  } })).status, 204);
  assert.equal(read.mock.callCount(), 0);
  const stopping = post("/stop");
  await busy;
  const result = await post("/resources");
  assert.equal(result.headers.get("cache-control"), "no-store");
  assert.deepEqual(await result.json(), { cpuPercent: 30, gpuPercent: 0 });
  assert.equal(read.mock.callCount(), 1);
  finish("stopped");
  assert.equal((await stopping).status, 200);
});
