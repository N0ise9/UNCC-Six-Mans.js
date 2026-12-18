import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import { PassThrough } from "node:stream";
import test from "node:test";
import { watchSkills } from "../../scripts/practice-summary.mjs";
import { listenForTraining } from "../../scripts/study-controls.mjs";
import { parseWatchRoute, watchCommands } from "../../scripts/study-drills.mjs";

function controller() {
  return Object.assign(new EventEmitter(), { stdout: new PassThrough(), stdin: new PassThrough() });
}

test("watch accepts only the drill catalog and supported team sizes", () => {
  assert.equal(new Set(watchSkills).size, 83);
  for (const skill of watchSkills) for (const size of [1, 2, 3]) {
    for (const action of ["preview", "game"]) {
      const allowed = size !== 1 || skill !== "joint_pass";
      assert.deepEqual(parseWatchRoute("/watch/" + action + "/" + size + "/" + skill),
        allowed ? { action, size, skill } : null);
    }
  }
  for (const bad of ["game/3/--help", "game/0/ground", "game/2/kickoff/", "status?extra", "game/2/unknown",
                     "stop/3", "game/3/%61erial", "game/2/ground;pwd", "preview/03/wall"])
    assert.equal(parseWatchRoute("/watch/" + bad), null);
});

test("watch controls require a local authenticated empty POST and stop the child on shutdown", async t => {
  let launches = 0;
  const child = controller();
  const commands = watchCommands(assert.fail, (skill, size) => {
    assert.equal(skill, "flick");
    assert.equal(size, 2);
    launches++;
    return child;
  });
  const server = await listenForTraining(assert.fail, commands);
  t.after(() => server.close());
  const { port, token } = server.config;
  const url = "http://127.0.0.1:" + port + "/watch/game/2/flick";
  const headers = { Origin: "null", "X-Norm-Token": token };
  const post = (options = {}) => fetch(url, { method: "POST", headers, ...options });
  for (const invalid of [{ method: "GET" }, { body: "{}" }, { headers: { Origin: "null" } },
                         { headers: { ...headers, Origin: "http://localhost" } }])
    assert.equal((await post(invalid)).status, 403);
  assert.equal((await post({ method: "OPTIONS", headers: { Origin: "null",
    "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "x-norm-token" } })).status, 204);
  assert.equal(launches, 0);
  assert.equal((await (await post()).json()).state, "starting");
  await post();
  assert.equal(launches, 1);
  server.close();
  assert.equal(child.stdin.read().toString(), "stop\n");
});

test("preview never blocks status or stop, SDK logs stay private and stale progress cannot undo stop", async () => {
  const pending = Promise.withResolvers();
  const child = controller();
  const run = watchCommands(() => pending.promise, () => child);
  const act = path => run(parseWatchRoute("/watch/" + path));
  const preview = act("preview/1/ground");
  assert.equal((await act("preview/2/wall")).state, "error");
  assert.equal((await act("status")).state, "idle");
  await act("game/3/flip_reset");
  child.stdout.write('sdk debug\nWATCH notjson\nWATCH {"message":"ok","state":"playing","attempts":2,');
  child.stdout.write('"generation":88,"extra":"secret"}\n');
  assert.deepEqual(await act("status"), { message: "ok", state: "playing", attempts: 2,
    generation: 88, skill: "flip_reset", size: 3 });
  assert.equal((await act("stop")).state, "stopping");
  child.stdout.write('WATCH {"message":"progress","state":"playing"}\n');
  assert.equal((await act("status")).state, "stopping");
  child.emit("close");
  assert.equal((await act("status")).state, "stopped");
  const attempt = { size: 1, skill: "ground", frames: [{ t: 0 }] };
  pending.resolve(attempt);
  assert.deepEqual(await preview, { attempt });
  assert.equal((await act("preview/2/wall")).state, "error");
});

test("blocked sessions preserve an actionable reason and can be retried explicitly", async () => {
  const run = watchCommands(assert.fail, controller);
  const child = controller();
  let started = 0;
  const launch = watchCommands(assert.fail, () => {
    if (++started > 1) throw Error("private path");
    return child;
  });
  const command = parseWatchRoute("/watch/game/3/air_dribble");
  await launch(command);
  child.stdout.write('WATCH {"state":"blocked","message":"Leave LAN"}\n');
  child.emit("close");
  assert.equal((await launch({ action: "status" })).message, "Leave LAN");
  assert.equal((await launch(command)).state, "error");
  assert.equal((await run({ action: "status" })).state, "idle");
});
