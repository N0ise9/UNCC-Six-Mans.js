import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { builds, runtimeReceipt } from "../../scripts/practice-versions.mjs";
import { practiceReader } from "../../scripts/practice-summary.mjs";

const sha = (text) => createHash("sha256").update(text).digest("hex");
const keys = ["driver", "mechanics", "tactics", "replays", "reporting"];

test("report only changed driver components as pending and keep model versions independent", (t) => {
  const tmp = fs.mkdtempDisposableSync(path.join(os.tmpdir(), "norm-build-"));
  t.after(() => tmp.remove());
  const manifest = {}, components = {};
  const write = (name, bytes) => fs.writeFileSync(path.join(tmp.path, name), bytes);
  for (const name of keys) {
    const files = [name + ".py", name + "_rules.py"];
    manifest[name] = files;
    for (const file of files) write(file, file + "\r\n");
    components[name] = sha(files.map((file) => file + ":" + sha(file + "\r\n")).join("\n"));
  }
  write("components.json", JSON.stringify(manifest));
  const view = builds(tmp.path);
  const replay = sha("replay");
  const sim = { revision: "a".repeat(32), metrics: { updates: 300, drills: 15 } };
  const car = runtimeReceipt({ pid: 52, started: Date.now(), components, replays: replay });
  const ready = view(car, sim, sim, replay);
  assert.equal(ready.live, ready.ready);
  assert.ok(ready.components.every((c) => c.status === "current"));
  write("mechanics_rules.py", "changed steering");
  const changed = view(car, sim, { ...sim, revision: "b".repeat(32) }, sha("new"));
  assert.equal(changed.live, ready.live);
  assert.notEqual(changed.ready, ready.ready);
  assert.deepEqual(changed.components.filter((c) => c.status === "spawn").map((c) => c.key), ["mechanics"]);
  assert.notEqual(changed.simulation.live, changed.simulation.ready);
  assert.notEqual(changed.replays.live, changed.replays.ready);
  fs.unlinkSync(path.join(tmp.path, "tactics.py"));
  const missing = view(car, sim, sim, replay);
  assert.equal(missing.ready, null);
  assert.equal(missing.components[2].status, "unknown");
  assert.ok(view(null, sim, sim, null).components.every((c) => c.status === "unknown"));
  assert.ok(view(null, null, sim, null).components.every((c) => c.status === "offline"));
});

test("runtime data uses short hashes and never associates a previous driver receipt with a new car", (t) => {
  const tmp = fs.mkdtempDisposableSync(path.join(os.tmpdir(), "norm-runtime-"));
  t.after(() => tmp.remove());
  const home = path.join(tmp.path, "Norm Practice");
  fs.mkdirSync(home);
  const write = (name, data) => fs.writeFileSync(path.join(home, name + ".json"), JSON.stringify(data));
  const replay = { version: 1, library: 10, local: 2, models: {} };
  write("replays", replay);
  write("driver", { version: 1, pid: 45, updates: 24, drills: 3 });
  write("runtime", { version: 1, pid: 50, started: Date.now(), replays: sha(JSON.stringify(replay)),
    components: { tactics: "secret", driver: sha("secret"), private: "unknown" } });
  let running = true;
  const read = practiceReader(path.join(tmp.path, "study"), () => running);
  const data = read();
  assert.equal(data.versions.active, true);
  assert.equal(data.versions.live, null);
  assert.equal(data.versions.simulation.live, null);
  assert.equal(data.driver.active, false);
  assert.ok(data.versions.replays.live && data.versions.replays.live === data.versions.replays.ready);
  assert.doesNotMatch(JSON.stringify(data.versions), /secret|private|pid|[0-9a-f]{64}/);
  running = false;
  assert.equal(read().versions.active, false);
  assert.equal(read().versions.replays.live, null);
});
