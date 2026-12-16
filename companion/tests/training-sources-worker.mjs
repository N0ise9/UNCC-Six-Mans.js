import assert from "node:assert/strict";
import { on, once } from "node:events";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { Worker } from "node:worker_threads";
import { buildTrainingWorker } from "../../scripts/build-replay-reader.mjs";

const project = fileURLToPath(new URL("../../", import.meta.url));

// Run the actual bundle, replacing only the child decoder inside this worker.
// Each synthetic replay contains a distinct marker. Reader exit 4 is a normal
// permanent rejection, so the real checkpoint logic runs without a DB write.
const stubReader = `
  require("node:child_process").execFile = (_reader, [file], _options, callback) => {
    const marker = require("node:fs").readFileSync(file, "utf8");
    require("node:worker_threads").parentPort.postMessage({ type: "probe", marker });
    setImmediate(() => callback({ code: 4 }, Buffer.alloc(0)));
    return { stdin: new (require("node:stream").PassThrough)() };
  };
`;

function snapshot(dir) {
  return fs.readdirSync(dir).sort().map(name => {
    const file = path.join(dir, name);
    const info = fs.lstatSync(file, { bigint: true });
    const contents = info.isSymbolicLink() ? fs.readlinkSync(file)
      : info.isDirectory() ? snapshot(file) : fs.readFileSync(file, "utf8");
    return [name, info.mtimeNs, contents];
  });
}

test("bundled worker reads local and approved external folders and detects a returning drive", async t => {
  const root = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), "norm-sources-"));
  const dropRoot = path.join(root, "Replay Training");
  const external = path.join(root, "Private external library");
  const offline = path.join(root, "Private offline drive");
  const unlisted = path.join(root, "Private unlisted");
  const link = path.join(root, "Private junction");
  const checkpoint = path.join(root, "internal", "progress.sqlite");
  let worker;
  t.after(async () => {
    await worker?.terminate();
    fs.rmSync(root, { recursive: true, force: true, maxRetries: 3 });
  });

  function replay(folder, marker) {
    fs.mkdirSync(folder, { recursive: true });
    fs.writeFileSync(path.join(folder, "Private match.replay"), marker);
  }
  replay(dropRoot, "original");
  replay(path.join(external, "Season one"), "external");
  replay(unlisted, "nested Sources.txt");
  fs.writeFileSync(path.join(external, "Sources.txt"), unlisted + "\n");
  const target = path.join(root, "Private link target");
  replay(path.join(target, "games"), "linked");
  const kind = process.platform === "win32" ? "junction" : "dir";
  fs.symlinkSync(target, link, kind);
  fs.symlinkSync(target, path.join(external, "Private nested link"), kind);
  const sources = [external, offline, path.join(link, "games"), path.join(external, "Season one")];
  const before = [external, unlisted, target].map(snapshot);

  worker = new Worker(stubReader + await buildTrainingWorker(project), {
    eval: true, execArgv: [],
    env: { SystemRoot: process.env.SystemRoot, TEMP: root, TMP: root, TMPDIR: root },
    workerData: {
      dropRoot, sources, checkpoint, interval: 30, version: "test", reader: path.join(root, "unused-reader"),
    },
  });
  const signal = AbortSignal.timeout(10_000);
  const messages = on(worker, "message", { signal });
  const logs = [];
  async function readUntilChecked(count) {
    const markers = [];
    for (;;) {
      const { value: [message] } = await messages.next();
      if (message.type === "open") {
        worker.postMessage({ type: "result", value: "synthetic-checkpoint-key" });
      } else if (message.type === "probe") {
        markers.push(message.marker);
      } else {
        assert.equal(message.type, "log", "No training records should reach the host");
        assert.doesNotMatch(message.text, /norm-sources-|Private |Season one|\.replay\b/i);
        logs.push(message.text);
        if (markers.length >= count && /\bchecked [1-9]\d*\b/.test(message.text)) return markers.sort();
      }
    }
  }
  assert.deepEqual(await readUntilChecked(2), ["external", "original"]);
  assert.equal(logs.filter(text => text.startsWith("Additional folder 2 unavailable")).length, 1);
  assert.ok(logs.some(text => text.startsWith("Additional folder 3 unavailable")), "Junction ancestor blocked");
  assert.ok(!fs.existsSync(offline), "An unavailable source must not be created by the scanner");
  replay(offline, "returned");
  const reconnected = snapshot(offline);
  assert.deepEqual(await readUntilChecked(1), ["returned"]);
  assert.equal(logs.filter(text => text.startsWith("Additional folder 2 available again")).length, 1);

  const exited = once(worker, "exit", { signal });
  worker.postMessage({ type: "stop" });
  assert.deepEqual(await exited, [0]);
  await messages.return();
  assert.deepEqual([external, unlisted, target].map(snapshot), before);
  assert.deepEqual(snapshot(offline), reconnected);
  assert.ok(fs.existsSync(checkpoint));
});
