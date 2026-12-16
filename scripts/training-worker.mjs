import { EventEmitter } from "node:events";
import fs from "node:fs";
import path from "node:path";
import { parentPort, workerData } from "node:worker_threads";
import { importProReplays, trainingDirectoryAvailable } from "./training-import.mjs";
import { isTrainingRejection, prepareProReplay } from "../src/runtime/prepareTrainingReplay.ts";

// The host authorizes each write and owns the connection. Replay bytes,
// filenames and participant information never cross this message channel.
const { dropRoot, checkpoint, reader, sources = [], version, interval = 20_000 } = workerData;
const roots = [dropRoot, ...sources];
const offline = new Set();
const signals = new EventEmitter();
let stopped = false, timer, pending;
function request(type, records) {
  return new Promise((resolve, reject) => {
    if (stopped || pending) return reject(new Error("Training unavailable."));
    pending = { resolve, reject };
    parentPort.postMessage({ type, records });
  });
}
parentPort.on("message", message => {
  if (message.type === "stop") {
    stopped = true;
    clearTimeout(timer);
    signals.emit("SIGINT");
    pending?.reject(new Error("Stopped."));
    pending = undefined;
    parentPort.close();
    return;
  }
  if (!pending) return;
  if (message.type === "result") pending.resolve(message.value);
  else pending.reject(new Error("Training unavailable."));
  pending = undefined;
});
const runtime = {
  isTrainingRejection, prepareProReplay,
  openTrainingPool: () => ({}),
  trainingCheckpointKey: () => request("open"),
  saveProReplayBatch: (_, records) => request("save", records),
};
const stamp = info => info ? [info.dev, info.ino, info.size, info.mtimeNs, info.ctimeNs].join("/") : "";
const log = text => { if (!stopped) parentPort.postMessage({ type: "log", text }); };
let previous = new Map();

async function scan() {
  if (stopped) return;
  const current = new Map(), metadata = new Map();
  let ready = false;
  // Wait for two unchanged observations. A recently copied ZIP may retain
  // its original modification time, so testing its age alone is insufficient.
  function eligible(file, info) {
    const id = process.platform === "win32" ? file.toLowerCase() : file;
    if (current.has(id)) return false;
    let key = stamp(info);
    if (!/\.zip$/i.test(file)) {
      const dir = path.dirname(file);
      if (!metadata.has(dir)) metadata.set(dir, ["metadata.json", "metadata.jsonl"].map(name =>
        stamp(fs.lstatSync(path.join(dir, name), { bigint: true, throwIfNoEntry: false }))).join("/"));
      key += "/" + metadata.get(dir);
    }
    const old = previous.get(id);
    const stable = old?.key === key;
    const done = stable && old.done;
    current.set(id, { key, done });
    if (!stable || done) return false;
    if (!ready) log("Reading new training replays.");
    ready = true;
    return true;
  }
  let success = true;
  for (const [index, root] of roots.entries()) {
    if (stopped) return;
    const label = index ? "Additional folder " + index : "Replay Training";
    if (!trainingDirectoryAvailable(root)) {
      if (!offline.has(root)) log(label + " unavailable. Norm will retry automatically.");
      offline.add(root);
      continue;
    }
    if (offline.delete(root)) log(label + " available again.");
    try {
      // Each explicit directory is its own boundary. The same checkpoint
      // and game identities apply across all of them, including the inbox.
      const code = await importProReplays([root], {
        build: () => reader, checkpoint, dropRoot: root, eligible, load: () => runtime, log, signals, version,
      });
      if (code !== 0) {
        success = false;
        break;
      }
    } catch {
      success = false;
      log(label + " could not be scanned. Retrying automatically.");
    }
  }
  if (stopped) return;
  if (success) {
    for (const [name, state] of current) {
      if (state.key === previous.get(name)?.key) state.done = true;
    }
  }
  previous = current;
  timer = setTimeout(scan, success ? interval : Math.max(interval, 300_000));
}
void scan();
