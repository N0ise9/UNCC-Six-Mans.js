import { EventEmitter } from "node:events";
import { parentPort, workerData } from "node:worker_threads";
import { importProReplays, openCheckpoint, trainingDirectoryAvailable } from "./training-import.mjs";
import { checkpointVersion, priorWindowsVersion, trainingScan, watchTrainingFolder } from "./training-scan.mjs";
import { isTrainingRejection, prepareProReplay } from "../src/runtime/prepareTrainingReplay.ts";

// The host authorizes each write and owns the connection. Replay bytes,
// filenames and participant information never cross this message channel.
const { dropRoot, checkpoint, reader, sources = [], interval = 20_000 } = workerData;
const version = checkpointVersion(workerData.version, NORM_TRAINING_MODEL);
const roots = [dropRoot, ...sources];
const offline = new Set();
const watches = new Map();
const listings = new Map();
const signals = new EventEmitter();
let stopped = false, scanning = false, timer, pending;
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
    for (const watch of watches.values()) watch?.close();
    if (!scanning) cache?.close();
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
  async openTrainingPool() {
    // A pool can reconnect to a recreated library between polls. Never
    // acknowledge a write against receipts for a different target.
    if (!verified && await request("open") !== target) throw new Error("Training target changed.");
    verified = true;
    return {};
  },
  saveProReplayBatch: (_, records) => request("save", records),
};
const log = text => { if (!stopped) parentPort.postMessage({ type: "log", text }); };
let previous = new Map(), dirty = new Set(), cache, target, verified;

async function scan() {
  scanning = true;
  try { await poll(); }
  finally {
    scanning = false;
    if (stopped) cache?.close();
  }
}

async function poll() {
  if (stopped) return;
  const state = { previous, dirty, listings, settling: new Map(), visited: new Set() };
  dirty = new Set();
  verified = false;
  let ready = false;
  let success = true;
  for (const [index, root] of roots.entries()) {
    if (stopped) return;
    const label = index ? "Additional folder " + index : "Replay Training";
    if (!trainingDirectoryAvailable(root)) {
      watches.get(root)?.close();
      watches.delete(root);
      if (!offline.has(root)) log(label + " unavailable. Norm will retry automatically.");
      offline.add(root);
      continue;
    }
    const reconnected = offline.delete(root);
    if (reconnected) log(label + " available again.");
    try {
      if (!watches.has(root)) watches.set(root, watchTrainingFolder(root, directory => dirty.add(directory)));
      // Validate the database identity once per worker, even on a restart
      // that can skip the entire library. Keep idle polls local.
      if (!cache) {
        target = await request("open");
        cache = openCheckpoint(checkpoint, target, version, priorWindowsVersion);
        verified = true;
      }
      const pass = trainingScan(cache, root, reconnected ? { ...state, dirty: new Set(["*"]) } : state);
      function eligible(file, info, source) {
        if (!pass.eligible(file, info, source)) return false;
        if (!ready) log("Reading new training replays.");
        ready = true;
        return true;
      }
      // Each explicit directory is its own boundary. The same checkpoint
      // and game identities apply across all of them, including the inbox.
      const code = await importProReplays([root], {
        build: () => reader, dropRoot: root, eligible, load: () => runtime, log, scan: pass, signals,
      });
      if (code !== 0) {
        success = false;
        break;
      }
      if (!stopped) pass.finish();
    } catch {
      success = false;
      log(label + " could not be scanned. Retrying automatically.");
      if (!cache) break;
    }
  }
  if (stopped) return;
  if (!success) {
    cache?.close();
    cache = undefined;
    listings.clear();
    for (const directory of state.dirty) dirty.add(directory);
  }
  previous = state.settling;
  timer = setTimeout(scan, success ? interval : Math.max(interval, 300_000));
}
void scan();
