import { createHash } from "node:crypto";
import fs from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { Worker } from "node:worker_threads";
import type { Pool } from "pg";
import {
  checkTrainingStorage, saveProReplayBatch, trainingCheckpointKey, TrainingStorageLimit, type LabeledGame,
} from "./proReplayImport";
import { getPackagedExecutableDirectory, isPackagedRuntime, resolveRuntimePath } from "./runtimePaths";
import { trainingAssets } from "./trainingAssets";
import { readTrainingSources, sourcesFile } from "./trainingSources";

type Database = Pick<Pool, "query">;
type Message = { type: "open" } | { type: "save"; records: LabeledGame[] } | { type: "log"; text: string };
type Assets = ReturnType<typeof trainingAssets>;

async function assets(): Promise<Assets> {
  if (isPackagedRuntime()) return trainingAssets();
  // Local source runs use the same worker bundle as the portable host.
  const project = process.cwd();
  const tools = createRequire(__filename)(path.join(project, "scripts", "build-replay-reader.mjs"));
  const code: string = await tools.buildTrainingWorker(project);
  const reader: string = tools.buildTrainingReader(project);
  const version = createHash("sha256").update(code).update(fs.readFileSync(reader)).digest("hex");
  return { code, reader, version };
}

function launch(dropRoot: string, { code, reader }: Assets, sources: string[]) {
  const checkpoint = resolveRuntimePath(".norm-internal", "training", "progress.sqlite");
  // Asset extraction also fingerprints the scheduler. Import receipts only
  // depend on the verified decoder and the analysis bundled with the worker.
  const version = createHash("sha256").update(fs.readFileSync(reader)).digest("hex");
  const env: NodeJS.ProcessEnv = {};
  for (const key of ["SystemRoot", "TEMP", "TMP", "TMPDIR"]) {
    if (process.env[key]) env[key] = process.env[key];
  }
  return new Worker(code, {
    env, eval: true, execArgv: [], name: "Replay training",
    workerData: { checkpoint, dropRoot, reader, sources, version },
  });
}

export class TrainingInbox {
  private timer?: NodeJS.Timeout;
  private worker?: Worker;
  private starting?: Promise<void>;
  private stopping?: Promise<void>;
  private write?: Promise<void>;
  private nextWarning = 0;
  private nextAttempt = 0;
  private sources: string[] = [];

  constructor(
    private readonly enabled: () => boolean,
    private readonly database: () => Database | undefined,
    private readonly root = path.join(isPackagedRuntime() ? getPackagedExecutableDirectory() : resolveRuntimePath(),
      "Replay Training"),
    private readonly prepare = assets,
    private readonly spawn = launch
  ) {}

  start(): void {
    if (this.timer) return;
    this.timer = setInterval(() => this.refresh(), 20000);
    this.timer.unref();
    this.refresh();
  }

  private warn(text: string): void {
    if (Date.now() < this.nextWarning) return;
    this.nextWarning = Date.now() + 300000;
    console.warn("[Replay training] " + text);
  }

  private active(): boolean {
    try { return !!this.timer && this.enabled(); }
    catch { return false; }
  }

  refresh(): void {
    if (!this.active()) return this.pause();
    try {
      const stat = fs.lstatSync(this.root, { throwIfNoEntry: false });
      if (!stat) {
        fs.mkdirSync(this.root, { mode: 0o700 });
        console.info("[Replay training] Add ZIPs or replays to Replay Training, or list folders in Sources.txt.");
      } else if (!stat.isDirectory()) throw new Error("Invalid training folder.");
      // Read only a small local text file here. The worker probes other drives.
      let sources: string[] = [];
      try {
        const config = readTrainingSources(this.root);
        sources = config.sources;
        if (config.invalid.length)
          this.warn("Expected a full folder path in Sources.txt on line " + config.invalid[0] + ".");
      } catch {
        this.warn("Cannot read Sources.txt. Check that it is a regular UTF-8 text file under 64 KiB.");
      }
      if (sources.length !== this.sources.length || sources.some((s, i) => s !== this.sources[i])) {
        this.sources = sources;
        if (this.worker) {
          // A ZIP scan can last hours. Stop it promptly if the operator
          // removes its source. Confirmed entries resume from the checkpoint.
          this.pause();
          void this.stopping?.then(() => this.refresh());
        }
      }
      if (!this.database()) return this.pause();
      if (this.starting || this.stopping || this.worker || Date.now() < this.nextAttempt) return;
      // Do not build or extract any tools for an empty inbox.
      if (!sources.length) {
        const folder = fs.opendirSync(this.root);
        try {
          const first = folder.readSync();
          if (!first || (first.name.toLowerCase() === sourcesFile.toLowerCase() && !folder.readSync())) return;
        } finally { folder.closeSync(); }
      }
      this.starting = this.begin().finally(() => { this.starting = undefined; });
    } catch {
      this.pause();
      this.warn("Check that Replay Training is a writable folder beside the bot.");
    }
  }

  private async begin(): Promise<void> {
    try {
      const tools = await this.prepare();
      if (!this.active() || !this.database() || this.stopping || !fs.lstatSync(this.root).isDirectory()) return;
      const worker = this.spawn(this.root, tools, this.sources);
      this.worker = worker;
      worker.on("message", (message: Message) => {
        if (this.worker !== worker) return;
        if (message.type === "log") {
          console.info("[Replay training] " + message.text);
          return;
        }
        this.write = this.handle(worker, message);
      });
      worker.on("error", () => this.warn("The training worker stopped. Norm will retry automatically."));
      worker.once("exit", () => {
        if (this.worker === worker) {
          this.worker = undefined;
          this.nextAttempt = Date.now() + 60000;
        }
      });
    } catch {
      this.nextAttempt = Date.now() + 60000;
      this.warn("Could not start the replay reader. Check the training assets and folder permissions.");
    }
  }

  private async handle(worker: Worker, message: Exclude<Message, { type: "log" }>): Promise<void> {
    try {
      const db = this.database();
      if (!db || !this.active()) return this.pause();
      let value: string | boolean[];
      if (message.type === "open") {
        await checkTrainingStorage(db);
        value = await trainingCheckpointKey(db);
      } else {
        if (!Array.isArray(message.records) || message.records.length > 32) throw new Error("Invalid batch.");
        value = await saveProReplayBatch(db, message.records, () => this.worker === worker && this.active());
      }
      if (this.worker === worker) worker.postMessage({ type: "result", value });
    } catch (error) {
      if (this.worker !== worker) return;
      this.warn(error instanceof TrainingStorageLimit
        ? "Paused at the 2 GiB training or 14 GiB database budget. Progress is saved."
        : "Check the training table and database access. Progress is saved.");
      worker.postMessage({ type: "error" });
    }
  }

  private pause(): void {
    const worker = this.worker;
    if (!worker) return;
    this.worker = undefined;
    this.stopping = new Promise<void>(resolve => {
      const timeout = setTimeout(() => { void worker.terminate(); }, 5000);
      worker.once("exit", () => { clearTimeout(timeout); resolve(); });
      worker.postMessage({ type: "stop" });
    }).finally(() => { this.stopping = undefined; });
  }

  async dispose(): Promise<void> {
    clearInterval(this.timer);
    this.timer = undefined;
    this.pause();
    await Promise.all([this.starting, this.stopping, this.write]);
  }
}
