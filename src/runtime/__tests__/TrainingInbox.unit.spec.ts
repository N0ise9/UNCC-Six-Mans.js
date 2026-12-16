import { EventEmitter } from "node:events";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import type { Worker } from "node:worker_threads";
import type { Pool } from "pg";
import { TrainingInbox } from "../TrainingInbox";
import { parseTrainingSources, readTrainingSources } from "../trainingSources";
import { checkTrainingStorage, saveProReplayBatch, TrainingStorageLimit, type LabeledGame } from "../proReplayImport";

const turn = () => new Promise(resolve => setImmediate(resolve));
const pool = (query: jest.Mock) => ({ query }) as unknown as Pick<Pool, "query">;
const available = { rows: [{ db_bytes: 500_000_000, library_bytes: 500_000 }] };

describe("training inbox", () => {
  let home: string, folder: string;
  let inbox: TrainingInbox;
  beforeEach(() => {
    home = fs.mkdtempSync(path.join(os.tmpdir(), "norm-inbox-"));
    folder = path.join(home, "Replay Training");
    jest.spyOn(console, "info").mockImplementation(() => {});
    jest.spyOn(console, "warn").mockImplementation(() => {});
  });
  afterEach(async () => {
    await inbox?.dispose();
    jest.restoreAllMocks();
    fs.rmSync(home, { force: true, recursive: true });
  });

  function fixture() {
    let enabled = false;
    const worker = Object.assign(new EventEmitter(), {
      postMessage: jest.fn(({ type }) => { if (type === "stop") worker.emit("exit", 0); }),
    });
    const query = jest.fn().mockResolvedValue(available);
    const spawn = jest.fn(() => worker as unknown as Worker);
    const prepare = jest.fn(async () => ({ code: "", reader: "", version: "" }));
    inbox = new TrainingInbox(() => enabled, () => pool(query), folder, prepare, spawn);
    const enable = (value: boolean) => { enabled = value; inbox.refresh(); };
    return { enable, prepare, query, spawn, worker };
  }

  it("starts once after enablement, handles a live disable and never deletes the original files", async () => {
    const { enable, prepare, query, spawn, worker } = fixture();
    inbox.start();
    expect(fs.existsSync(folder)).toBe(false);
    enable(true);
    expect(fs.statSync(folder).isDirectory()).toBe(true);
    expect(prepare).not.toHaveBeenCalled();
    const file = path.join(folder, "games.zip");
    fs.writeFileSync(file, "untouched");
    inbox.refresh();
    inbox.refresh();
    await turn();
    expect(spawn).toHaveBeenCalledTimes(1);
    worker.emit("message", { type: "open" });
    await turn();
    expect(worker.postMessage).toHaveBeenCalledWith({ type: "result", value: expect.stringMatching(/^[a-f0-9]{64}$/) });
    enable(false);
    expect(worker.postMessage).toHaveBeenCalledWith({ type: "stop" });
    query.mockClear();
    worker.emit("message", { type: "save", records: [{}] });
    await turn();
    expect(query).not.toHaveBeenCalled();
    expect(fs.readFileSync(file, "utf8")).toBe("untouched");
    expect(spawn).toHaveBeenCalledTimes(1);
  });

  it("does not start a pending worker after the last opted-in server disables stats", async () => {
    const { enable, spawn } = fixture();
    inbox.start();
    enable(true);
    fs.writeFileSync(path.join(folder, "games.zip"), "fixture");
    inbox.refresh();
    enable(false);
    await turn();
    expect(spawn).not.toHaveBeenCalled();
  });

  it("refuses a junction in place of the inbox", () => {
    const { enable, prepare } = fixture();
    const other = path.join(home, "other");
    fs.mkdirSync(other);
    fs.symlinkSync(other, folder, process.platform === "win32" ? "junction" : "dir");
    inbox.start();
    enable(true);
    expect(prepare).not.toHaveBeenCalled();
  });

  it("writes commented examples only while enabled and preserves edits across restarts", async () => {
    const { enable, prepare } = fixture();
    const file = path.join(folder, "Sources.txt");
    inbox.start();
    expect(fs.existsSync(file)).toBe(false);
    enable(true);
    const text = fs.readFileSync(file, "utf8");
    expect(text).toContain("# D:\\Rocket League\\Training Replays");
    expect(text).toContain("# E:\\Datasets\\SSL Replays");
    expect(parseTrainingSources(text, folder)).toEqual({ invalid: [], sources: [] });
    expect(prepare).not.toHaveBeenCalled();
    const custom = "# my own instructions\r\n";
    fs.writeFileSync(file, custom);
    await inbox.dispose();
    inbox.start();
    expect(fs.readFileSync(file, "utf8")).toBe(custom);
    enable(false);
    fs.unlinkSync(file);
    inbox.refresh();
    expect(fs.existsSync(file)).toBe(false);
    enable(true);
    expect(fs.readFileSync(file, "utf8")).toBe(text);
  });

  it("normalizes quoted paths, ignores comments and nested repeats, and rejects relative paths", () => {
    const parent = path.join(home, "Replay library");
    const extra = path.join(home, "More games #2");
    const lines = ["\uFEFF  # ignored", " \t", "relative", path.parse(home).root, path.join(parent, "inside"),
      ' "' + parent + '" ', extra, folder, path.join(folder, "part"), extra + path.sep];
    if (process.platform === "win32") lines.push(extra.toUpperCase());
    expect(parseTrainingSources(lines.join("\r\n"), folder)).toEqual({ invalid: [3, 4], sources: [parent, extra] });
  });

  it("reloads the source list, skips cosmetic edits and stops scanning a removed drive", async () => {
    const { enable, spawn, worker } = fixture();
    const file = path.join(folder, "Sources.txt");
    const drive = path.join(home, "Training archives");
    inbox.start();
    enable(true);
    fs.writeFileSync(file, drive);
    inbox.refresh();
    await turn();
    expect(spawn).toHaveBeenCalledWith(folder, expect.anything(), [drive]);
    expect(fs.existsSync(drive)).toBe(false);
    fs.writeFileSync(file, "# Another comment\n\n" + drive + path.sep);
    inbox.refresh();
    await turn();
    expect(worker.postMessage).not.toHaveBeenCalled();
    fs.writeFileSync(file, "# no extra folders");
    inbox.refresh();
    await turn();
    expect(worker.postMessage).toHaveBeenCalledWith({ type: "stop" });
    expect(spawn).toHaveBeenCalledTimes(1);
    fs.writeFileSync(path.join(folder, "local.zip"), "sample");
    inbox.refresh();
    await turn();
    expect(spawn).toHaveBeenLastCalledWith(folder, expect.anything(), []);
  });

  it("never treats a linked file as the host folder list", () => {
    fs.mkdirSync(folder);
    const target = path.join(home, "other.txt");
    fs.writeFileSync(target, home);
    fs.linkSync(target, path.join(folder, "Sources.txt"));
    expect(() => readTrainingSources(folder)).toThrow(/Invalid Sources/);
    expect(fs.readFileSync(target, "utf8")).toBe(home);
  });

  it("checks current stats enablement again after waiting for storage information", async () => {
    const query = jest.fn().mockResolvedValue(available);
    const records = [{ source: "ssl", at: 0 }] as LabeledGame[];
    await expect(saveProReplayBatch(pool(query), records, () => false)).rejects.toThrow(/disabled/);
    expect(query).toHaveBeenCalledTimes(1);
  });

  it("stops before either budget, including indexes and room for the next batch", async () => {
    for (const sizes of [
      { db_bytes: 14 * 1024 ** 3 - 1, library_bytes: 1 },
      { db_bytes: 3 * 1024 ** 3, library_bytes: 2 * 1024 ** 3 - 1 },
      { db_bytes: 3 * 1024 ** 3, library_bytes: 2 * 1024 ** 3 - 10 * 1024 ** 2 },
      { db_bytes: null, library_bytes: 3 },
    ]) {
      const query = jest.fn().mockResolvedValue({ rows: [sizes] });
      await expect(checkTrainingStorage(pool(query), 1024 ** 2)).rejects.toBeInstanceOf(TrainingStorageLimit);
      expect(query).toHaveBeenCalledTimes(1);
    }
  });
});
