import { createHash } from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { getAsset } from "node:sea";
import { isPackagedRuntime, resolveRuntimePath } from "../runtimePaths";
import { trainingAssets } from "../trainingAssets";

jest.mock("node:sea", () => ({ getAsset: jest.fn() }));
jest.mock("../runtimePaths", () => ({ isPackagedRuntime: jest.fn(), resolveRuntimePath: jest.fn() }));

describe("trainingAssets", () => {
  let root: string;
  let assets: Record<string, Buffer>;

  beforeEach(() => {
    root = fs.mkdtempSync(path.join(os.tmpdir(), "norm-training-assets-"));
    assets = {
      "training/worker.cjs": Buffer.from("module.exports = 'café';"),
      "training/reader.exe": Buffer.from([77, 90, 0, 127, 255]),
      "training/licenses.txt": Buffer.from("Reader and worker notices"),
    };
    jest.mocked(isPackagedRuntime).mockReturnValue(true);
    jest.mocked(resolveRuntimePath).mockImplementation((...parts) => path.resolve(root, ...parts));
    (getAsset as jest.Mock).mockImplementation((key: string, encoding?: BufferEncoding) =>
      encoding ? assets[key].toString(encoding) : Uint8Array.from(assets[key]).buffer);
  });

  afterEach(() => {
    jest.clearAllMocks();
    fs.rmSync(root, { force: true, recursive: true });
  });

  it("keeps worker code in memory and verifies both extracted files on reuse", () => {
    const { code, reader, version } = trainingAssets();
    const dir = path.join(root, ".norm-internal", "training", version);
    expect(code).toEqual("module.exports = 'café';");
    expect(version).toBe(createHash("sha256").update(code).update(assets["training/reader.exe"]).digest("hex"));
    expect(reader).toBe(path.join(dir, "reader.exe"));
    expect(fs.readdirSync(dir).sort()).toEqual(["licenses.txt", "reader.exe"]);
    expect(fs.readFileSync(reader)).toEqual(assets["training/reader.exe"]);
    expect(fs.readFileSync(path.join(dir, "licenses.txt"))).toEqual(assets["training/licenses.txt"]);
    const stat = fs.statSync(reader);
    expect(trainingAssets()).toEqual({ code, reader, version });
    expect(fs.statSync(reader).mtimeMs).toBe(stat.mtimeMs);
    expect(fs.statSync(reader).ino).toBe(stat.ino);
  });

  it.each(["worker.cjs", "reader.exe"])("isolates versions when %s changes", (file) => {
    const initial = trainingAssets();
    const before = fs.readFileSync(initial.reader);
    assets["training/" + file] = Buffer.from("updated");
    const updated = trainingAssets();
    expect(updated.version).not.toBe(initial.version);
    expect(updated.reader).not.toBe(initial.reader);
    expect(fs.readFileSync(initial.reader)).toEqual(before);
  });

  it.each(["reader.exe", "licenses.txt"])("refuses to trust or overwrite altered %s", (file) => {
    const dir = path.dirname(trainingAssets().reader);
    const changed = Buffer.alloc(assets["training/" + file].length, 88);
    fs.writeFileSync(path.join(dir, file), changed);
    expect(trainingAssets).toThrow(/differs/);
    expect(fs.readFileSync(path.join(dir, file))).toEqual(changed);
  });

  it("refuses a linked parent before writing into it", () => {
    const dir = path.join(root, "other");
    fs.mkdirSync(dir);
    fs.symlinkSync(dir, path.join(root, ".norm-internal"), process.platform === "win32" ? "junction" : "dir");
    expect(trainingAssets).toThrow(/Unsafe/);
    expect(fs.readdirSync(dir)).toEqual([]);
  });

  it("rejects a second hard link even if the executable bytes match", () => {
    const { reader } = trainingAssets();
    fs.linkSync(reader, path.join(root, "link"));
    expect(trainingAssets).toThrow(/differs/);
  });

  it("does not extract in development or with missing assets", () => {
    jest.mocked(isPackagedRuntime).mockReturnValueOnce(false);
    expect(trainingAssets).toThrow(/packaged/);
    expect(getAsset).not.toHaveBeenCalled();
    assets["training/reader.exe"] = Buffer.alloc(0);
    expect(trainingAssets).toThrow(/Incomplete/);
    expect(fs.readdirSync(root)).toEqual([]);
  });
});
