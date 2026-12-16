import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { getAsset } from "node:sea";
import { isPackagedRuntime, resolveRuntimePath } from "./runtimePaths";

function ensureDirectory(dir: string) {
  try {
    fs.mkdirSync(dir, { mode: 0o700 });
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== "EEXIST") throw error;
  }
  // lstat rejects a symlink or Windows junction even if it points to a directory.
  if (!fs.lstatSync(dir).isDirectory()) throw new Error("Unsafe training asset directory.");
}

function verifyFile(file: string, bytes: Buffer) {
  const invalid = new Error("Training asset differs from the packaged copy.");
  const stat = fs.lstatSync(file);
  if (!stat.isFile() || stat.nlink !== 1 || stat.size !== bytes.length) throw invalid;
  const fd = fs.openSync(file, fs.constants.O_RDONLY | (fs.constants.O_NOFOLLOW ?? 0));
  try {
    const actual = fs.fstatSync(fd);
    if (actual.dev !== stat.dev || actual.ino !== stat.ino || actual.size !== bytes.length ||
        actual.nlink !== 1 || !fs.readFileSync(fd).equals(bytes)) throw invalid;
  } finally {
    fs.closeSync(fd);
  }
}

// Only the child process needs a file on disk. The worker runs from the
// embedded source, independent of the replaceable Prisma Studio assets.
export function trainingAssets(): { code: string; reader: string; version: string } {
  if (!isPackagedRuntime()) throw new Error("Training assets require the packaged runtime.");
  const code = getAsset("training/worker.cjs", "utf8");
  const binary = Buffer.from(getAsset("training/reader.exe"));
  const licenses = Buffer.from(getAsset("training/licenses.txt"));
  if (!code.trim() || !binary.length || !licenses.length) throw new Error("Incomplete training assets.");

  const version = createHash("sha256").update(code).update(binary).digest("hex");
  const base = resolveRuntimePath(".norm-internal", "training");
  const directory = path.join(base, version);
  const reader = path.join(directory, "reader.exe");
  if (!fs.lstatSync(resolveRuntimePath()).isDirectory()) throw new Error("Unsafe training runtime root.");
  ensureDirectory(path.dirname(base));
  ensureDirectory(base);

  // Publish both files together. A failed write cannot leave a partial
  // executable under the path used by the worker or replace a prior build.
  if (!fs.lstatSync(directory, { throwIfNoEntry: false })) {
    const stage = fs.mkdtempSync(path.join(base, ".stage-"));
    try {
      fs.writeFileSync(path.join(stage, "licenses.txt"), licenses, { flag: "wx", mode: 0o600 });
      fs.writeFileSync(path.join(stage, "reader.exe"), binary, { flag: "wx", mode: 0o700 });
      fs.renameSync(stage, directory);
    } catch (error) {
      fs.rmSync(stage, { force: true, recursive: true });
      // A concurrent startup can publish the same files first. Check the
      // result with the same byte comparisons used on every later startup.
      if (!fs.lstatSync(directory, { throwIfNoEntry: false })) throw error;
    }
  }
  if (!fs.lstatSync(directory).isDirectory()) throw new Error("Unsafe training asset directory.");
  verifyFile(path.join(directory, "licenses.txt"), licenses);
  verifyFile(reader, binary);
  return { code, reader, version };
}
