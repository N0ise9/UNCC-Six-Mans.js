import fs from "node:fs";
import path from "node:path";

export const sourcesFile = "Sources.txt";

const template = [
  "# Norm replay training folders",
  "# List one full folder path per line. Spaces are fine. Lines starting with # are ignored.",
  "# To use an example, remove the leading # and change the path to your folder.",
  "#",
  "# D:\\Rocket League\\Training Replays",
  "# E:\\Datasets\\SSL Replays",
  "# F:\\RLCS Replays",
  "#",
  "# Use dedicated folders for high-level matches. Norm also scans their subfolders.",
  "# Leave ZIP files compressed. Norm reads them in place and keeps the originals.",
  "# Save this file to apply changes. Replay Training stays active automatically.",
  "",
  "",
].join("\r\n");

function includes(root: string, directory: string) {
  const rel = path.relative(root, directory);
  return !path.isAbsolute(rel) && rel !== ".." && !rel.startsWith(".." + path.sep);
}

export function parseTrainingSources(text: string, dropRoot: string) {
  const sources: string[] = [];
  const invalid: number[] = [];
  for (const [index, raw] of text.split(/\r\n?|\n/).entries()) {
    const line = raw.trim();
    if (!line || line.startsWith("#")) continue;
    const value = line.replace(/^"(.+)"$/, "$1");
    // A drive-relative path depends on the launcher's working directory.
    // Only accept explicit directories. Do not expand variables or shell syntax.
    const absolute = process.platform === "win32" ? /^[a-z]:[\\/]/i.test(value) &&
      !/[<>:"|?*]/.test(value.slice(2)) : path.isAbsolute(value);
    const dir = absolute ? path.resolve(value) : "";
    if (!dir || /\p{Cc}/u.test(value) || dir === path.parse(dir).root) {
      invalid.push(index + 1);
      continue;
    }
    if (includes(dropRoot, dir) || sources.some(existing => includes(existing, dir))) continue;
    // The parent covers any previously listed subdirectories.
    for (let i = sources.length - 1; i >= 0; i--) {
      if (includes(dir, sources[i])) sources.splice(i, 1);
    }
    sources.push(dir);
  }
  return { invalid, sources };
}

// Only the bot's own drop folder supplies configuration. Never open a
// Sources.txt from a listed folder, subfolder or archive.
export function readTrainingSources(dropRoot: string) {
  const file = path.join(dropRoot, sourcesFile);
  const stat = fs.lstatSync(file, { throwIfNoEntry: false });
  if (!stat) {
    fs.writeFileSync(file, template, { flag: "wx", mode: 0o600 });
    return { invalid: [], sources: [] };
  }
  if (!stat.isFile() || stat.nlink !== 1 || stat.size > 65536) throw new Error("Invalid Sources.txt.");
  const fd = fs.openSync(file, fs.constants.O_RDONLY | (fs.constants.O_NOFOLLOW ?? 0));
  try {
    const now = fs.fstatSync(fd);
    if (stat.dev !== now.dev || stat.ino !== now.ino || stat.size !== now.size || !now.isFile())
      throw new Error("Sources.txt changed during read.");
    const text = new TextDecoder("utf-8", { fatal: true }).decode(fs.readFileSync(fd));
    return parseTrainingSources(text, dropRoot);
  } finally {
    fs.closeSync(fd);
  }
}
