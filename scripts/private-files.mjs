import { spawnSync } from "node:child_process";
import { randomUUID } from "node:crypto";
import fs from "node:fs";

export function writeAtomic(file, contents, mode = 0o600) {
  const temp = file + "." + randomUUID() + ".tmp";
  try {
    fs.writeFileSync(temp, contents, { flag: "wx", mode });
    fs.renameSync(temp, file);
  } finally { fs.rmSync(temp, { force: true }); }
}

export function privateDirectory(dir) {
  fs.mkdirSync(dir, { recursive: true, mode: 0o700 });
  if (process.platform !== "win32") { fs.chmodSync(dir, 0o700); return; }
  const identity = spawnSync("whoami.exe", ["/user", "/fo", "csv", "/nh"], { encoding: "utf8", windowsHide: true });
  const sid = identity.stdout?.match(/S-1-[0-9-]+/i)?.[0];
  if (!sid || identity.status !== 0 || spawnSync("icacls.exe", [dir, "/inheritance:r", "/grant:r",
    "*" + sid + ":(OI)(CI)F", "*S-1-5-18:(OI)(CI)F"], { windowsHide: true }).status !== 0) {
    throw new Error("Could not restrict access to local credentials.");
  }
}
