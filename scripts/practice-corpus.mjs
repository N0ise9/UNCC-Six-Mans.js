import { randomUUID } from "node:crypto";
import fs from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { parse } from "dotenv";
import { Client } from "pg";

const require = createRequire(import.meta.url);
require("tsx/cjs");
const { playerStatsDatabase } = require("../src/runtime/playerStatsDatabase.ts");

export const modes = [1, 2, 3];
// Keep all clips from the same game on one side of the train/check split.
export const trainingGame = digest => /^[a-f0-9]{64}$/.test(digest) && parseInt(digest.slice(0, 8), 16) % 5 !== 0;

export function save(file, data) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  const temp = file + "." + randomUUID() + ".new";
  try {
    fs.writeFileSync(temp, JSON.stringify(data), { flag: "wx", mode: 0o600 });
    fs.renameSync(temp, file);
  } finally {
    fs.rmSync(temp, { force: true });
  }
}

export function reader(home) {
  const env = parse(fs.readFileSync(path.join(home, ".env")));
  const ca = env.NORM_STATS_CA_FILE?.trim();
  const cfg = playerStatsDatabase(env.NORM_STATS_DATABASE_URL, ca && path.resolve(home, ca));
  return new Client({
    connectionString: cfg.url.href, ...(cfg.tls ? { ssl: { ca: cfg.tls.ca, rejectUnauthorized: true } } : {}),
    application_name: "norm_practice_readonly", options: "-c default_transaction_read_only=on",
    connectionTimeoutMillis: 8000, statement_timeout: 30000, query_timeout: 45000,
  });
}
