import { Pool } from "pg";
import { playerStatsDatabase } from "../runtime/playerStatsDatabase";
import type { StatusLevel } from "./ApiStatusService";

export async function checkNormDatabase(
  url = process.env.NORM_STATS_DATABASE_URL
): Promise<{ description: string; status: StatusLevel }> {
  let database;
  try {
    database = playerStatsDatabase(url);
  } catch {
    return { description: "Norm database configuration is unavailable.", status: "unknown" };
  }

  // Use a fresh, bounded connection so TLS and authentication are checked too.
  const pool = new Pool({
    connectionString: database.url.href,
    connectionTimeoutMillis: 4000,
    max: 1,
    query_timeout: 3000,
    ...(database.tls ? { ssl: { ca: database.tls.ca, rejectUnauthorized: true } } : {}),
    statement_timeout: 2000,
  });
  pool.on("error", () => { /* A disconnected probe must not crash the bot. */ });

  try {
    await pool.query("SELECT 1");
    return { description: "", status: "operational" };
  } catch {
    // Never render connection errors: they may contain private connection details.
    return { description: "Norm could not query its stats database.", status: "major_outage" };
  } finally {
    await pool.end();
  }
}
