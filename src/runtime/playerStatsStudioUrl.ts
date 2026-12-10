import { playerStatsDatabase } from "./playerStatsDatabase";

export function playerStatsStudioConnection(value: string | undefined): { url: string; caFile?: string } {
  const { url, tls } = playerStatsDatabase(value);
  // postgres.js honors verify-full; Node loads the cluster CA at child startup.
  if (tls) url.searchParams.set("sslmode", "verify-full");
  url.searchParams.set("default_transaction_read_only", "on");
  return { caFile: tls?.caFile, url: url.href };
}
