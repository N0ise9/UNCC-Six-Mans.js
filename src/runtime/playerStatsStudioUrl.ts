export function playerStatsStudioUrl(value: string | undefined): string {
  const invalid = "Configure NORM_STATS_DATABASE_URL for the NormPlayerStats PostgreSQL database.";
  let url: URL;
  try {
    url = new URL(value ?? "");
  } catch {
    throw new Error(invalid);
  }
  if (
    !["postgres:", "postgresql:"].includes(url.protocol) ||
    url.pathname !== "/NormPlayerStats" ||
    url.searchParams.getAll("database").some((name) => name !== "NormPlayerStats")
  ) {
    throw new Error(invalid);
  }

  // Studio's postgres.js driver forwards this parameter to every new PostgreSQL session.
  url.searchParams.set("default_transaction_read_only", "on");
  return url.href;
}
