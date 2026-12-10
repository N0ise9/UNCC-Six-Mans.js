import { readFileSync } from "node:fs";
import { createSecureContext } from "node:tls";
import { resolveRuntimePath } from "./runtimePaths";

const invalidUrl = "Configure NORM_STATS_DATABASE_URL for the NormPlayerStats PostgreSQL database.";

export interface PlayerStatsDatabase {
  url: URL;
  tls?: { caFile: string; ca: string; rejectUnauthorized: true };
}

export function playerStatsDatabase(
  value: string | undefined,
  caSetting = process.env.NORM_STATS_CA_FILE,
): PlayerStatsDatabase {
  let url: URL;
  try {
    url = new URL(value ?? "");
  } catch {
    throw new Error(invalidUrl);
  }
  if (
    !["postgres:", "postgresql:"].includes(url.protocol) ||
    !url.hostname ||
    url.pathname !== "/NormPlayerStats" ||
    url.searchParams.getAll("database").some((name) => name !== "NormPlayerStats")
  ) {
    throw new Error(invalidUrl);
  }

  const caFromUrl = url.searchParams.get("sslrootcert");
  if (!isDigitalOceanHost(url) && !caSetting?.trim() && !caFromUrl) return { url };
  return configureVerifiedTls(url, caSetting);
}

function isDigitalOceanHost(url: URL): boolean {
  return url.hostname.toLowerCase().replace(/\.$/, "").endsWith(".db.ondigitalocean.com");
}

export function digitalOceanGuildDatabase(value: string): PlayerStatsDatabase | undefined {
  let url: URL;
  try {
    url = new URL(value);
  } catch {
    return;
  }
  if (!["postgres:", "postgresql:"].includes(url.protocol) || !isDigitalOceanHost(url)) return;
  if (!url.pathname || url.pathname === "/") throw new Error("Select a database in the DigitalOcean guild URL.");
  // A guild can use a different DigitalOcean cluster and its own CA.
  return configureVerifiedTls(url, url.searchParams.has("sslrootcert") ? undefined : process.env.NORM_STATS_CA_FILE);
}

function configureVerifiedTls(url: URL, caSetting?: string): PlayerStatsDatabase {
  const caFromUrl = url.searchParams.get("sslrootcert");
  // Do not let driver-specific URL options override the host, role, or TLS settings.
  for (const key of url.searchParams.keys()) {
    if (key !== "sslmode" && key !== "sslrootcert") {
      throw new Error("The verified stats database URL supports only sslmode and sslrootcert options.");
    }
  }
  const modes = url.searchParams.getAll("sslmode");
  if (modes.length > 1 || (modes.length === 1 && modes[0] !== "require" && modes[0] !== "verify-full")) {
    throw new Error("Use sslmode=verify-full for the managed stats database.");
  }
  if (url.searchParams.getAll("sslrootcert").length > 1) {
    throw new Error("Configure only one stats database CA certificate.");
  }
  const rootCert = caSetting?.trim() || caFromUrl?.trim();
  if (!rootCert) throw new Error("Set NORM_STATS_CA_FILE to the DigitalOcean cluster CA certificate.");
  const caFile = resolveRuntimePath(rootCert);
  let ca: string;
  try {
    ca = readFileSync(caFile, "utf8");
    if (!ca.includes("-----BEGIN CERTIFICATE-----")) throw new Error("Missing PEM certificate");
    createSecureContext({ ca });
  } catch {
    throw new Error("The stats database CA must be a readable PEM certificate file.");
  }
  url.searchParams.delete("sslmode");
  url.searchParams.delete("sslrootcert");
  return { tls: { ca, caFile, rejectUnauthorized: true }, url };
}
