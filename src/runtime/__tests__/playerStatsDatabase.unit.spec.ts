import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { rootCertificates } from "node:tls";
import { digitalOceanGuildDatabase, playerStatsDatabase } from "../playerStatsDatabase";
import { playerStatsStudioConnection } from "../playerStatsStudioUrl";

const cloudUrl = "postgresql://norm_stats_app:fixture%40password@fixture.db.ondigitalocean.com:25060/NormPlayerStats";
const localUrl = "postgresql://norm_stats_app:fixture@127.0.0.1:55432/NormPlayerStats";

describe("player stats database connection", () => {
  let directory: string;
  let caFile: string;
  const oldCa = process.env.NORM_STATS_CA_FILE;

  beforeEach(() => {
    delete process.env.NORM_STATS_CA_FILE;
    directory = mkdtempSync(join(tmpdir(), "norm-stats-ca-"));
    caFile = join(directory, "cluster CA.crt");
    writeFileSync(caFile, rootCertificates[0]);
  });

  afterEach(() => {
    if (oldCa === undefined) delete process.env.NORM_STATS_CA_FILE;
    else process.env.NORM_STATS_CA_FILE = oldCa;
    rmSync(directory, { recursive: true, force: true });
  });

  it("leaves the local connection unchanged", () => {
    expect(playerStatsDatabase(localUrl)).toEqual({ url: new URL(localUrl) });
    expect(playerStatsStudioConnection(localUrl).url).toBe(localUrl + "?default_transaction_read_only=on");
  });

  it("upgrades DigitalOcean's require URL to verified TLS", () => {
    const { url, tls } = playerStatsDatabase(cloudUrl + "?sslmode=require", caFile);
    expect(url.href).toBe(cloudUrl);
    expect(tls).toEqual({ ca: rootCertificates[0], caFile, rejectUnauthorized: true });
  });

  it("accepts an encoded certificate path and makes Studio read-only with verify-full", () => {
    const url = new URL(cloudUrl);
    url.searchParams.set("sslmode", "verify-full");
    url.searchParams.set("sslrootcert", caFile);
    expect(playerStatsStudioConnection(url.href)).toEqual({
      url: cloudUrl + "?sslmode=verify-full&default_transaction_read_only=on",
      caFile,
    });
  });

  it("uses verified TLS for named DigitalOcean guild databases without changing local guilds", () => {
    process.env.NORM_STATS_CA_FILE = caFile;
    const url = cloudUrl.replace("/NormPlayerStats", "/uncc_sixmans");
    expect(digitalOceanGuildDatabase(url + "?sslmode=require")).toEqual({
      tls: { ca: rootCertificates[0], caFile, rejectUnauthorized: true },
      url: new URL(url),
    });
    expect(digitalOceanGuildDatabase(localUrl.replace("/NormPlayerStats", "/SixMans"))).toBeUndefined();
  });

  it("requires a readable PEM CA before connecting to DigitalOcean", () => {
    expect(() => playerStatsDatabase(cloudUrl)).toThrow("Set NORM_STATS_CA_FILE");
    expect(() => playerStatsDatabase(cloudUrl, join(directory, "missing.crt"))).toThrow("readable PEM");
    writeFileSync(caFile, "not a certificate");
    expect(() => playerStatsDatabase(cloudUrl, caFile)).toThrow("readable PEM");
  });

  it.each(["sslmode=disable", "sslmode=no-verify", "sslmode=verify-ca", "sslmode=require&sslmode=disable",
    "ssl=0", "host=other.example", "uselibpqcompat=true"])("rejects managed URL overrides: %s", (query) => {
    expect(() => playerStatsDatabase(cloudUrl + "?" + query, caFile)).toThrow();
  });

  it("preserves database separation and avoids printing credentials", () => {
    expect(() => playerStatsDatabase(cloudUrl.replace("/NormPlayerStats", "/defaultdb"), caFile))
      .toThrow(/^Configure NORM_STATS_DATABASE_URL for the NormPlayerStats PostgreSQL database\.$/);
    expect(() => playerStatsDatabase(localUrl + "?database=SixMans")).toThrow("NormPlayerStats");
  });
});