import { readFileSync } from "node:fs";

// The Docker relay and Worker run the same analytics queries and enforce the same grant lifetimes.
export function sqliteAnalytics(db, transaction) {
  transaction(() => {
    if (!db.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name='analytics_access'").get()) {
      db.exec(readFileSync(new URL("../cloudflare/migrations/0004_analytics.sql", import.meta.url), "utf8"));
    }
    if (!db.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name='series_scopes'").get()) {
      db.exec(readFileSync(new URL("../cloudflare/migrations/0009_series_scopes.sql", import.meta.url), "utf8"));
    }
    if (!db.prepare("PRAGMA table_info(series_scopes)").all().some(row => row.name === "linked_since")) {
      db.exec(readFileSync(new URL("../cloudflare/migrations/0010_anonymous_series.sql", import.meta.url), "utf8"));
    }
    if (!db.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name='analytics_previous_pages'").get()) {
      db.exec(readFileSync(new URL("../cloudflare/migrations/0011_analytics_refresh.sql", import.meta.url), "utf8"));
    }
    if (!db.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name='device_profiles'").get()) {
      db.exec(readFileSync(new URL("../cloudflare/migrations/0012_device_profiles.sql", import.meta.url), "utf8"));
    }
    if (!db.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name='walkthrough_jobs'").get()) {
      db.exec(readFileSync(new URL("../cloudflare/migrations/0013_walkthrough.sql", import.meta.url), "utf8"));
    }
    if (!db.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name='companion_versions'").get()) {
      db.exec(readFileSync(new URL("../cloudflare/migrations/0015_companion_versions.sql", import.meta.url), "utf8"));
    }
    if (!db.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name='companion_settings'").get()) {
      db.exec(readFileSync(new URL("../cloudflare/migrations/0016_companion_settings.sql", import.meta.url), "utf8"));
    }
    if (!db.prepare("PRAGMA table_info(links)").all().some(row => row.name === "paired_since")) {
      db.exec(readFileSync(new URL("./device-pairing.sql", import.meta.url), "utf8"));
    }
  });
  const prepare = sql => ({
    bind(...values) {
      const query = db.prepare(sql);
      return { first: () => query.get(...values) ?? null, all: () => ({results:query.all(...values)}), run: () => query.run(...values) };
    }
  });
  return { prepare, batch: queries => transaction(() => queries.forEach(query => query.run())) };
}

export function analyticsOriginFor(configured) {
  if (configured) {
    const url = new URL(configured);
    if (url.origin !== configured || url.protocol !== "https:") throw new Error("Set the relay's canonical public HTTPS origin.");
    return () => url.origin;
  }
  const loopback = address => /^(?:127\.0\.0\.1|::ffff:127\.0\.0\.1|::1)$/.test(address);
  return req => {
    const socket = req.socket;
    if (!loopback(socket.localAddress) || !loopback(socket.remoteAddress))
      throw Object.assign(new Error("Configure NORM_RELAY_DOMAIN for this relay."), { status: 503 });
    return "http://" + (socket.localAddress === "::1" ? "[::1]" : "127.0.0.1") + ":" + socket.localPort;
  };
}

export async function sendWebResponse(res, response) {
  res.writeHead(response.status, Object.fromEntries(response.headers));
  res.end(Buffer.from(await response.arrayBuffer()));
}
