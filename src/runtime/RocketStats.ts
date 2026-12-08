import { randomUUID } from "node:crypto";
import { Pool, PoolClient } from "pg";
import { object, playerId, snowflake, uuid, validEntry } from "../services/companionProtocol";
import type { GuildConfigStore } from "./GuildConfigStore";

type ConfigReader = Pick<GuildConfigStore, "getGuildConfigResult">;
interface Settings { database?: string; origin?: string; key?: string }

function relayOrigin(value?: string): string | undefined {
  if (!value) return;
  try {
    const url = new URL(value);
    const loopback = ["localhost", "127.0.0.1", "[::1]"].includes(url.hostname);
    if ((url.protocol === "https:" || (loopback && url.protocol === "http:")) &&
        !url.username && !url.password && url.href === url.origin + "/") return url.origin;
  } catch { /* Invalid configuration disables sync. */ }
}

export class RocketStats {
  private readonly pool?: Pool;
  private readonly origin?: string;
  private readonly key?: string;
  private timer?: NodeJS.Timeout;
  private running?: Promise<void>;
  private nextWarning = 0;
  private stopped = false;

  constructor(private readonly configs: ConfigReader, settings: Settings = {
    database: process.env.NORM_STATS_DATABASE_URL, key: process.env.NORM_RELAY_KEY, origin: process.env.NORM_RELAY_URL,
  }) {
    this.origin = relayOrigin(settings.origin);
    this.key = settings.key;
    if (!this.origin || !this.key || this.key.length < 32 || !settings.database) return;
    let database: URL;
    try { database = new URL(settings.database); } catch { return; }
    if (database.pathname !== "/NormPlayerStats" || !["postgres:", "postgresql:"].includes(database.protocol)) return;
    this.pool = new Pool({
      connectionString: settings.database, connectionTimeoutMillis: 4000, max: 4, statement_timeout: 12000,
    });
    this.pool.on("error", () => this.warn());
  }

  get configured(): boolean { return !!this.pool; }

  private warn(): void {
    if (Date.now() < this.nextWarning) return;
    this.nextWarning = Date.now() + 300000;
    console.warn("Rocket League private sync is unavailable. Check the telemetry database and relay configuration.");
  }

  private enabled(guild: string): boolean {
    const result = this.configs.getGuildConfigResult(guild);
    if (result?.error) throw new Error("Guild settings unavailable.");
    return result?.config?.enabled === true && result.config.rocketLeagueStats === true;
  }

  private async transaction<T>(fn: (client: PoolClient) => Promise<T>): Promise<T> {
    if (!this.pool) throw new Error("Private stats are unavailable.");
    const client = await this.pool.connect();
    try {
      await client.query("BEGIN");
      const value = await fn(client);
      await client.query("COMMIT");
      return value;
    } catch (error) {
      await client.query("ROLLBACK");
      throw error;
    } finally { client.release(); }
  }

  private async relay(path: string, body: unknown): Promise<Record<string, unknown>> {
    const response = await fetch(this.origin + "/v1/admin/" + path, {
      body: JSON.stringify(body),
      headers: { "Authorization": "Bearer " + this.key, "Content-Type": "application/json" },
      method: "POST", redirect: "error", signal: AbortSignal.timeout(8000),
    });
    if (!response.ok || !response.body) {
      await response.body?.cancel();
      throw new Error("Private stats relay is unavailable.");
    }
    // A compromised or misconfigured public endpoint must not exhaust the bot process.
    const reader = response.body.getReader();
    const chunks: Uint8Array[] = [];
    let size = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      size += value.byteLength;
      if (size > 1024 * 1024) {
        await reader.cancel();
        throw new Error("Private relay response is too large.");
      }
      chunks.push(value);
    }
    const data: unknown = JSON.parse(Buffer.concat(chunks).toString("utf8"));
    if (!object(data)) throw new Error("Unexpected private relay response.");
    return data;
  }

  async authorize(guild: string, user: string, player: string): Promise<void> {
    if (!snowflake(guild) || !snowflake(user) || !playerId(player) || !this.enabled(guild) || !this.pool) {
      throw new Error("A verified platform ID and enabled private stats are required.");
    }
    const result = await this.pool.query(`
      INSERT INTO norm_stats.members(id, guild_id, discord_id, player_id, link) VALUES($1,$2,$3,$4,$5)
      ON CONFLICT(guild_id, discord_id) DO UPDATE SET link=coalesce(norm_stats.members.link, EXCLUDED.link)
      WHERE norm_stats.members.player_id=EXCLUDED.player_id`, [randomUUID(), guild, user, player, randomUUID()]);
    if (!result.rowCount) throw new Error("Unlink the previous account before verifying a different player.");
  }

  async pair(guild: string, user: string): Promise<string> {
    if (!this.enabled(guild) || !this.pool) throw new Error("Private stats are disabled.");
    // Serializes one-time code issuance against unlink/disable on the same member.
    return this.transaction(async client => {
      const { rows } = await client.query(
        "SELECT link, player_id FROM norm_stats.members WHERE guild_id=$1 AND discord_id=$2 FOR UPDATE", [guild, user]);
      if (!rows[0]?.link) throw new Error("Ask a Bot Admin to verify your Rocket League account.");
      const data = await this.relay("enroll", { guild, link: rows[0].link, playerId: rows[0].player_id, user });
      if (typeof data.code !== "string" || !/^[A-Za-z0-9_-]{43}$/.test(data.code)) throw new Error("Invalid code.");
      return this.origin + " " + data.code;
    });
  }

  private async retire(guild: string, user?: string): Promise<void> {
    if (!this.pool) throw new Error("Private stats are unavailable.");
    await this.transaction(async client => {
      const members = await client.query(
        "SELECT id, link FROM norm_stats.members WHERE guild_id=$1 AND ($2::text IS NULL OR discord_id=$2) FOR UPDATE",
        [guild, user ?? null]);
      const links = members.rows.map(r => r.link).filter(Boolean);
      await client.query(
        "INSERT INTO norm_stats.revocations SELECT unnest($1::uuid[]) ON CONFLICT DO NOTHING", [links]);
      const ids = members.rows.map(r => r.id);
      if (user) await client.query("DELETE FROM norm_stats.members WHERE id=ANY($1::uuid[])", [ids]);
      else await client.query("UPDATE norm_stats.members SET link=NULL WHERE id=ANY($1::uuid[])", [ids]);
    });
    this.wake();
  }

  unlink(guild: string, user: string): Promise<void> { return this.retire(guild, user); }
  disableGuild(guild: string): Promise<void> { return this.retire(guild); }

  async stats(guild: string, user: string): Promise<string> {
    if (!this.enabled(guild) || !this.pool) throw new Error("Private stats are disabled.");
    const result = await this.pool.query(`
      WITH mine AS (SELECT capture, seq, payload FROM norm_stats.records r JOIN norm_stats.members m ON m.id=r.member_id
        WHERE m.guild_id=$1 AND m.discord_id=$2),
      sessions AS (SELECT capture, coalesce(max(payload->>'gameKey') FILTER (WHERE payload->>'kind'='start'),
        capture::text) AS game FROM mine GROUP BY capture),
      last_sample AS (SELECT DISTINCT ON (game) game, payload->'self' AS s FROM mine JOIN sessions USING(capture)
        WHERE payload->>'kind'='sample' ORDER BY game, (payload->>'utc')::timestamptz DESC, seq DESC),
      finished AS (SELECT DISTINCT game FROM mine JOIN sessions USING(capture)
        WHERE payload->>'kind'='end' AND payload->>'partial'='false')
      SELECT count(*) AS captures, count(f.game) AS finished, sum((s->>'Goals')::numeric) AS goals,
        sum((s->>'Shots')::numeric) AS shots, sum((s->>'Assists')::numeric) AS assists, sum((s->>'Saves')::numeric)
        AS saves FROM last_sample LEFT JOIN finished f USING(game)`, [guild, user]);
    const r = result.rows[0];
    if (!Number(r.captures)) return "No private Rocket League stats have synced for you in this server yet.";
    return ["Your recorded Rocket League stats", r.captures + " recordings · " + r.finished + " with a recorded finish",
      (r.goals ?? 0) + " goals · " + (r.shots ?? 0) + " shots · " + (r.assists ?? 0) + " assists · " +
      (r.saves ?? 0) + " saves"].join("\n");
  }

  // Each batch is acknowledged only after committing. The primary key makes replay safe after interruption.
  async syncOnce(): Promise<number> {
    if (!this.pool) return 0;
    const grants = await this.pool.query("SELECT DISTINCT guild_id FROM norm_stats.members WHERE link IS NOT NULL");
    for (const { guild_id } of grants.rows) if (!this.enabled(guild_id)) await this.disableGuild(guild_id);
    const retired = await this.pool.query("SELECT link FROM norm_stats.revocations LIMIT 64");
    for (const { link } of retired.rows) {
      await this.relay("revoke", { link });
      await this.pool.query("DELETE FROM norm_stats.revocations WHERE link=$1", [link]);
    }
    const { items } = await this.relay("pull", {});
    if (!Array.isArray(items) || items.length > 200) throw new Error("Invalid relay batch.");
    if (!items.length) return 0;
    const ids = await this.transaction(async client => {
      const processed: number[] = [];
      const enabled = new Map<string, boolean>();
      for (const item of items) {
        if (!object(item) || typeof item.id !== "number" || !Number.isSafeInteger(item.id) || item.id <= 0) {
          throw new Error("Invalid relay record identifier.");
        }
        processed.push(item.id);
        if (!uuid(item.link) || !validEntry(item)) continue;
        const { rows } = await client.query("SELECT id,guild_id FROM norm_stats.members WHERE link=$1 FOR SHARE",
          [item.link]);
        if (!rows.length) continue;
        const guild = String(rows[0].guild_id);
        if (!enabled.has(guild)) enabled.set(guild, this.enabled(guild));
        if (enabled.get(guild)) await client.query(
          "INSERT INTO norm_stats.records(member_id,capture,seq,payload) VALUES($1,$2,$3,$4) ON CONFLICT DO NOTHING",
          [rows[0].id, item.capture, item.seq, item.record]);
      }
      return processed;
    });
    await this.relay("ack", { ids });
    return ids.length;
  }

  private wake(): void {
    if (!this.timer || this.stopped || this.running) return;
    clearTimeout(this.timer);
    this.schedule(0);
  }

  private schedule(delay: number): void {
    this.timer = setTimeout(() => {
      let next = 5000;
      this.running = this.syncOnce().then(n => { if (n === 200) next = 50; })
        .catch(() => { this.warn(); next = 15000; })
        .finally(() => { this.running = undefined; if (!this.stopped) this.schedule(next); });
    }, delay).unref();
  }

  start(): void { if (this.configured && !this.stopped && !this.timer) this.schedule(0); }
  async dispose(): Promise<void> {
    this.stopped = true;
    clearTimeout(this.timer);
    await this.running;
    await this.pool?.end();
  }
}
