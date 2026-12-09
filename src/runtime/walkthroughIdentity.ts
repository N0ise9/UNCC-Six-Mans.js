import { createHash } from "node:crypto";
import type { PoolClient } from "pg";
import type { ContextCar } from "../services/companionProtocol";
import type { EvidenceWindows } from "./playerContextEvidence";

export type PairedWalkthroughGrants = (links: string[]) => Promise<{ link: string; since: number }[]>;
export type StoredContextCar = ContextCar & { walkthroughPlayer?: string };
type Candidate = { id: string; link: string; player_id: string };

function primary(id: string): string | null {
  const match = /^([^|]+)\|([^|]+)\|0$/.exec(id);
  if (!match || /^0+$/.test(match[2])) return null;
  const [, platform, account] = match;
  if (platform === "Epic") return /^[a-f0-9]{32}$/i.test(account) ? "Epic|" + account.toLowerCase() + "|0" : null;
  if (platform === "Steam") return /^\d{17}$/.test(account) ? id : null;
  const alias = { PS4: "PSN", PS5: "PSN", PSN: "PSN", PsyNet: "PsyNet", QQ: "QQ",
    Switch: "Switch", Xbox: "Xbox", XboxOne: "Xbox" };
  if (!Object.hasOwn(alias, platform) || !/^\d{1,20}$/.test(account)) return null;
  const numeric = BigInt(account);
  if (numeric > 18446744073709551615n) return null;
  return alias[platform as keyof typeof alias] + "|" + numeric.toString() + "|0";
}

type Observation = { tags: Set<string>; start: number; matches: Map<string, Candidate> };
function observations(windows: EvidenceWindows) {
  const captures = new Map<string, Observation>();
  for (const w of windows.values()) {
    let observation = captures.get(w.capture);
    if (!observation) captures.set(w.capture, observation = { matches: new Map(), start: Infinity, tags: new Set() });
    for (const frame of w.frames) {
      observation.start = Math.min(observation.start, Date.parse(frame.utc) - 1000 * frame.second);
      for (const car of [...frame.teammates, ...frame.opponents]) {
        if (car.walkthroughTag) observation.tags.add(car.walkthroughTag);
      }
    }
  }
  return captures;
}

// Resolve only tags actually present in the upload. The relay attests to the current
// pairing time for candidate grant UUIDs, without receiving platform IDs or tags.
export async function resolveWalkthroughGuests(
  db: PoolClient, recorder: string, windows: EvidenceWindows, paired?: PairedWalkthroughGrants
) {
  const captures = observations(windows);
  if (![...captures.values()].some(c => c.tags.size)) return windows;
  const granted = new Map<string,string>();
  if (paired) {
    const { rows } = await db.query<Candidate>(`SELECT m.id,m.link,m.player_id FROM norm_stats.members m
      JOIN norm_stats.members r ON r.guild_id=m.guild_id AND r.link IS NOT NULL
      WHERE r.id=$1 AND m.link IS NOT NULL`, [recorder]);
    const canonical = new Map<string,Candidate | null>();
    for (const row of rows) {
      const id = primary(row.player_id);
      if (id) canonical.set(id, canonical.has(id) ? null : row);
    }
    const links = new Set<string>();
    for (const [capture, observation] of captures) {
      if (!observation.tags.size) continue;
      const prefix = createHash("sha256").update("norm-walkthrough-player-v1\n" + capture + "\n");
      for (const [id, row] of canonical) {
        if (!row || row.id === recorder) continue;
        const tag = prefix.copy().update(id).digest("hex");
        if (!observation.tags.has(tag)) continue;
        observation.matches.set(tag, row);
        links.add(row.link);
      }
    }
    if (links.size) {
      const pairings = new Map((await paired([...links])).map(p => [p.link, p.since]));
      const accepted: { capture:string; subject:string; grant_link:string }[] = [];
      for (const [capture, observation] of captures) {
        for (const row of observation.matches.values()) {
          const since = pairings.get(row.link);
          if (since !== undefined && since > 0 && since <= observation.start)
            accepted.push({ capture, grant_link: row.link, subject: row.id });
        }
      }
      if (accepted.length) {
        const args = [recorder, JSON.stringify(accepted)];
        const current = `FROM jsonb_to_recordset($2) a(capture uuid,subject uuid,grant_link uuid)
          JOIN norm_stats.members m ON m.id=a.subject AND m.link=a.grant_link
          JOIN norm_stats.members r ON r.id=$1 AND r.link IS NOT NULL AND r.guild_id=m.guild_id`;
        // Serialize the insert with an unlink. The unlink trigger erases its mappings even
        // if it happens immediately after this transaction.
        await db.query(`WITH active AS MATERIALIZED (
          SELECT a.capture,a.subject,a.grant_link ${current} ORDER BY m.id FOR SHARE OF m,r)
          INSERT INTO norm_stats.walkthrough_players(recorder,capture,subject,grant_link)
          SELECT $1,capture,subject,grant_link FROM active ORDER BY capture,subject ON CONFLICT DO NOTHING`, args);
        const { rows } = await db.query<{ id:string; capture:string; link:string }>(`
          SELECT p.id,p.capture,p.grant_link AS link ${current}
          JOIN norm_stats.walkthrough_players p ON p.recorder=r.id AND p.capture=a.capture
            AND p.grant_link=m.link`, args);
        for (const p of rows) granted.set(p.capture + "/" + p.link, p.id);
      }
    }
  }
  const clean: EvidenceWindows = new Map();
  for (const [key, w] of windows) {
    const matches = captures.get(w.capture)!.matches;
    const sanitize = ({ walkthroughTag, ...car }: ContextCar): StoredContextCar => {
      const row = walkthroughTag && matches.get(walkthroughTag);
      const ref = row && granted.get(w.capture + "/" + row.link);
      return ref ? { ...car, walkthroughPlayer: ref } : car;
    };
    clean.set(key, { ...w, frames: w.frames.map(f => ({
      ...f, opponents: f.opponents.map(sanitize), teammates: f.teammates.map(sanitize),
    })) });
  }
  return clean;
}
