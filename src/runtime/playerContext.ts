import type { PoolClient } from "pg";
import {
  type ContextCar, type ContextPosition, type PlayerContext, type PlayerContextFormat, validPlayerContext,
} from "../services/companionProtocol";
import { readGameplayBatch } from "./gameplayBatch";
import { collectEvidence, type EvidenceWindows, storeEvidence } from "./playerContextEvidence";
import { type PairedWalkthroughGrants, resolveWalkthroughGuests } from "./walkthroughIdentity";

const planar = (a: ContextPosition, b: ContextPosition) => Math.hypot(a.X - b.X, a.Y - b.Y);
const positioned = (car: ContextCar): car is ContextPosition => car.X !== undefined;

function summarize(capture: string, r: PlayerContext) {
  const self = positioned(r.self) ? r.self : null;
  const mates = r.teammates.filter(positioned), opponents = r.opponents.filter(positioned);
  const ownComplete = mates.length > 0 && r.teamSize === mates.length + 1;
  const opposingComplete = r.opponentSize === opponents.length;
  const direction = r.selfTeam === 0 ? 1 : -1;
  return {
    ball_distance: self && r.ball ? planar(self, r.ball) : null,
    furthest_forward: ownComplete && self ? mates.every((p) => (self.Y - p.Y) * direction > 0) : null,
    game_key: (r.gameKey ?? capture).toLowerCase(),
    last_back: ownComplete && self ? mates.every((p) => (self.Y - p.Y) * direction < 0) : null,
    opponent_ball_distance: opposingComplete && r.ball ? Math.min(...opponents.map((p) => planar(p, r.ball!))) : null,
    opponent_count: opponents.length,
    opponent_distance: opposingComplete && self ? Math.min(...opponents.map((p) => planar(self, p))) : null,
    recorded_at: r.utc,
    second: r.second,
    source: r.source,
    teammate_ball_distance: ownComplete && r.ball ? Math.min(...mates.map((p) => planar(p, r.ball!))) : null,
    teammate_count: mates.length,
    teammate_distance: ownComplete && self
      ? mates.reduce((total, p) => total + planar(self, p), 0) / mates.length : null,
  };
}

export async function inspectPlayerContext(encoded: unknown, format: PlayerContextFormat = 9) {
  const rows: ReturnType<typeof summarize>[] = [];
  const evidence: EvidenceWindows = new Map();
  const seconds = new Map<string, Set<number>>();
  const latest = Date.now() + 300000;
  const info = await readGameplayBatch(encoded, (entry) => {
    if (!validPlayerContext(entry, format)) throw new Error("Invalid player context.");
    const row = summarize(entry.capture, entry.record);
    const at = Date.parse(row.recorded_at);
    if (at < Date.UTC(2015, 0) || at > latest) throw new Error("Invalid context date.");
    let game = seconds.get(row.game_key);
    if (!game) {
      if (seconds.size === 16) throw new Error("Too many games in one context batch.");
      game = new Set();
      seconds.set(row.game_key, game);
    }
    if (game.has(row.second)) throw new Error("Duplicate context second.");
    game.add(row.second);
    if (row.ball_distance !== null || row.teammate_distance !== null || row.opponent_distance !== null ||
        row.teammate_ball_distance !== null || row.opponent_ball_distance !== null) rows.push(row);
    collectEvidence(evidence, entry.capture, entry.record);
  });
  return { ...info, evidence, rows };
}

export async function storePlayerContext(
  db: PoolClient,
  owner: string,
  id: string,
  batch: Awaited<ReturnType<typeof inspectPlayerContext>>,
  paired?: PairedWalkthroughGrants
) {
  const claimed = await db.query("INSERT INTO norm_stats.gameplay_receipts VALUES ($1,$2,$3) ON CONFLICT DO NOTHING", [
    owner,
    id,
    batch.hash,
  ]);
  if (!claimed.rowCount) {
    const duplicate = await db.query(
      "SELECT 1 FROM norm_stats.gameplay_receipts WHERE reporter=$1 AND id=$2 AND source_hash=$3",
      [owner, id, batch.hash]
    );
    return duplicate.rowCount ? 0 : -1;
  }
  // Prefer a replay's measured values to live data. A partial source can fill holes but cannot erase observations.
  const measures = [
    "teammate_distance",
    "opponent_distance",
    "ball_distance",
    "teammate_ball_distance",
    "opponent_ball_distance",
    "last_back",
    "furthest_forward",
  ];
  const measurementUpdates = measures.map(col => `${col}=CASE WHEN old.source='live' AND excluded.source='replay'
    THEN coalesce(excluded.${col},old.${col}) ELSE coalesce(old.${col},excluded.${col}) END`);
  const newMeasures = measures.map(col => `(old.${col} IS NULL AND excluded.${col} IS NOT NULL)`);
  const result = await db.query(
    `
    INSERT INTO norm_stats.player_context_frames AS old(member_id,game_key,second,source,recorded_at,teammate_count,
      opponent_count,teammate_distance,opponent_distance,ball_distance,teammate_ball_distance,opponent_ball_distance,
      last_back,furthest_forward)
    SELECT $1,game_key,second,source,recorded_at,teammate_count,opponent_count,teammate_distance,opponent_distance,
      ball_distance,teammate_ball_distance,opponent_ball_distance,last_back,furthest_forward
    FROM jsonb_to_recordset($2) AS f(game_key uuid,second integer,source text,recorded_at timestamptz,
      teammate_count smallint,opponent_count smallint,teammate_distance float8,opponent_distance float8,
      ball_distance float8,
      teammate_ball_distance float8,opponent_ball_distance float8,last_back boolean,furthest_forward boolean)
    ORDER BY game_key,second
    ON CONFLICT(member_id,game_key,second) DO UPDATE SET
      source=CASE WHEN old.source='replay' THEN old.source ELSE excluded.source END,
      recorded_at=CASE WHEN old.source='live' AND excluded.source='replay'
        THEN excluded.recorded_at ELSE old.recorded_at END,
      teammate_count=greatest(old.teammate_count,excluded.teammate_count),
      opponent_count=greatest(old.opponent_count,excluded.opponent_count),
      ${measurementUpdates.join(",")}
    WHERE (old.source='live' AND excluded.source='replay') OR ${newMeasures.join(" OR ")}`,
    [owner, JSON.stringify(batch.rows)]
  );
  const evidence = await resolveWalkthroughGuests(db, owner, batch.evidence, paired);
  return Math.max(result.rowCount ?? 0, await storeEvidence(db, owner, evidence));
}
