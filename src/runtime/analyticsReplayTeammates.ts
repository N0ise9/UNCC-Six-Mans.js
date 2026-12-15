import type { Pool, PoolClient } from "pg";
import { promisify } from "node:util";
import { gunzip } from "node:zlib";
import type { PlayerContext } from "../services/companionProtocol";
import { WalkthroughFormat } from "./walkthroughFormat";

const unzip = promisify(gunzip);
const fields = ["Goals","Shots","Assists","Saves","Score"] as const;
type Counter = Lowercase<typeof fields[number]>;
type Reading = { reported: number; total: number };
type Score = Partial<Record<Counter, Reading>>;
type Minute = {
  active: number | null; balanced: number; largest: number;
  start: string; end: string; observed: number; ownSize: number; otherSize: number;
  scores: Partial<Record<Counter, Reading & { at: string; final: boolean }>>;
};
type Game = {
  game: string; at: string; format: number | null; teammates: number; counters: Score;
  teammateSpacingSeconds: number; averageTeammateDistanceM: number | null;
};

function validCounter(value: unknown): value is number {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
}

// Cumulative scoreboards repeat every second. Compare simultaneous observations, excluding
// the recorder and opponents. Never add counters from different instants, slots or copies.
function summarize(frames: Omit<PlayerContext,"gameKey"|"source">[]): Minute {
  let start = Infinity, end = -Infinity, observed = 0, ownSize = 0, otherSize = 0;
  const scores: Minute["scores"] = {};
  const format = new WalkthroughFormat();
  for (const frame of frames) {
    format.context(frame);
    const at = Date.parse(frame.utc);
    start = Math.min(start, at - frame.second * 1000);
    end = Math.max(end, at);
    observed = Math.max(observed, frame.teammates.length);
    ownSize = Math.max(ownSize, frame.teamSize ?? 0);
    otherSize = Math.max(otherSize, frame.opponentSize ?? 0);
    const header = frame.finalScoreboard;
    if (header) {
      observed = Math.max(observed,header.teammates.length);
      ownSize = Math.max(ownSize,header.teamSize);
      otherSize = Math.max(otherSize,header.opponentSize ?? 0);
    }
    for (const field of fields) {
      const headerValues = header?.teammates.map(mate => mate[field]).filter(validCounter) ?? [];
      const final = headerValues.length > 0;
      const values = final ? headerValues : frame.teammates.map(mate => mate.car?.[field]).filter(validCounter);
      const reported = values.length;
      const key = field.toLowerCase() as Counter, previous = scores[key];
      if (reported && (!previous || (final && !previous.final) || (final === previous.final &&
          (reported > previous.reported || (reported === previous.reported && at > Date.parse(previous.at)))))) {
        scores[key] = {at:new Date(at).toISOString(), final, reported, total:values.reduce((a,b) => a+b,0)};
      }
    }
  }
  return {active:format.active, balanced:format.balanced, end:new Date(end).toISOString(), largest:format.largest,
    observed, otherSize, ownSize, scores, start:new Date(start).toISOString()};
}

export async function indexReplayTeammates(db: PoolClient): Promise<boolean> {
  type Evidence = {member_id:string; game_key:string; capture:string; source:string; minute:number; gzip:Buffer};
  const {rows} = await db.query<Evidence>(`
    SELECT member_id,game_key,capture,source,minute,gzip FROM norm_stats.player_context_evidence e
    WHERE (source='replay' AND teammate_review IS NULL) OR recorded_start IS NULL
    ORDER BY member_id,game_key,capture,source,minute LIMIT 12 FOR UPDATE SKIP LOCKED`);
  for (const row of rows) {
    const frames = JSON.parse((await unzip(row.gzip,{maxOutputLength:2097152})).toString("utf8"));
    const review = summarize(frames);
    await db.query(`UPDATE norm_stats.player_context_evidence SET teammate_review=$6,recorded_start=$7,recorded_end=$8
      WHERE member_id=$1 AND game_key=$2 AND capture=$3 AND source=$4 AND minute=$5`,
    [row.member_id,row.game_key,row.capture,row.source,row.minute,
      row.source==="replay" ? review : {active:review.active, balanced:review.balanced, largest:review.largest},
      review.start,review.end]);
  }
  return rows.length > 0;
}

export async function readReplayTeammates(db: Pick<Pool,"query">, guild: string, cutoff: string, player?: string) {
  // The dashboard reads only compact indexed summaries. Select twelve games per member before
  // reading their spacing observations. Each metric uses its own best-covered scoreboard.
  const {rows} = await db.query<{discord_id:string; game:Game}>(`
    SELECT m.discord_id,jsonb_build_object('game',g.game_key,'at',g.started,
      'teammates',greatest(g.observed,g.own_size-1),
      'format',CASE WHEN g.own_size=g.other_size AND g.own_size>0 THEN g.own_size END,
      'counters',coalesce(boards.counters,'{}'::jsonb),'teammateSpacingSeconds',spacing.seconds,
      'averageTeammateDistanceM',spacing.meters) AS game
    FROM norm_stats.members m CROSS JOIN LATERAL (
      SELECT game_key,min(teammate_review->>'start') AS started, max((teammate_review->>'observed')::int) AS observed,
        max((teammate_review->>'ownSize')::int) AS own_size,max((teammate_review->>'otherSize')::int) AS other_size
      FROM norm_stats.player_context_evidence WHERE member_id=m.id AND source='replay'
      GROUP BY game_key
      HAVING bool_and(teammate_review IS NOT NULL) AND max(teammate_review->>'end') <= $2::text
        AND max((teammate_review->>'observed')::int)>0
      ORDER BY started DESC,game_key LIMIT 12
    ) g CROSS JOIN LATERAL (
      SELECT jsonb_object_agg(key,value-'at'-'final') AS counters FROM (
        SELECT DISTINCT ON (key) key,value FROM norm_stats.player_context_evidence e
        CROSS JOIN LATERAL jsonb_each(e.teammate_review->'scores')
        WHERE e.member_id=m.id AND e.game_key=g.game_key AND e.source='replay'
        ORDER BY key,coalesce((value->>'final')::boolean,false) DESC,
          (value->>'reported')::int DESC,value->>'at' DESC,e.capture,e.minute DESC
      ) best
    ) boards CROSS JOIN LATERAL (
      SELECT count(teammate_distance) AS seconds,avg(teammate_distance)/100 AS meters
      FROM norm_stats.player_context_frames f WHERE f.member_id=m.id AND f.game_key=g.game_key
        AND f.source='replay' AND f.recorded_at <= $2::text::timestamptz
    ) spacing WHERE m.guild_id=$1 AND m.link IS NOT NULL AND ($3::text IS NULL OR m.discord_id=$3)
    ORDER BY m.discord_id,g.started DESC,g.game_key`,[guild,new Date(cutoff).toISOString(),player ?? null]);
  const result = new Map<string,Game[]>();
  for (const {discord_id,game} of rows) {
    const games = result.get(discord_id) ?? [];
    games.push(game);
    result.set(discord_id,games);
  }
  return result;
}
