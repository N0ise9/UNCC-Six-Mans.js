import type { Pool } from "pg";
import { object } from "../services/companionProtocol";
import { readBoostPadMaps } from "./analyticsBoostPads";

// Standard Soccar bounds and team orientation in Unreal units:
// https://wiki.rlbot.org/botmaking/useful-game-values/
const halfWidth = 4096,
  halfLength = 5120;
const columns = 12,
  rows = 15;
// Verified standard-field packages from RLBot's GAME_MAP_TO_UPK and STANDARD_MAPS.
// Wasteland_P (Badlands), ARC_P and NeoTokyo_P have different geometry than their standard editions.
// https://github.com/RLBot/python-interface/blob/master/rlbot/utils/maps.py
export const standardArenas = new Set([
  "arc_darc_p", "arc_standard_p", "beach_p", "beach_night_grs_p", "beach_night_p", "chn_stadium_day_p",
  "chn_stadium_p", "cs_day_p", "cs_hw_p", "cs_p", "eurostadium_dusk_p", "eurostadium_night_p", "eurostadium_p",
  "eurostadium_rainy_p", "eurostadium_snownight_p", "farm_grs_p", "farm_night_p", "farm_p", "ff_dusk_p",
  "fni_stadium_p", "mall_day_p", "music_p", "neotokyo_arcade_p", "neotokyo_hax_p", "neotokyo_standard_p",
  "neotokyo_toon_p", "outlaw_oasis_p", "outlaw_p", "paname_dusk_p", "park_night_p", "park_p", "park_rainy_p",
  "park_snowy_p", "stadium_10a_p", "stadium_day_p", "stadium_foggy_p", "stadium_p", "stadium_race_day_p",
  "stadium_winter_p", "street_p", "trainstation_dawn_p", "trainstation_night_p", "trainstation_p", "uf_day_p",
  "underwater_grs_p", "underwater_p", "utopiastadium_dusk_p", "utopiastadium_lux_p", "utopiastadium_p",
  "utopiastadium_snow_p", "wasteland_grs_p", "wasteland_night_s_p", "wasteland_s_p", "woods_night_p", "woods_p",
]);
const boundaries = new Set([
  "start",
  "end",
  "CountdownBegin",
  "RoundStarted",
  "GoalScored",
  "MatchPaused",
  "MatchUnpaused",
]);
type XY = [number, number];
type Team = 0 | 1;
type Source = "live" | "replay";
type Point = { seq: number; at: number; xy: XY; side: Team; source: Source };
type Slot = {
  side?: Team;
  arena?: string;
  segment?: number;
  cut?: boolean;
  at?: number;
  seq?: number;
  point?: Point;
};
type LocatedEvent = { at: number; xy: XY; layer: "touches" | "pickups" };
export type FieldObservations = { slots: Record<string, Slot>; events: Record<string, LocatedEvent> };
type Cell = [number, number];
type Route = { at: string; points: [number, number, number][]; source: Source; zoneTrail?: string };
type TravelPattern = { zones: [number, number, number]; passes: number; recordings: number };
type Period = "all" | "week" | "month" | "quarter";

export function emptyField() {
  return {
    boostPickups: { liveMapped: 0, observed: 0, replayGames: 0, replayMapped: 0 },
    columns,
    knownGamesDeduplicated: true,
    liveSeconds: 0,
    occupancy: [] as Cell[],
    pickups: [] as Cell[],
    replaySeconds: 0,
    routes: [] as Route[],
    rows,
    touches: [] as Cell[],
    travel: { patterns: [] as TravelPattern[], sequences: 0 },
  };
}
export const newFieldObservations = (): FieldObservations => ({ events: {}, slots: {} });
function coordinates(value: unknown): XY | undefined {
  if (
    !object(value) ||
    typeof value.X !== "number" ||
    typeof value.Y !== "number" ||
    !Number.isFinite(value.X) ||
    !Number.isFinite(value.Y) ||
    Math.abs(value.X) > halfWidth ||
    Math.abs(value.Y) > halfLength
  )
    return;
  return [value.X, value.Y];
}

function mergeSlot(a: Slot, b: Slot) {
  if (b.cut || (a.arena && b.arena && (a.side !== b.side || a.arena !== b.arena || a.segment !== b.segment)))
    a.cut = true;
  if (b.seq !== undefined && (a.seq === undefined || b.seq > a.seq)) {
    a.seq = b.seq;
    a.at = b.at;
    a.side = b.side;
    a.arena = b.arena;
    a.segment = b.segment;
  }
  if (b.point && (!a.point || b.point.seq > a.point.seq)) a.point = b.point;
}

// A second can contain a kickoff, replay or team change between its first and last valid frame.
// Keep such seconds as hard barriers even when a later upload supplies the other half.
export function observeField(data: FieldObservations, record: Record<string, unknown>, seq: number, at: number) {
  const second = Math.floor(at / 1000) % 60;
  if (record.kind === "BallHit" || record.kind === "BoostPickup") {
    const xy = coordinates(record.Location);
    if (xy) data.events[seq] = { at, layer: record.kind === "BallHit" ? "touches" : "pickups", xy };
  } else if (
    record.kind === "replayPosition" ||
    (record.kind === "sample" && object(record.self) && object(record.game))
  ) {
    const replay = record.kind === "replayPosition";
    const self = replay ? record : (record.self as Record<string, unknown>);
    const game = replay ? record : (record.game as Record<string, unknown>);
    const s = data.slots[second] ?? (data.slots[second] = {});
    const side = self.TeamNum,
      arena = typeof game.Arena === "string" ? game.Arena.toLowerCase() : undefined;
    if (
      game.bReplay === true ||
      game.bHasWinner === true ||
      self.bHasCar === false ||
      self.bDemolished === true ||
      (side !== 0 && side !== 1) ||
      typeof arena !== "string" ||
      !standardArenas.has(arena)
    ) {
      s.cut = true;
      return;
    }
    const xy = coordinates(self.Location) ?? coordinates(self.Position);
    const sample: Slot = { arena, at, seq, side };
    if (replay) sample.segment = record.segment as number;
    if (xy) sample.point = { at, seq, side, source: replay ? "replay" : "live", xy };
    mergeSlot(s, sample);
  } else if (typeof record.kind === "string" && boundaries.has(record.kind)) {
    const s = data.slots[second] ?? (data.slots[second] = {});
    s.cut = true;
  }
}
export function mergeField(target: FieldObservations, extra: FieldObservations) {
  for (const [sec, slot] of Object.entries(extra.slots))
    mergeSlot(target.slots[sec] ?? (target.slots[sec] = {}), slot);
  for (const [seq, event] of Object.entries(extra.events)) if (!target.events[seq]) target.events[seq] = event;
}
function normalize([x, y]: XY, side: Team): XY {
  const attack = side === 0 ? 1 : -1;
  return [(1 - (attack * x) / halfWidth) / 2, (1 + (attack * y) / halfLength) / 2];
}

function eventSide(slots: Record<string, Slot>, event: LocatedEvent) {
  const sec = Math.floor(event.at / 1000) % 60;
  if (slots[sec]?.cut) return;
  let found: Slot | undefined,
    distance = Infinity;
  for (let i = Math.max(0, sec - 2); i <= Math.min(59, sec + 2); i++) {
    const s = slots[i];
    if (!s || s.cut || s.at === undefined || s.side === undefined) continue;
    const delta = Math.abs(event.at - s.at);
    if (delta > 2000) continue;
    // Do not borrow a side across a break or a team change around a touch/pickup.
    if (Array.from({ length: Math.abs(i - sec) + 1 }, (_, j) => slots[Math.min(i, sec) + j]).some((v) => v?.cut))
      continue;
    if (found && (found.side !== s.side || found.arena !== s.arena)) return;
    if (delta < distance) {
      found = s;
      distance = delta;
    }
  }
  return found?.side;
}

export function fieldSummary(data: FieldObservations, until?: number) {
  if (until !== undefined) {
    const slots: FieldObservations["slots"] = {};
    for (const [second, slot] of Object.entries(data.slots)) {
      if (+second > Math.floor(until / 1000) % 60) continue;
      if ((slot.at ?? 0) <= until) slots[second] = slot;
      else if (slot.point && slot.point.at <= until) slots[second] = { cut: true, point: slot.point };
    }
    data = { events: Object.fromEntries(Object.entries(data.events).filter(([,event]) => event.at <= until)), slots };
  }
  const cells = new Map<number, [number, number, number, number, number]>();
  const mark = (xy: XY, side: Team, layer: 1 | 2 | 3, replay = false) => {
    const [x, y] = normalize(xy, side);
    const cell =
      Math.min(columns - 1, Math.floor(x * columns)) + columns * Math.min(rows - 1, Math.floor(y * rows));
    const counts = cells.get(cell) ?? [cell, 0, 0, 0, 0];
    counts[layer]++;
    if (replay) counts[4]++;
    cells.set(cell, counts);
  };
  const routes: Route[] = [];
  let active: Route | undefined,
    prev: Slot | undefined,
    start = 0;
  for (let s = 0; s < 60; s++) {
    const slot = data.slots[s],
      p = slot?.point;
    if (slot && p) mark(p.xy, p.side, 1, p.source === "replay");
    if (!slot || !p || slot.side === undefined || slot.cut) {
      active = undefined;
      prev = undefined;
      continue;
    }
    const last = prev?.point,
      dt = last ? p.at - last.at : 0;
    if (
      !active ||
      !last ||
      prev?.side !== slot.side ||
      prev?.arena !== slot.arena ||
      prev?.segment !== slot.segment ||
      last.source !== p.source ||
      dt <= 0 ||
      dt > 1750 ||
      p.seq <= last.seq ||
      Math.hypot(p.xy[0] - last.xy[0], p.xy[1] - last.xy[1]) > 3 * dt + 180
    ) {
      start = p.at;
      active = { at: new Date(start).toISOString(), points: [], source: p.source, zoneTrail: "" };
    }
    const [x, y] = normalize(p.xy, slot.side);
    const px = Math.round(x * 10000) / 10000, py = Math.round(y * 10000) / 10000;
    active.points.push([p.at - start, px, py]);
    active.zoneTrail += String(Math.min(2, Math.floor(py * 3)) * 3 + Math.min(2, Math.floor(px * 3)));
    if (active.points.length === 2) routes.push(active);
    prev = slot;
  }
  for (const e of Object.values(data.events)) {
    const side = eventSide(data.slots, e);
    if (side !== undefined) mark(e.xy, side, e.layer === "touches" ? 2 : 3);
  }
  return { bins: [...cells.values()], routes };
}

// Live samples and replay positions have different clocks. Only compare sources with an explicit
// shared game key. Reconnects contribute to one live source; duplicate replay files compete separately.
async function excludedPositionCaptures(
  pool: Pick<Pool, "query">, guild: string, generatedAt: string, partial: string
) {
  const { rows } = await pool.query<{ discord_id: string; capture: string; period: Period }>(`
    WITH members AS (SELECT id,discord_id FROM norm_stats.members WHERE guild_id=$1 AND link IS NOT NULL),
    known AS (
      SELECT s.member_id,s.capture,s.game_key::text AS game,false AS replay FROM members m
      JOIN norm_stats.capture_summaries s ON s.member_id=m.id WHERE s.game_key IS NOT NULL
      UNION ALL SELECT r.member_id,r.capture,r.game_key::text,true FROM members m
      JOIN norm_stats.replay_summaries r ON r.member_id=m.id WHERE r.game_key IS NOT NULL
      UNION ALL SELECT l.member_id,l.capture,lower(l.payload->>'gameKey'),false FROM members m
      JOIN norm_stats.records l ON l.member_id=m.id AND l.seq=0 AND l.payload->>'kind'='start'
      WHERE l.payload->>'gameKey' IS NOT NULL AND NOT EXISTS (
        SELECT 1 FROM norm_stats.capture_summaries s WHERE s.member_id=l.member_id
          AND s.capture=l.capture AND s.game_key IS NOT NULL)
    ), duplicate_games AS (
      SELECT member_id,game FROM known GROUP BY member_id,game HAVING bool_or(replay) AND count(DISTINCT capture)>1
    ), minutes AS (
      SELECT k.*,a.minute,a.field_bins FROM duplicate_games d JOIN known k USING(member_id,game)
      JOIN norm_stats.analytics_minutes a USING(member_id,capture)
      WHERE a.field_bins IS NOT NULL AND a.minute<date_trunc('minute',$2::timestamptz)
      UNION ALL SELECT k.*,date_trunc('minute',$2::timestamptz),p.field_bins FROM duplicate_games d
      JOIN known k USING(member_id,game) JOIN members m ON m.id=k.member_id
      JOIN jsonb_to_recordset($3::jsonb) p(discord_id text,capture uuid,field_bins jsonb)
        ON p.discord_id=m.discord_id AND p.capture=k.capture WHERE p.field_bins IS NOT NULL
    ), covered AS (
      SELECT member_id,game,capture,replay,period,sum(seconds) AS seconds FROM minutes
      CROSS JOIN LATERAL (SELECT sum((cell->>1)::int) AS seconds FROM jsonb_array_elements(field_bins) cell) b
      CROSS JOIN (VALUES ('all',NULL::int),('week',6),('month',29),('quarter',89)) w(period,days)
      WHERE seconds>0 AND (days IS NULL OR
        (minute AT TIME ZONE 'UTC')::date>=($2::timestamptz AT TIME ZONE 'UTC')::date-days)
      GROUP BY member_id,game,capture,replay,period
    ), sources AS (
      SELECT member_id,game,period,CASE WHEN replay THEN capture END AS replay_capture,sum(seconds) AS seconds
      FROM covered GROUP BY member_id,game,period,CASE WHEN replay THEN capture END
    ), preferred AS (
      SELECT DISTINCT ON(member_id,game,period) member_id,game,period,replay_capture FROM sources
      ORDER BY member_id,game,period,seconds DESC,replay_capture NULLS LAST
    )
    SELECT m.discord_id,c.capture,c.period FROM covered c JOIN preferred p USING(member_id,game,period)
    JOIN members m ON m.id=c.member_id WHERE (CASE WHEN c.replay THEN c.capture END) IS DISTINCT FROM p.replay_capture
    `, [guild, generatedAt, partial]);
  return JSON.stringify(rows);
}

// Aggregate sparse minute histograms without shipping raw frames or loading the entire history into Node.
export async function readAnalyticsFields(
  pool: Pick<Pool, "query">, guild: string, generatedAt: string, partial: string, boostIndex: number
) {
  const result = new Map<string, Record<Period, ReturnType<typeof emptyField>>>();
  const get = (id: string, period: Period) => {
    let byPeriod = result.get(id);
    if (!byPeriod) {
      byPeriod = { all: emptyField(), month: emptyField(), quarter: emptyField(), week: emptyField() };
      result.set(id, byPeriod);
    }
    return byPeriod[period];
  };
  const excluded = await excludedPositionCaptures(pool, guild, generatedAt, partial);
  const { rows: grid } = await pool.query<{
    discord_id: string;
    cell: number;
    period: Period;
    occupancy: string;
    touches: string;
    replay: string;
  }>(
    `
    WITH day AS (SELECT date_trunc('day',$2::timestamptz AT TIME ZONE 'UTC') AT TIME ZONE 'UTC' AS today),
    bins AS (
      SELECT m.discord_id,a.capture,a.minute,a.field_bins FROM norm_stats.members m
      JOIN norm_stats.analytics_minutes a ON a.member_id=m.id WHERE m.guild_id=$1 AND m.link IS NOT NULL
      AND a.field_bins IS NOT NULL AND a.minute<date_trunc('minute',$2::timestamptz)
      UNION ALL SELECT p.discord_id,p.capture,date_trunc('minute',$2::timestamptz),p.field_bins FROM
      jsonb_to_recordset($3::jsonb) p(discord_id text,capture uuid,field_bins jsonb))
    SELECT a.discord_id,r.period,(b.value->>0)::int AS cell,
      sum((b.value->>1)::int) FILTER (WHERE x.capture IS NULL) AS occupancy,sum((b.value->>2)::int) AS touches,
      sum((b.value->>4)::int) FILTER (WHERE x.capture IS NULL) AS replay
    FROM bins a CROSS JOIN day
    CROSS JOIN LATERAL jsonb_array_elements(a.field_bins) b(value)
    CROSS JOIN (VALUES ('all',NULL::int),('week',6),('month',29),('quarter',89)) r(period,days)
    LEFT JOIN jsonb_to_recordset($4::jsonb) x(discord_id text,capture uuid,period text)
      ON x.discord_id=a.discord_id AND x.capture=a.capture AND x.period=r.period
    WHERE r.days IS NULL OR a.minute>=day.today-r.days*interval '1 day'
    GROUP BY a.discord_id,r.period,cell ORDER BY cell`,
    [guild, generatedAt, partial, excluded]
  );
  for (const r of grid) {
    const f = get(r.discord_id, r.period);
    f.replaySeconds += Number(r.replay);
    f.liveSeconds += Number(r.occupancy) - Number(r.replay);
    for (const layer of ["occupancy", "touches"] as const) {
      const n = Number(r[layer]);
      if (n) f[layer].push([r.cell, n]);
    }
  }
  const pickups = await readBoostPadMaps(pool, guild, generatedAt, partial, boostIndex, standardArenas,
    columns, rows, halfWidth, halfLength);
  for (const r of pickups) {
    const field = get(r.discord_id, r.period);
    field.pickups = r.cells;
    field.boostPickups = {
      liveMapped: r.live_mapped, observed: r.observed, replayGames: r.replay_games, replayMapped: r.replay_mapped,
    };
  }
  // Count movements within continuous minute routes only. Two consecutive observations establish a
  // zone visit. A one-frame wobble across a boundary does not split a visit or manufacture a return.
  // Older indexed routes already have normalized positions. Derive their trail from those positions
  // so existing imports participate immediately. New minutes store the trail when indexed.
  const { rows: patterns } = await pool.query<{
    discord_id: string; period: Period; pattern: string; passes: string; recordings: string; sequences: string;
  }>(
    `WITH day AS (SELECT ($2::timestamptz AT TIME ZONE 'UTC')::date AS today),
    routes AS (
      SELECT m.discord_id,a.capture,a.minute,a.field_routes FROM norm_stats.members m
      JOIN norm_stats.analytics_minutes a ON a.member_id=m.id
      WHERE m.guild_id=$1 AND m.link IS NOT NULL AND a.field_routes IS NOT NULL
        AND a.minute<date_trunc('minute',$2::timestamptz)
      UNION ALL SELECT p.discord_id,p.capture,date_trunc('minute',$2::timestamptz),p.field_routes
        FROM jsonb_to_recordset($3::jsonb) p(discord_id text,capture uuid,field_routes jsonb)
        WHERE p.field_routes IS NOT NULL),
    visits AS MATERIALIZED (
      SELECT a.discord_id,a.capture,day.today-(a.minute AT TIME ZONE 'UTC')::date AS age,
        (SELECT regexp_replace(string_agg(z.hit[1],'' ORDER BY z.n),'([0-8])\\1+','\\1','g')
         FROM regexp_matches(coalesce(r.value->>'zoneTrail',(
           SELECT string_agg((least(2, floor((pt.value->>2)::numeric * 3)::int)*3 +
             least(2, floor((pt.value->>1)::numeric * 3)::int))::text,'' ORDER BY pt.n)
           FROM jsonb_array_elements(r.value->'points') WITH ORDINALITY pt(value,n)
         )),'([0-8])\\1+','g') WITH ORDINALITY z(hit,n)) AS zones
      FROM routes a CROSS JOIN day CROSS JOIN LATERAL jsonb_array_elements(a.field_routes) r(value)),
    passages AS (
      SELECT discord_id,capture,age,substring(zones FROM i FOR 3) AS pattern,count(*) AS passes
      FROM visits CROSS JOIN LATERAL generate_series(1,length(zones)-2) i
      GROUP BY discord_id,capture,age,pattern),
    totals AS (
      SELECT discord_id,period,pattern,sum(passes) AS passes,count(DISTINCT capture) AS recordings,
        sign((right(pattern,1)::int/3)-(left(pattern,1)::int/3)) AS direction
      FROM passages CROSS JOIN (VALUES ('all',NULL::int),('week',7),('month',30),('quarter',90)) w(period,days)
      WHERE (days IS NULL OR age<days) AND NOT EXISTS (
        SELECT 1 FROM jsonb_to_recordset($4::jsonb) x(discord_id text,capture uuid,period text)
        WHERE x.discord_id=passages.discord_id AND x.capture=passages.capture AND x.period=w.period)
      GROUP BY discord_id,period,pattern),
    ranked AS (
      SELECT *,sum(passes) OVER (PARTITION BY discord_id,period) AS sequences,
        row_number() OVER (PARTITION BY discord_id,period,direction
          ORDER BY passes DESC,recordings DESC,pattern) AS rank
      FROM totals)
    SELECT * FROM ranked WHERE rank<=5 ORDER BY passes DESC,recordings DESC,pattern`,
    [guild, generatedAt, partial, excluded]
  );
  for (const r of patterns) {
    const travel = get(r.discord_id, r.period).travel;
    travel.sequences = Number(r.sequences);
    if (Number(r.passes) >= 2) travel.patterns.push({
      passes: Number(r.passes), recordings: Number(r.recordings),
      zones: [Number(r.pattern[0]), Number(r.pattern[1]), Number(r.pattern[2])],
    });
  }
  // Choose the newest minutes after source selection; the preferred track can differ by period.
  // A minute can contain several disconnected sequences.
  const { rows: examples } = await pool.query<{ discord_id: string; routes: Route[]; period: Period }>(
    `
    WITH day AS (SELECT date_trunc('day',$2::timestamptz AT TIME ZONE 'UTC') AT TIME ZONE 'UTC' AS today),
    periods(period,days) AS (VALUES ('all',NULL::int),('week',6),('month',29),('quarter',89)),
    excluded AS (SELECT * FROM jsonb_to_recordset($4::jsonb) x(discord_id text,capture uuid,period text))
    SELECT m.discord_id,a.field_routes AS routes,w.period
    FROM norm_stats.members m CROSS JOIN day CROSS JOIN periods w CROSS JOIN LATERAL (
      SELECT minute,field_routes FROM norm_stats.analytics_minutes WHERE member_id=m.id AND field_routes IS NOT NULL
        AND minute<date_trunc('minute',$2::timestamptz)
        AND (w.days IS NULL OR minute>=day.today-w.days*interval '1 day')
        AND NOT EXISTS (SELECT 1 FROM excluded x WHERE x.discord_id=m.discord_id
          AND x.period=w.period AND x.capture=analytics_minutes.capture)
        ORDER BY minute DESC FETCH FIRST 3 ROWS WITH TIES
    ) a WHERE m.guild_id=$1 AND m.link IS NOT NULL
    UNION ALL SELECT p.discord_id,p.field_routes,w.period FROM jsonb_to_recordset($3::jsonb)
      p(discord_id text,capture uuid,field_routes jsonb) CROSS JOIN periods w
    WHERE p.field_routes IS NOT NULL AND NOT EXISTS (SELECT 1 FROM excluded x WHERE
      x.discord_id=p.discord_id AND x.period=w.period AND x.capture=p.capture)`,
    [guild, generatedAt, partial, excluded]
  );
  for (const r of examples) {
    const f = get(r.discord_id, r.period);
    for (const { at, points, source } of r.routes) f.routes.push({ at, points, source });
    f.routes.sort((a, b) => b.at.localeCompare(a.at));
    f.routes.splice(3);
  }
  return result;
}
