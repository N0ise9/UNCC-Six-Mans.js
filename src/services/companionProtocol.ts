type Fields = Record<string, unknown>;
type Rule = (value: unknown) => boolean;

export const uuid = (v: unknown): v is string =>
  typeof v === "string" && /^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i.test(v);
export const snowflake = (v: unknown): v is string => typeof v === "string" && /^\d{17,20}$/.test(v);

export function parseTrainingRequest(item: string) {
  const request = /^training\/([1-4])\/(all|pro|ssl|elite)(\/sample)?$/.exec(item);
  return request ? { sample: !!request[3], size: Number(request[1]), source: request[2] } : null;
}

// The same bounded catalog key is validated by the relay and the host. Keep the
// original empty and time.id keys for older browsers and unfiltered requests.
export function parseWalkthroughCatalog(key: string) {
  const cursor = /^(?:(\d{1,13})\.([0-9a-f]{32}))?(?:\?(.*))?$/.exec(key);
  if (!cursor) return null;
  const [, stamp, id, query] = cursor;
  const filter = query === undefined ? null :
    /^day=(\d{4}-\d\d-\d\d|)&size=([1-8]?)&offset=(0|[1-9]\d{0,8})&player=(\d{17,20}|)$/.exec(query);
  if (query !== undefined && !filter) return null;
  const [, day, size, start, player] = filter ?? [];
  const offset = Number(start ?? 0);
  if (filter && !day && !size && !offset && !player) return null;
  if (offset && id) return null;
  if (day && (day.startsWith("0000") || !Number.isFinite(Date.parse(day)) ||
    new Date(day).toISOString().slice(0, 10) !== day)) return null;
  return {
    day: day || null,
    id: id ?? null,
    offset,
    player: player || null,
    size: size ? Number(size) : null,
    time: stamp ? new Date(Number(stamp)) : null,
  };
}

export const playerId = (v: unknown): v is string =>
  typeof v === "string" && /^[A-Za-z0-9_-]{1,32}\|[A-Za-z0-9_.:-]{1,128}\|\d{1,3}$/.test(v);
export function normalizeEpicPlayerId(value: unknown): string | undefined {
  if (typeof value !== "string") return undefined;
  const match = /^(?:([0-9a-f]{32})|Epic\|([0-9a-f]{32})\|0)$/i.exec(value.trim());
  return match ? `Epic|${(match[1] ?? match[2]).toLowerCase()}|0` : undefined;
}
export const object = (v: unknown): v is Fields => typeof v === "object" && v !== null && !Array.isArray(v);
const number: Rule = v => typeof v === "number" && Number.isFinite(v) && Math.abs(v) <= 1e7;
const bool: Rule = v => typeof v === "boolean";
const team: Rule = v => v === 0 || v === 1;
const oneOf = (values: string[]): Rule => v => typeof v === "string" && values.includes(v);
const utc: Rule = v => {
  if (typeof v !== "string" || !/^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,7})?Z$/.test(v) ||
      v.startsWith("0000")) return false;
  const ms = Date.parse(v);
  return Number.isFinite(ms) && new Date(ms).toISOString().slice(0, 19) === v.slice(0, 19);
};
const fields = (keys: string, rule: Rule): Record<string, Rule> =>
  Object.fromEntries(keys.split(" ").map(k => [k, rule]));
function shape(v: unknown, rules: Record<string, Rule>, required: string[] = []): boolean {
  return object(v) && required.every(k => Object.hasOwn(v, k)) &&
    Object.keys(v).every(k => Object.hasOwn(rules, k) && rules[k](v[k]));
}
const axes = fields("X Y Z", number);
const vector: Rule = v => shape(v, axes, ["X", "Y", "Z"]);
const fourAxes = { ...axes, W: number };
const quaternion: Rule = v => shape(v, fourAxes, ["X", "Y", "Z", "W"]);
const byte: Rule = v => typeof v === "number" && Number.isInteger(v) && v >= 0 && v <= 255;
const boundedInteger = (max: number, min = 0): Rule =>
  v => typeof v === "number" && Number.isInteger(v) && v >= min && v <= max;
const replayArena: Rule = v => typeof v === "string" && (v === "Unknown" || /^[a-z0-9_]{1,64}_p$/i.test(v));
const teamCount = boundedInteger(8, 1);
const pickupCount = boundedInteger(100000);
const padCoordinate = boundedInteger(10000, -10000);
const padSites: Rule = v => Array.isArray(v) && v.length <= 128 && v.every(p => Array.isArray(p) && p.length === 4
  && team(p[0]) && padCoordinate(p[1]) && padCoordinate(p[2]) && pickupCount(p[3]) && p[3] > 0);
const replayCounters = fields("Score Goals Shots Assists Saves", boundedInteger(10000000));
const coachFields: Record<string, Record<string, Rule>> = {
  clock: { boost: boundedInteger(100), overtime: bool, seconds: boundedInteger(21600) },
  goal: { TeamNum: team },
  kickoff: { TeamNum: team, nextShotTeam: team, nextTeam: team, role: oneOf(["taker", "cheat", "boost", "other"]) },
  pickup: { Location: vector, TeamNum: team, pad: oneOf(["big", "small"]) },
  shot: { Location: vector, TeamNum: team, scored: bool },
  start: { exactStart: bool, sharedGame: v => typeof v === "string" && /^[0-9a-f]{64}$/.test(v) },
  touch: { Location: vector, TeamNum: team, nextTeam: team },
};
const coachRequired: Record<string,string[]> = {
  clock: ["seconds"], goal: ["TeamNum"], kickoff: ["TeamNum", "role"], pickup: ["TeamNum", "Location", "pad"],
  shot: ["TeamNum"], start: ["exactStart"], touch: ["TeamNum", "Location"],
};
export const replayMechanicNames = ["AirDribble", "DoubleTouch", "Whiff", "OwnGoal", "Flick", "Wavedash",
  "HalfFlip", "SpeedFlip", "FlipReset"] as const;
const mechanicCounts = fields(replayMechanicNames.join(" "), boundedInteger(100000));
const replaySelf: Rule = v => object(v) && Object.keys(replayCounters).some(key => Object.hasOwn(v, key)) &&
  shape(v, { ...replayCounters, TeamNum: team });
const selfRules = {
  ...fields("Score Goals Shots Assists Saves Touches CarTouches Demos Boost Speed", number),
  ...fields("bHasCar bBoosting bOnGround bOnWall bPowersliding bDemolished bSupersonic", bool),
  ...fields("Location Position", vector),
  TeamNum: team,
};
const self: Rule = v => shape(v, selfRules);
const gameRules: Record<string, Rule> = {
  ...fields("PlaylistId TimeSeconds ballSpeed blueScore orangeScore", number),
  ballTeam: v => team(v) || v === 255,
  ...fields("bOvertime bReplay bHasWinner", bool),
  Arena: oneOf(["Stadium_P", "Stadium_Foggy_P", "Stadium_Winter_P", "EuroStadium_P", "EuroStadium_Night_P",
    "TrainStation_P", "TrainStation_Dawn_P", "Park_P", "Park_Night_P", "Park_Rainy_P", "Wasteland_P",
    "Wasteland_Night_P", "NeoTokyo_Standard_P", "Underwater_P", "Farm_P", "BeckwithPark_P", "UtopiaStadium_P",
    "UtopiaStadium_Dusk_P", "UtopiaStadium_Snow_P", "cs_p", "Beach_P", "Beach_Night_P", "CHN_Stadium_P",
    "CHN_Stadium_Day_P", "HoopsStadium_P"]),
};
const game: Rule = v => shape(v, gameRules);
const rules: Record<string, Record<string, Rule>> = {
  BallHit: { Location: vector, PostHitSpeed: number, PreHitSpeed: number },
  BoostPickup: { BoostAmount: number, Location: vector },
  CountdownBegin: {},
  CrossbarHit: { BallLocation: vector, BallSpeed: number },
  GoalScored: { GoalSpeed: number, ImpactLocation: vector, ownAssist: bool, ownGoalScored: bool, team },
  MatchPaused: {},
  MatchUnpaused: {},
  RoundStarted: {},
  StatfeedEvent: { stat: oneOf("Demolish Save EpicSave Shot Goal Assist Center Clear AerialGoal FirstTouch HatTrick"
    .split(" ")) },
  end: { partial: bool, reason: oneOf(["match-ended", "stopped", "disconnected", "identity-changed", "match-changed",
    "left-match", "replay-playback", "player-left", "player-absent"]), winnerTeam: team },
  replayBoost: { Arena: replayArena, gameKey: uuid, pads: padSites, pickups: pickupCount },
  replayMechanics: {
    counts: v => object(v) && Object.keys(v).length > 0 && shape(v, mechanicCounts), gameKey: uuid,
  },
  replayPosition: {
    Arena: replayArena,
    TeamNum: team,
    segment: v => typeof v === "number" && Number.isInteger(v) && v >= 0 && v <= 2147483647,
    ...fields("Location Velocity AngularVelocity DodgeImpulse DodgeTorque", vector),
    ...fields("BallLocation BallVelocity BallAngularVelocity", vector),
    ...fields("Rotation BallRotation", quaternion),
    ...fields("Steer Throttle CameraPitch CameraYaw", byte),
    ...fields("BlueCount OrangeCount", teamCount),
    ...fields("Jump DoubleJump Dodge", bool),
  },
  replaySummary: {
    Arena: replayArena, BlueCount: teamCount, OrangeCount: teamCount, durationMs: boundedInteger(21600000),
    gameKey: uuid, self: replaySelf,
  },
  sample: { game, self },
  start: { gameKey: uuid, session: uuid, version: v => v === 1 },
};
const required: Record<string, string[]> = {
  StatfeedEvent: ["stat"], end: ["partial", "reason"], replayBoost: ["Arena", "pads", "pickups"],
  replayMechanics: ["counts"],
  replayPosition: ["TeamNum", "Arena", "Location", "segment"], replaySummary: ["self"],
  sample: ["self", "game"], start: ["session", "version"],
};
for (const [kind, spec] of Object.entries(rules)) {
  spec.kind = value => value === kind;
  spec.utc = utc;
  required[kind] = ["utc", ...(required[kind] ?? [])];
}
export interface CaptureEntry {
  capture: string;
  record: Fields;
  seq: number;
}
// Series frames travel exclusively via the roster-authorized v7 channel. The personal schema never accepts them.
const seriesDigest = (v: unknown): v is string => typeof v === "string" && /^[0-9a-f]{64}$/.test(v);
const seriesPlayer = {
  ...selfRules, ...replayCounters, ...fields("Touches CarTouches Demos", boundedInteger(10000000)),
  ...fields("Velocity AngularVelocity DodgeImpulse DodgeTorque", vector), Rotation: quaternion,
  ...fields("Steer Throttle CameraPitch CameraYaw", byte), ...fields("Jump DoubleJump Dodge", bool),
  Boost: (v: unknown) => typeof v === "number" && v >= 0 && v <= 100,
  Speed: (v: unknown) => typeof v === "number" && v >= 0 && v <= 1000,
  boostPickups: pickupCount,
  id: seriesDigest,
  mechanics: (v: unknown) => object(v) && Object.keys(v).length > 0 && shape(v, mechanicCounts),
  slot: boundedInteger(15),
};
const seriesGame = {
  ...gameRules, Arena: replayArena, ...fields("BallLocation BallVelocity BallAngularVelocity", vector),
  BallRotation: quaternion, ...fields("blueScore orangeScore", boundedInteger(100000)), winnerTeam: team };
export interface SeriesFrame {
  kind: "seriesFrame"; series: string; match: string; source: "live" | "replay";
  startedAt: string; utc: string; players: (Fields & { slot: number; id: string | null; TeamNum: 0 | 1 })[];
  game: Fields; complete?: boolean; privateMatch?: true;
}
export function validSeriesEntry(v: unknown, format: 7 | 8 = 7): v is CaptureEntry & {record: SeriesFrame} {
  if (!object(v) || Object.keys(v).length !== 3 || !uuid(v.capture) || !boundedInteger(2147483647)(v.seq) ||
      !object(v.record)) return false;
  const replay = v.record.source === "replay";
  const partial = format === 8;
  if (partial && (!replay || v.record.privateMatch !== true)) return false;
  const playerRules = partial
    ? { ...seriesPlayer, id: (id: unknown) => id === null || seriesDigest(id) } : seriesPlayer;
  const players: Rule = p => Array.isArray(p) && p.length >= 2 && p.length <= 16 && p.length % 2 === 0 &&
    p.every(row => shape(row, playerRules, ["slot", "id", "TeamNum"]) &&
      (replay || (!Object.hasOwn(row, "mechanics") && !Object.hasOwn(row, "boostPickups")))) &&
    (!partial || (p.some(row => row.id === null) && p.some(row => row.id !== null)));
  return shape(v.record, {
    ...(partial ? {privateMatch: (value: unknown) => value === true} : {}),
    complete: bool, game: g => shape(g, seriesGame), kind: k => k === "seriesFrame", match: seriesDigest,
    players, series: snowflake, source: oneOf(["live", "replay"]), startedAt: utc, utc,
  }, ["kind", "series", "match", "startedAt", "source", "utc", "players", "game"]);
}
export interface ContextPosition { X: number; Y: number; Z: number }
export interface ContextCar extends Partial<ContextPosition> { car?: Fields; slot?: number; walkthroughTag?: string }
type HeaderCounters = Partial<Record<"Score" | "Goals" | "Shots" | "Saves" | "Assists", number>>;
export interface ReplayContextScoreboard {
  selfTeam: 0 | 1; teamSize: number; opponentSize?: number;
  self: HeaderCounters; teammates: HeaderCounters[]; opponents: HeaderCounters[];
}
export interface PlayerContext {
  kind: "playerContext"; source: "live" | "replay"; utc: string; second: number; gameKey?: string;
  selfTeam: 0 | 1; teamSize?: number; opponentSize?: number;
  self: ContextCar; ball?: ContextPosition; teammates: ContextCar[]; opponents: ContextCar[];
  finalScoreboard?: ReplayContextScoreboard;
}
const positionBounds = fields("X Y Z", v => typeof v === "number" && Number.isFinite(v) && Math.abs(v) <= 30000);
const contextPosition: Rule = v => shape(v, positionBounds, ["X", "Y", "Z"]);
const contextTelemetry: Rule = v => object(v) && Object.keys(v).length > 0 && shape(v, {
  ...replayCounters, ...fields("Touches CarTouches Demos", boundedInteger(10000000)),
  ...fields("bHasCar bBoosting bOnGround bOnWall bPowersliding bDemolished bSupersonic Jump DoubleJump Dodge", bool),
  ...fields("Velocity AngularVelocity DodgeImpulse DodgeTorque", vector), Rotation: quaternion,
  ...fields("Steer Throttle CameraPitch CameraYaw", byte), Boost: seriesPlayer.Boost, Speed: seriesPlayer.Speed,
});
const contextSelf = { ...positionBounds, car: contextTelemetry };
const contextGuest = { ...contextSelf, slot: boundedInteger(7) };
const taggedGuest = { ...contextGuest, walkthroughTag: seriesDigest };
function contextCar(v: unknown, rules: Record<string, Rule>): boolean {
  if (!object(v) || !shape(v, rules)) return false;
  if (Object.hasOwn(v, "walkthroughTag") && !Object.hasOwn(v, "slot")) return false;
  // The live feed can provide scoreboard or boost with no location. Partial coordinates have no spatial meaning.
  const axes = ["X","Y","Z"].filter(axis => Object.hasOwn(v, axis)).length;
  return axes === 3 || (axes === 0 && Object.hasOwn(v, "car"));
}
const contextCars = (max: number, rules: Record<string, Rule> = contextGuest): Rule => v => {
  if (!Array.isArray(v) || v.length > max || !v.every(car => contextCar(car, rules))) return false;
  const slots = v.map(car => car.slot).filter(slot => slot !== undefined);
  return slots.length === new Set(slots).size;
};
const playerContextRules = {
  ball: contextPosition, gameKey: uuid, kind: oneOf(["playerContext"]),
  opponentSize: teamCount, opponents: contextCars(8),
  second: boundedInteger(86400), self: (v: unknown) => contextCar(v, contextSelf), selfTeam: team,
  source: oneOf(["live", "replay"]),
  teamSize: teamCount, teammates: contextCars(7), utc,
};
const headerCar: Rule = v => object(v) && Object.keys(v).length > 0 && shape(v, replayCounters);
const headerSide = (max: number): Rule => v => Array.isArray(v) && v.length <= max && v.every(headerCar);
const headerRules = {
  opponentSize: teamCount, opponents: headerSide(8), self: headerCar, selfTeam: team,
  teamSize: teamCount, teammates: headerSide(7),
};
const finalScoreboard: Rule = v => {
  if (!shape(v, headerRules, ["self","selfTeam","teamSize","teammates","opponents"])) return false;
  const board = v as ReplayContextScoreboard;
  return board.teammates.length < board.teamSize && board.opponents.length <= (board.opponentSize ?? 0) &&
    board.teammates.length + board.opponents.length > 0;
};
const replayContextRules = { ...playerContextRules, finalScoreboard };
export type PlayerContextFormat = 9 | 10 | 11;
const contextFormats: Record<PlayerContextFormat, Record<string, Rule>> = {
  10: replayContextRules,
  11: { ...replayContextRules, opponents: contextCars(8, taggedGuest), teammates: contextCars(7, taggedGuest) },
  9: playerContextRules,
};
export function validPlayerContext(v: unknown, format: PlayerContextFormat = 9):
  v is { capture: string; record: PlayerContext } {
  if (!object(v) || Object.keys(v).length !== 2 || !uuid(v.capture) ||
      !shape(v.record, contextFormats[format],
        ["kind","utc","second","source","self","selfTeam","teammates","opponents"])) {
    return false;
  }
  const frame = v.record as PlayerContext;
  if (format === 11) {
    const tags = [...frame.teammates, ...frame.opponents].map(car => car.walkthroughTag).filter(Boolean);
    if (new Set(tags).size !== tags.length) return false;
  }
  return (frame.source === "replay" || (format !== 10 && !frame.finalScoreboard)) &&
    frame.teammates.length + frame.opponents.length > 0 &&
    frame.teammates.length < (frame.teamSize ?? 8) && frame.opponents.length <= (frame.opponentSize ?? 8);
}
export function validEntry(v: unknown): v is CaptureEntry {
  if (!object(v) || !uuid(v.capture) || typeof v.seq !== "number" || !Number.isSafeInteger(v.seq)
    || v.seq < 0 || v.seq > 2147483647 || !object(v.record)) return false;
  const r = v.record;
  if (r.kind === "replayCoach") {
    const event = r.event;
    if (typeof event !== "string" || !Object.hasOwn(coachFields, event) ||
        v.seq < 1000000000 || v.seq > 1000016000) return false;
    if ((event === "start") !== (v.seq === 1000000000) || (event === "start" && r.ms !== 0)) return false;
    const spec = { event: (e: unknown) => e === event, kind: (k: unknown) => k === "replayCoach",
      ms: boundedInteger(21600000), utc, ...coachFields[event] };
    return shape(r, spec, ["kind", "event", "utc", "ms", ...coachRequired[event]]);
  }
  if (typeof r.kind !== "string" || !Object.hasOwn(rules, r.kind)) return false;
  if (r.kind === "start" && (r.session !== v.capture || v.seq !== 0)) return false;
  if (r.kind === "replaySummary" && v.seq !== 2147483647) return false;
  if (r.kind === "replayMechanics" && v.seq !== 2147483646) return false;
  if (!shape(r, rules[r.kind], required[r.kind])) return false;
  if (r.kind === "replayBoost") {
    const pads = r.pads as number[][];
    return v.seq === 2147483645 && new Set(pads.map(([side, x, y]) => [side, x, y].join(","))).size === pads.length
      && pads.reduce((n, pad) => n + pad[3], 0) <= (r.pickups as number);
  }
  return true;
}
