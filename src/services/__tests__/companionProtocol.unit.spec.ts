import { gzipSync, gunzipSync } from "node:zlib";
import { inspectTelemetryBatch } from "../../runtime/telemetryBatch";
import { normalizeEpicPlayerId, validEntry, validPlayerContext } from "../companionProtocol";

describe("walkthrough context uploads", () => {
  const capture = "4befae77-aad3-4964-a9ee-df1373a26b31";
  const self = { X: 10, Y: 20, Z: 30 };
  const walkthroughTag = "ab".repeat(32);
  const guest = { ...self, slot: 0, walkthroughTag };
  const frame = { kind: "playerContext", source: "live", utc: "2026-12-01T13:00:01Z", second: 1,
    self, selfTeam: 0, teamSize: 2, opponentSize: 1, teammates: [guest], opponents: [self] };

  it("accepts stable guest seats only from compatible uploaders", () => {
    expect(validPlayerContext({ capture, record: frame }, 11)).toBe(true);
    expect(validPlayerContext({ capture, record: frame }, 9)).toBe(false);
    expect(validPlayerContext({ capture, record: { ...frame, source: "replay" } }, 10)).toBe(false);
    for (const changes of [{ self: guest }, { opponents: [guest] }, { teammates: [{ ...self, walkthroughTag }] },
      { teammates: [{ ...guest, walkthroughTag: walkthroughTag.toUpperCase() }] },
      { teammates: [{ ...guest, walkthroughTag: walkthroughTag.slice(1) }] },
      { teammates: [{ ...guest, playerId: "Steam|123|0" }] }]) {
      expect(validPlayerContext({ capture, record: { ...frame, ...changes } }, 11)).toBe(false);
    }
  });

  it("restricts headers to replay uploads and keeps untagged cars valid", () => {
    const finalScoreboard = { selfTeam: 0, teamSize: 2, opponentSize: 1,
      self: { Goals: 0 }, teammates: [{ Goals: 1 }], opponents: [{ Goals: 0 }] };
    expect(validPlayerContext({ capture, record: { ...frame, finalScoreboard } }, 11)).toBe(false);
    expect(validPlayerContext({ capture, record: { ...frame, source: "replay", finalScoreboard } }, 11)).toBe(true);
    expect(validPlayerContext({ capture, record: { ...frame, teammates: [self] } }, 11)).toBe(true);
  });
});

describe("normalizeEpicPlayerId", () => {
  const id = "0123456789abcdef0123456789abcdef";

  it.each([id, "  " + id.toUpperCase() + " ", "Epic|" + id.toUpperCase() + "|0"])(
    "normalizes the primary Epic account %s",
    value => expect(normalizeEpicPlayerId(value)).toBe("Epic|" + id + "|0")
  );

  it.each([null, "", "Player Name", id.slice(1), id + "a", id.slice(1) + "z", "Epic|" + id,
    "Steam|" + id + "|0", id + "|0", "Epic|" + id + "|1", "Epic|" + id + "|00"])(
    "rejects invalid or guest account %s",
    value => expect(normalizeEpicPlayerId(value)).toBeUndefined()
  );
});

describe("saved replay scoreboards", () => {
  const capture = "4befae77-aad3-4964-a9ee-df1373a26b31";
  const record = { kind: "replaySummary", utc: "2026-12-01T13:00:01Z", self: { Score: 153, Saves: 0 } };
  const entry = { capture, record, seq: 2147483647 };
  it("accepts even a single measured zero and restricts summary records to their reserved sequence", () => {
    expect(validEntry(entry)).toBe(true);
    expect(validEntry({ ...entry, record: { ...record, self: { Shots: 0 }, Arena: "Future_Field_P",
      durationMs: 4000, BlueCount: 2, OrangeCount: 2, gameKey: capture } })).toBe(true);
    expect(validEntry({ ...entry, seq: 1 })).toBe(false);
    for (const changes of [{ self: {} }, { self: { TeamNum: 1 } }, { self: { Saves: -1 } }, { self: { Shots: 1.5 } },
      { self: { Score: 12, Name: "private" } }, { matchGuid: capture }, { winnerTeam: 0 }, { durationMs: 21600001 }]) {
      expect(validEntry({ ...entry, record: { ...record, ...changes } })).toBe(false);
    }
  });
});

describe("replay coaching records", () => {
  it("keeps shared game anchors on replays and validates each owner-only event independently", async () => {
    const capture = "4befae77-aad3-4964-a9ee-df1373a26b31";
    const base = {kind:"replayCoach",utc:"2026-12-01T13:00:01Z",ms:0};
    const anchor = {capture,seq:1000000000,record:{...base,event:"start",exactStart:true,sharedGame:"a".repeat(64)}};
    const touch = {capture,seq:1000000001,record:{...base,event:"touch",TeamNum:1,nextTeam:0,Location:{X:2,Y:0,Z:14}}};
    expect(validEntry(anchor)).toBe(true);
    expect(validEntry(touch)).toBe(true);
    for(const entry of [{...anchor,seq:20},{...anchor,record:{...anchor.record,ms:1}},
      {...touch,record:{...touch.record,name:"opponent"}},{...touch,record:{...touch.record,event:"clock"}},
      {...touch,record:{...touch.record,nextTeam:4}}]) expect(validEntry(entry)).toBe(false);
    const batch = await inspectTelemetryBatch(gzipSync([anchor,touch].map(x=>JSON.stringify(x)).join("\n")+"\n").toString("base64"));
    expect(batch.captures).toEqual([]);
    expect(batch.replays).toMatchObject([{capture,context:{exactStart:true,sharedGame:anchor.record.sharedGame},scoreboard:{}}]);
  });
});

describe("replay boost pads", () => {
  const capture = "4befae77-aad3-4964-a9ee-df1373a26b31";
  const record = { Arena: "Stadium_P", kind: "replayBoost", utc: "2026-12-01T13:00:01Z", pickups: 8,
    pads: [[0, 3072, 0, 5], [1, 3072, 0, 2]] };
  const entry = { capture, record, seq: 2147483645 };
  it("accepts partial locations and a measured zero, and rejects duplicate sites or inflated counts", async () => {
    expect(validEntry(entry)).toBe(true);
    expect(validEntry({ ...entry, record: { ...record, pickups: 0, pads: [] } })).toBe(true);
    expect(validEntry({ ...entry, seq: 2 })).toBe(false);
    for (const changes of [{ pickups: 6 }, { pickups: 1.1 }, { pads: [[0,0,0,0]] }, { pads: [[2,0,1,2]] },
      { pads: [[1,9999999,0,1]] }, { pads: [[0,1,0,1],[0,1,0,1]] }, { name: "unexpected" },
      { pads: Array.from({length:129}, (_,i) => [0,i,0,1]), pickups:129 }])
      expect(validEntry({ ...entry, record: { ...record, ...changes } })).toBe(false);
    const batch = await inspectTelemetryBatch(gzipSync(JSON.stringify(entry) + "\n").toString("base64"));
    expect(batch.captures).toEqual([]);
    expect(batch.replays).toMatchObject([{capture, scoreboard:{}, context:{
      boostPads:{arena:record.Arena, pickups:8, pads:record.pads},
    }}]);
  });
});

describe("saved replay mechanics", () => {
  const capture = "4befae77-aad3-4964-a9ee-df1373a26b31";
  const record = { kind: "replayMechanics", utc: "2026-12-01T13:00:01Z", counts: { Whiff: 0, AirDribble: 2 } };
  const entry = { capture, record, seq: 2147483646 };
  const encode = (rows: unknown[]) => gzipSync(rows.map(v => JSON.stringify(v)).join("\n") + "\n").toString("base64");
  it("preserves measured zeros and only accepts anonymous, bounded counters", () => {
    expect(validEntry(entry)).toBe(true);
    expect(validEntry({ ...entry, seq: 10 })).toBe(false);
    for (const counts of [{}, { Whiff: -1 }, { AirDribble: 0.5 }, { Whiff: 100001 }, { Name: 1 }, { OwnGoal: true }])
      expect(validEntry({ ...entry, record: { ...record, counts } })).toBe(false);
  });
  it("combines a replay's observations in either order without creating a live capture", async () => {
    const board = { capture, seq: 2147483647, record: { kind: "replaySummary", utc: record.utc, gameKey: capture,
      self: { Goals: 1 }, Arena: "Stadium_P" } };
    for (const rows of [[entry, board], [board, entry]]) {
      const batch = await inspectTelemetryBatch(encode(rows));
      expect(batch.captures).toEqual([]);
      expect(batch.replays).toMatchObject([{ capture, scoreboard: { Goals: 1 }, game_key: capture,
        context: { mechanics: record.counts, arena: "Stadium_P" } }]);
    }
    await expect(inspectTelemetryBatch(encode([entry, entry]))).rejects.toThrow(/Duplicate/);
  });
});

describe("saved-replay positions", () => {
  const capture = "4befae77-aad3-4964-a9ee-df1373a26b31";
  const record = {
    Arena: "Stadium_P", Location: { X: 100, Y: -2200, Z: 17 }, TeamNum: 1,
    kind: "replayPosition", segment: 2, utc: "2026-12-01T13:00:01Z",
  };
  const entry = { capture, record, seq: 1 };

  it("accepts owner positions and excludes identities, scoreboards and invalid coordinates", () => {
    expect(validEntry(entry)).toBe(true);
    const vector = { X: 1, Y: -2, Z: 0 };
    const quat = { ...vector, W: 0 };
    const full = {
      ...record, AngularVelocity: vector, Arena: "Future_Stadium_P", BallAngularVelocity: vector, BallLocation: vector,
      BallRotation: quat, BallVelocity: vector, Dodge: true, DodgeImpulse: vector, DodgeTorque: vector, DoubleJump: false,
      Jump: true, Rotation: quat, Steer: 255, Throttle: 0, Velocity: vector,
    };
    expect(validEntry({ ...entry, record: full })).toBe(true);
    expect(validEntry({ ...entry, record: { ...record, Arena: "Unknown" } })).toBe(true);
    for (const changes of [
      { Name: "another player" }, { Goals: 1 }, { TeamNum: 2 }, { Arena: "arbitrary text" },
      { segment: -1 }, { segment: 1.5 }, { Location: { X: 0, Z: 17 } }, { Location: { X: NaN, Y: 0, Z: 17 } },
      { Rotation: vector }, { BallLocation: { ...vector, W: 1 } }, { Dodge: 1 }, { Throttle: 256 }, { Steer: 1.5 },
    ]) {
      expect(validEntry({ ...entry, record: { ...record, ...changes } })).toBe(false);
    }
  });

  it("archives replay-only data without producing a live match scoreboard or completion", async () => {
    const encoded = gzipSync(JSON.stringify(entry) + "\n").toString("base64");
    const batch = await inspectTelemetryBatch(encoded);
    expect(batch.count).toBe(1);
    expect(JSON.parse(gunzipSync(batch.archive).toString("utf8"))).toEqual(entry);
    expect(batch.captures).toEqual([]);
  });

  it("summarizes only live entries when a replay shares an archive", async () => {
    const sample = { capture, record: { game: {}, kind: "sample", self: { Saves: 2 }, utc: record.utc }, seq: 3 };
    const other = { ...entry, capture: "294cbcc9-192a-4982-be31-1b830f84b47a" };
    const input = [other, entry, sample, { ...entry, seq: 200 }].map(e => JSON.stringify(e)).join("\n");
    const batch = await inspectTelemetryBatch(gzipSync(input + "\n").toString("base64"));
    expect(batch.count).toBe(4);
    expect(batch.captures).toEqual([{ capture, finished: false, sample_at: record.utc, scoreboard: { Saves: 2 }, seq: 3 }]);
  });

  it("preserves the first confirmed end timestamp across unordered records and partial closes", async () => {
    const ends = ["2025-01-01T00:00:00.0004580Z", "2025-01-01T00:00:00Z", "2025-01-01T00:00:00.0004560Z"];
    const rows = ends.map((utc, i) => ({ capture, record: { kind: "end", partial: i === 1,
      reason: i === 1 ? "disconnected" : "match-ended", utc }, seq: i + 1 }));
    const batch = await inspectTelemetryBatch(gzipSync(rows.map(r => JSON.stringify(r)).join("\n") + "\n").toString("base64"));
    expect(batch.captures).toEqual([{ capture, finished: true, finished_at: ends[2], seq: -1 }]);
  });
});
