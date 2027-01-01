import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { pathToFileURL } from "node:url";
import { promisify } from "node:util";
import { modelReport, spectatorBundle } from "../../scripts/study-watch.mjs";
import { watchSkills } from "../../scripts/practice-skills.mjs";

const browser = [
  process.env.CHROME_BIN,
  path.join(process.env.ProgramFiles || "", "Google/Chrome/Application/chrome.exe"),
  "/usr/bin/chromium",
  "/usr/bin/google-chrome",
].find((bin) => bin && existsSync(bin));
const { fitStudy } = createRequire(import.meta.url)("../../src/runtime/walkthroughStudy.ts");

// One recurring 2v2 direction with matching held-out movement and no
// observations for tactical choices. The other modes have no examples.
const games = Array.from({ length: 12 }, (_, i) => ({
  at: i * 360000,
  end: i * 360000 + 300000,
  size: 2,
  motion: { version: 1, size: 2, rows: [[2, 24, 0, 240, 2400]] },
  observations: [],
}));

// The file is actually reloaded by the dashboard. Vary each response within
// one document so a full page navigation cannot accidentally pass this test.
function fixture(before, after, fastRevision) {
  const revision = fastRevision ?? (window.fixtureRevision = (window.fixtureRevision || 0) + 1);
  const at = Date.UTC(2026, 0, 1);
  const updated = new Date(at + revision * 30000).toISOString();
  const oldModel = { updates: 32000, drills: 1300, updated };
  const team = { size: 2, updates: 7261, drills: 300 };
  const newModel = { updates: 39261, drills: 1600, updated, byMode: [{ size: 1, ...oldModel }, team] };
  const result = {
    accepted: true, before: {drills:128, scored:10, conceded:14, with_touch:97},
    after: {drills:128, scored:15, conceded:6, with_touch:96},
  };
  const legacy = revision < 6;
  const gameResult = { iteration: 1, games: 4, wins: 0, draws: 1, losses: 3, goalsFor: 1, goalsAgainst: 6,
    shots: 2, touches: 31, speed: 1150, emptyRate: .42, small: 15, large: 3 };
  const matchTeam = { touches: 40, speed: 1290, emptyRate: .25, small: 28, large: 5, shots: 5, meanBoost: 24,
    closestShare: .34, highTouches: 5, highWindows: 8, wonHighWindows: 4, usefulHighWindows: 2, landings: 0, movingLandings: 0 };
  const field = { start: 1, traceSeconds: 2.42, decisions: 960, labels: 480,
    sequences: [1, 2, 3].map(size => ({ size, approaches: size*15, controlled: size*10, advanced: size*4,
      shots: size*3, goals: size*2, recoveries: size })) };
  const outcomes = { scored: 1, saved: 1, received: 0, retained: 0, recovered: 0, conceded: 0,
    neutral: 0, danger: 0, interrupted: 1, turnover: 1 };
  const panel = generation => ({ generation, rows: [1, 2, 3].flatMap(size =>
    ["ground", "wall", "aerial", "kickoff", "defense"].map(skill => ({
      ...outcomes, size, skill, retained: generation === 15 ? 1 : 0, missed: generation === 15 ? 1 : 2,
    }))) });
  const checks = generation => ({ generation, rows: [2, 3].flatMap(size => {
    const both = generation === 15 ? size + 1 : 2;
    return ["joint_pass", "powerslide", "ground_dribble", "air_dribble", "wall", "aerial"].map(skill =>
      ({ size, skill, pairs: 10, cued: both + 2, uncued: both + 1, both, cueOnly: 2, uncuedOnly: 1, neither: 7 - both }));
  }) });
  const paused = window.trainingSnapshot?.paused && !window.trainingSnapshot?.stopping;
  const skill = (simulated, live, uses, counts) => ({
    samples: simulated + live, simulated, live, uses,
    accepted: counts.map((count, i) => ({ size: i + 1, count })),
  });
  const active = revision !== 8, older = revision < 5;
  const decision = {
    generation: 13, approvalVersion: 4, passed: false, approvedModes: [2],
    checks: [
      { size: 1, accepted: false, reasons: ["Regression in ground"], better: 12, worse: 1, tied: 3, retested: ["ground"] },
      { size: 2, accepted: true, reasons: [], better: 20, worse: 4, tied: 8, extraMatches: 160, tolerated: ["wall"],
        pointsBefore: 121.5, pointsAfter: 137 },
      { size: 3, accepted: false, reasons: ["Head-to-head loss"], better: 10, worse: 0, tied: 6 },
    ],
    direct: [1, 2, 3].map(size => ({
      size, wins: 5 + size, losses: 7 - size, draws: 4, goalsFor: 37, goalsAgainst: 28,
    })),
  };
  const confirmation = { modes: [1, 2], completed: revision === 15 ? 57 : 160, total: 160,
    skillTrials: revision === 15 ? 0 : revision === 16 ? 13 : 64, skillTotal: 64 };
  const ready = "abcd1234", prior = "5678ef01";
  const changed = (key) => revision === 2 ? key === "reporting" : revision >= 6 && ["driver","mechanics"].includes(key);
  const versions = {
    active, legacy: older, started: active ? new Date(at).toISOString() : null,
    live: !active || older ? null : revision === 5 ? ready : prior,
    ready,
    components: ["driver","mechanics","tactics","replays","reporting"].map((key) => ({
      key, ready, live: !active || older ? null : changed(key) ? prior : ready,
      status: !active ? "offline" : changed(key) ? "spawn" : older ? "unknown" : "current",
    })),
    simulation: { live: !active || older ? null : revision === 6 ? prior : ready, ready },
    replays: { live: !active || older ? null : revision === 7 ? prior : ready, ready },
  };
  const testScore = diff => ({
    drills: 96, scored: 12 + Math.max(0, diff), conceded: 12 + Math.max(0, -diff), with_touch: 71,
  });
  const generations = Array.from({ length: revision < 3 ? revision - 1 : revision + 28 }, (_, i) => {
    const g = i + 1;
    return {
      generation: g, updated: new Date(at - (50 - g) * 1800000).toISOString(), elapsedMs: 74500,
      byMode: [1, 2, 3].map(size => ({
        size,
        current: testScore([5 + g % 3, g - 21, -2 + g % 2][size - 1]),
        next: testScore([8 + g % 6, 31 - g, g % 2][size - 1]),
          better: 8, worse: 15,
        accepted: size === 1, timing: size === 2,
      })),
    };
  });
  const resultData = window.badFixture
    ? {}
    : {
        since: new Date(at).toISOString(),
        updated: new Date(at + revision * 30000).toISOString(),
        enabled: true,
        models: revision < 5 ? before : after,
        practice: {
          generations,
          continuous: revision < 6 || revision === 10 || [16, 17].includes(revision),
          versions: revision === 1 ? null : versions,
          neuralLive: [12, 13, 15, 16].includes(revision) ? {
            generation: [12, 16].includes(revision) ? 12 : null, updated: at + revision * 30000,
            exhibition: {
              generation: 12,
              cars: Array.from({ length: 6 }, (_, i) => ({
                number: i + 1, team: i % 2, neural: revision === 16 || (revision !== 15 && i < 3),
              })),
            },
          } : revision === 17 ? { generation: 15, size: 3, preview: true, updated: at + revision * 30000 }
            : revision === 14 ? {
            size: 2, generation: 13, updated: at + revision * 30000,
          } : [7, 9, 10, 11].includes(revision) ? {
            generation: revision === 7 ? 4 : revision === 11 ? null : 6, updated: at + revision * 30000,
          } : null,
          neural: revision === 1 ? null : {
            updated: at + revision * 30000, active: !paused && ![7, 8, 10].includes(revision), device: revision === 5 ? "cpu" : "cuda",
            phase: paused ? "paused" : ({ 2: "warming", 4: "testing", 8: "error", 10: "paused", 11: "waiting" })[revision] ?? "learning",
            rate: 1025, generation: revision, steps: 5432100, episodes: 972, updates: 838,
            imitation: 1456300, teacher: 798300, clips: 272, heldClips: 42, validation: revision === 2 ? null : 0.73,
            ...([6, 10].includes(revision) && { library: {
              phase: "learning", pass: 2, scanned: 123, trained: 45, held: 10, duplicates: 2,
              unmatched: 1, invalid: 1, rows: 1234, pro: 1, ssl: 25, elite: 19, heldRows: 12,
              heldCorrect: 15, heldControls: 20, eligible: 266709,
            } }),
            champion: revision === 14 ? null : revision >= 6 ? 6 : null,
            ...([10, 17, 18, 19].includes(revision) && { focus: { gameplay: true, matches: 6, situations: 6,
              drills: 0, replayStarts: 241, fallbackStarts: 13 } }),
            ...(revision === 17 && { retention: { gameplay: 810, mechanics: 150, retries: 40, held: 3, attempts: 5,
              compared: 12, verified: 4, used: 95, skills: [
                { name: "recovery", decisions: 75, attempts: 10, successes: 7 },
                { name: "aerial", decisions: 50, attempts: 8, successes: 2 },
                { name: "wall", decisions: 25, attempts: 0, successes: 0 },
              ] } }),
            ...([18, 19].includes(revision) && { retention: { gameplay: revision === 18 ? 0 : 850,
              mechanics: revision === 18 ? 0 : 150, retries: 0, held: 0, attempts: 0, compared: 0, verified: 0, used: 0,
              skills: ["recovery", "aerial", "wall"].map(name => ({ name, attempts: 0, successes: 0,
                decisions: revision === 18 ? 0 : 50 })) } }),
            ...(revision === 16 && { focus: { gameplay: false, matches: 4, situations: 4,
              drills: 4, replayStarts: 0, fallbackStarts: 0 } }),
            ...(revision === 14 && { sparring: { enabled: false, failures: 2, rows: [] } }),
            ...([13, 17, 18, 19].includes(revision) && { gameplay: {
              phase: revision === 13 ? "warming" : revision === 19 ? "testing" : "learning",
              active: revision !== 18, updated: at + revision * 30000, baseGeneration: 1, updates: 8, decisions: 960,
              levels: [2, 1, 5], refuel: { attempts: 10, verified: 5, big: 3, used: 68 },
              baseline: revision === 13 ? null : gameResult,
              ...(revision === 17 && { field, testingGeneration: 8, fresh: { baseline: gameResult,
                candidate: { ...gameResult, iteration: 6, wins: 1, losses: 2, goalsFor: 2, goalsAgainst: 5 } },
                ladder: [1, 2, 3].flatMap(size => [1, 2, 3, 4, 5].map(level =>
                  ({ size, level, starts: size*10, earned: level, conceded: 2 }))),
                history: [2, 4, 6].map(iteration => ({ ...gameResult, iteration })),
                contest: { iteration: 6, games: 4, norm: matchTeam,
                  nexto: { ...matchTeam, closestShare: .66, meanBoost: 56, highTouches: 12,
                    highWindows: 20, wonHighWindows: 9, usefulHighWindows: 8, movingLandings: 24, landings: 34 } } }),
              candidate: [17, 18].includes(revision) ? { ...gameResult, iteration: 6, wins: 1, losses: 2,
                goalsFor: 3, goalsAgainst: 4, shots: 5, touches: 40, speed: 1290, emptyRate: .25, small: 28, large: 5 } : null,
            } }),
            ...(revision === 17 && { network: { generation: 16, decisions: 96, updates: 29, workerMatches: 95, driverMatches: 96,
              units: 128, varying: 126, changed: { trunk: true, context: false, actor: true, value: true, future: true } } }),
            ...(revision === 17 && { positioning: { reads: 130, redirects: 9, conceded: 21, retried: 12,
              rescued: 5, early: 3, frames: 69, used: 123 } }),
            ...(revision === 17 && { attackPlay: { verified: 64, used: 297, rows: [
              { size: 1, plays: 10, replays: 3, generated: 7, controlled: 1, advanced: 2, received: 0, shots: 4, goals: 1 },
              { size: 2, plays: 20, replays: 4, generated: 16, controlled: 6, advanced: 7, received: 3, shots: 8, goals: 3 },
              { size: 3, plays: 30, replays: 16, generated: 14, controlled: 11, advanced: 12, received: 7, shots: 6, goals: 2 },
            ] } }),
            ...(revision === 18 && { attackPlay: { verified: 0, used: 0, rows: [1, 2, 3].map(size => ({
              size, plays: 0, replays: 0, generated: 0, controlled: 0, advanced: 0, received: 0, shots: 0, goals: 0,
            })) } }),
            ...(revision === 15 && { pace: {
              pursuit: { cases: 0, attempts: 0, verified: 0, powered: 0, frames: 0, used: 0 },
              refuel: { attempts: 0, student: 0, verified: 0, big: 0, frames: 0, used: 0 } } }),
            ...(revision === 17 && { pace: {
              pursuit: { cases: 24, attempts: 9, verified: 5, powered: 3, frames: 72, used: 153 },
              refuel: { attempts: 15, student: 6, verified: 4, big: 2, frames: 60, used: 0 } } }),
            ...(revision === 17 && { sparring: { enabled: true, failures: 0,
              saves: { attempts: 20, student: 4, verified: 7, frames: 81, used: 210 },
              rows: [1, 2, 3].map(size => ({ size, games: size === 1 ? 0 : size + 2, wins: size === 1 ? 0 : 1,
                draws: size === 1 ? 0 : 1, losses: size === 1 ? 0 : size, goalsFor: size === 1 ? 0 : 5,
                goalsAgainst: size === 1 ? 0 : 12, starts: size * 10, forwards: size * 4, scored: size, conceded: 4,
                retries: size === 1 ? 0 : 7, held: size === 1 ? 0 : 4 })) } }),
            ...([16, 17].includes(revision) && { neuralOnly: true, champion: null, champions: { 2: 13 },
              matchLessons: { branch: { attempts: 39, verified: 17, used: 340, ...(revision === 17 && { high: 9, upper: 3 }) },
                ...(revision === 17 && { loft: { attempts: 63, verified: 19, frames: 475, used: 852,
                  bands: [{ height: 800, verified: 8, student: 6 }, { height: 1000, verified: 5, student: 2 },
                    { height: 1300, verified: 6, student: 0 }, { height: 1600, verified: 0, student: 0 }] } }),
                air: { attempts: 16, verified: 7, momentum: 3, used: 57 }, ground: { wide: 8, fixed: 6, used: 86 } },
              quality: { outcomes, panel: { ...panel(15), previous: panel(12) },
                ...(revision === 17 && { practiceCheck: { ...checks(15), previous: checks(12) },
                  transfer: [1, 2, 3].map(size => ({ size, guided: 21, guidedWon: 14, independent: 12,
                    independentWon: 7, compared: 9, selected: 4, declined: 3, retryRows: 8, situations: 6,
                    beneficial: 3, airStarts: 8, airTouches: size, wallStarts: size === 1 ? 0 : 5,
                    wallTouches: size === 1 ? 0 : 2 })) }),
                buttons: { generation: 14, rows: [1, 2, 3].map(size => ({
                  size, button: "jump", observed: 100, active: 18, predicted: 22, matched: 14,
                  starts: 6, predictedStarts: 7, timed: 4,
                  ...(revision === 17 && { near: 5, falseStarts: 2 }),
                })) },
                joint: [{ size: 2, attempts: 18, received: 7,
                  ...(revision === 17 && { level: .2, tracked: 12, released: 9, intercepted: 2, completed: 5,
                    followed: 4, retained: 1, pressured: 8, lowBoost: 2, continued: 3, cushioned: 1,
                    carried: 1, onward: 1, shot: 2, converted: 1 }) }],
                ...(revision === 17 && { plays: [
                  { size: 2, starts: 25, controlled: 15, advanced: 16, assisted: 8, shots: 10, goals: 4, level: .45,
                    teamStarts: 18, possession: 14, available: 11, supported: 9, attempted: 13, received: 6,
                    short: 2, long: 1, back: 3, wall: 0 },
                  { size: 1, starts: 0, controlled: 0, advanced: 0, assisted: 0, shots: 0, goals: 0, level: 0 },
                  { size: 3, starts: 50, controlled: 26, advanced: 27, assisted: 10, shots: 16, goals: 3, level: .3,
                    teamStarts: 9, possession: 0, available: 0, supported: 0, attempted: 4, received: 2,
                    short: 0, long: 1, back: 0, wall: 1, covered: 5 },
                ] }),
                league: [{ size: 2, style: revision === 17 ? "mixed" : "recent", wins: 5, draws: 2, losses: 1 }],
                ...(revision === 17 && { curriculum: [{ size: 2, anchors: 8, retries: 15, changed: 10,
                  resolved: 4, reviews: 7, retained: 5, unmatched: 1, focus: [
                    { name: "recovery", reason: "review", weight: 4, attempts: 500, recent: .65 },
                    { name: "ceiling_musty_double", reason: "practice", weight: 2, attempts: 200, recent: .01 },
                  ] }] }),
                replay: { rows: 110, downweighted: 49, pairs: 8, confirmed: 1, corrected: 5 },
                demonstrations: { paths: 13, skills: 9, prerequisites: 4 } },
              drills: [{ name: "shuffle", level: 0.1, attempts: 30, successes: 0,
                byMode: [1, 2, 3].map(size => ({ size, attempts: 10, successes: 0, stage: 2,
                  stagedAttempts: 8, level: size / 4, milestones: [
                    { name: "balance on one side", reached: 6 }, { name: "transfer wheel contact", reached: 2 },
                  ] })) }],
            }),
            ...(revision === 14 && { champions: { 1: 8, 2: 13 } }),
            ...(revision === 5 && { timing: { rolloutMs: 310, updateMs: 545, totalMs: 900, workers: 1 } }),
            ...(revision === 6 && { timing: { rolloutMs: 1700, updateMs: 230, totalMs: 2000, workers: 8 } }),
            ...(revision === 10 && { timing: { rolloutMs: 70, updateMs: 100, totalMs: 580, workers: 12 } }),
            ...([6, 10].includes(revision) && { gpuPractice: { active: true, branches: 12582912, used: 4712,
              batches: 48, batchSize: 262144, horizonMs: 1450, elapsedMs: 261.7 } }),
            ...([6, 10].includes(revision) && { teamSteps: 234000, gpuTeam: { active: true, worlds: 65536,
              steps: 983040, lessons: 247, batchSize: 4096, horizonMs: 1250, elapsedMs: 24.3 } }),
            ...(revision === 9 && { teamSteps: 0, gpuTeam: { active: true, worlds: 0, elapsedMs: 0 } }),
            ...(revision === 9 && { gpuPractice: { active: true, branches: 0, batches: 0, elapsedMs: 0 } }),
            ...(revision === 10 && { previous: { generation: 8, passed: false, direct: [1, 2, 3].map(size =>
              ({ size, wins: 5, losses: 7, draws: 4, goalsFor: 27, goalsAgainst: 36 })) } }),
            ...([15, 16].includes(revision) && { previous: decision }),
            ...(revision === 10 && { intent: {
              teammates: { samples: 20, correct: 16, baseline: 13 },
              opponents: { samples: 40, correct: 22, baseline: 24 },
            } }),
            ...([6, 10].includes(revision) && { drills: [
              "air_dribble", "flip_reset", "double_touch", "triple_touch", "quad_touch", "backboard", "demo",
              "avoid_demo", "fake", "reaction", "trajectory", "positioning", "control", "ground_dribble",
              "pacing", "speed", "boost", "pathing", "direction", "placement", "save",
              "car_control", "air_control", "flick", "wave_dash", "speed_flip", "powerslide", "half_flip",
              "boost_steal", "small_pads", "challenge", "corner_clear", "backboard_clear", "low_boost_save", "fake_challenge",
              "squishy_save", "air_bump", "pass_play", "diagonal_flip", "dodge", "double_jump", "air_roll_shot",
              "power_shot", "reverse_aerial", "flip_shot", "wall_shot", "catch", "doomsee", "hook_shot",
              "fast_aerial", "ceiling_shot", "flick_45", "flick_90", "bounce_dribble", "chip_shoot", "ground_air",
              "redirect", "wall_pinch", "musty_wall", "musty_ceiling", "ceiling_pinch", "ground_pinch", "chain_reset",
              "delayed_flick", "kuxir", "pancake", "shuffle", "horse_dash", "ceiling_musty_double", "hel_jump",
              "turtle", "sonic_flip", "two_wheel_drift", "stall", "pogo", "lix_jump",
            ].map(name => name === "quad_touch" ? {
              name, level: 0, attempts: 10000, successes: 1,
              byMode: [{ size: 1, attempts: 9995, successes: 1 }, { size: 2, attempts: 0, successes: 0 },
                { size: 3, attempts: 5, successes: 0 }],
            } : ({ name, level: 0.36, attempts: 10, successes: revision === 6 ? 5 : 7,
              byMode: [{ size: 3, attempts: 5, successes: revision === 6 ? 2 : 4 },
                { size: 1, attempts: 5, successes: 3 }, { size: 2, attempts: 0, successes: 0 }],
            })) }),
            ...(revision >= 6 && {
              trainingRevision: revision >= 10 ? 2 : 1, revisionStart: revision >= 10 ? 9 : 1,
              ...(revision === 10 && { stability: { averaged: 6,
                repairs: { compared: 25, student: 15, verified: 8, frames: 67, used: 80 } } }),
              lastSkills: {
                generation: revision >= 10 ? 8 : 6,
                skills: ["ground", "aerial", "wall", "recovery", "defense", "kickoff"].map((name, i) => {
                  const delta = 1 - i % 3;
                  return { name, before: 6, after: 6 + 3 * delta, trials: 21, byMode: [1, 2, 3].map(size =>
                    ({ size, before: size, after: size + delta, trials: 5 + size })) };
                }),
              },
            }),
            skills: ["ground", "aerial", "wall", "recovery", "defense", "kickoff"].map((name, i) => ({
              name, attempts: i * 4, successes: i * 3,
            })),
            assessment: revision < 4 ? null : {
              generation: revision === 10 ? 9 : Math.min(revision, 6), passed: [4, 10].includes(revision) ? null : revision > 5,
              completed: revision === 4 ? 9 : revision === 10 ? 26 : 27, total: 27,
              skillTrials: revision === 4 ? 0 : revision === 10 ? 16 : 480, skillTotal: 480,
              ...(revision >= 6 && { baseline: [1, 2, 3].map(size => ({
                size, wins: 3, losses: 4, draws: 2, goalsFor: 8, goalsAgainst: 9,
              })) }),
              ...(revision === 14 && { ...decision, confirmation }),
              ...(revision === 15 && { execution: { device: "cuda", fields: 12, seconds: 127, fallback: false } }),
              ...([15, 16].includes(revision) && { generation: 14, approvalVersion: 4, passed: null, confirmation,
                skillTrials: 1151, skillTotal: 1152, direct: decision.direct }),
              modes: (revision === 4 ? [1] : [1, 2, 3]).map(size => ({
                size, wins: revision === 5 ? 2 : 6, losses: revision === 5 ? 6 : 2, draws: 1, goalsFor: 10, goalsAgainst: 7,
              })),
            },
          },
          library: 225000, local: 12, watching: true, updated: new Date(at).toISOString(),
          ...window.trainingSnapshot,
          modes: [1, 2, 3].map(size => ({
            size, trained: 60000, held: 15004, decisions: 1800000 + revision, movements: 19670000, followups: 1100000,
            compared: 90, validated: 60, forecast: {
              contexts: 120, validatedContexts: 80, transferredContexts: 10 + size,
              rmse: 749, velocityRmse: 824, examples: 2700000,
            }, actions: { control: 13, strike: 9, support: 4, cover: 2, challenge: 6, shadow: 7 },
          })),
          training: {
            ...newModel, comparisons: 41, adjustments: revision, projected: 277,
            ...(!legacy && {
              drills: 1900, updates: 46841, byMode: [...newModel.byMode, { size: 3, drills: 300, updates: 7580 }],
            }),
          },
          matches: legacy ? null : {
            simComparisons: 50, simChanges: 13, live: revision === 8 ? undefined : revision !== 7, updated,
            scored: 11, conceded: 9, selfGoals: revision === 6 ? 7 : 8,
            copies: revision === 6 ? { blue: 2, orange: 2 } : revision === 10 ? { blue: 3, orange: 3 } : undefined,
          },
          skills: legacy ? null : {
            touch: skill(127000, 358, 26, [5, 4, 0]),
            read: skill(1632000, 3490, 100 + revision, [2, 6, 0]),
          },
          validated: legacy ? oldModel : newModel,
          driver: legacy ? null : {
            ...(revision === 6 ? oldModel : newModel), active: revision !== 8, current: revision > 6,
          },
          batch: revision === 2 ? {
            phase: "benchmarking", size: 3, completed: 432, total: 576, updated,
            workers: 6, activeSizes: [2, 3],
            replayDrills: 612, proDrills: 54, replayScenes: 940,
          } : revision > 5 ? null : {
            phase: revision === 5 ? "evaluating" : "training", size: 2, completed: revision === 4 ? 300 : 150, total: 300, updated,
            ...(revision === 1 && { workers: 3, activeSizes: [1, 2, 3] }),
            ...(revision === 4 && { workers: 3, activeSizes: [] }),
            replayDrills: revision === 5 ? 271 : 120, proDrills: 15, replayScenes: 950,
          },
          evaluation: legacy ? { ...result, updated } : {
            updated, byMode: [
              { size: 1, ...result, accepted: false, after: result.before, skills: result },
              { size: 2, ...result, skills: { accepted: false, before: result.after, after: result.before } },
              { size: 3, accepted: false, before: result.after, after: result.before },
            ],
          },
        },
        live: [{ source: "history", size: 2, start: new Date(at).toISOString() }],
        replays: Array.from({ length: 12 + revision }, (_, i) => ({
          size: i === 0 ? 3 : 2,
          at: at + i * 400000,
          frames: 1600,
          study: { frames: 6000 },
          tactics: [{ role: "first", scenario: "onBall", choice: "keepClose", outcome: "positive", t: 1000 }],
        })),
      };
  if (window.lesson) {
    const watching = window.matchLesson?.active ?? window.lesson.active;
    resultData.practice = {
      modes: [], library: 0, local: 0, training: null, matches: null, validated: null,
      watching, continuous: watching, paused: (window.matchLesson ?? window.lesson).phase === "paused",
      academy: window.lesson, match: window.matchLesson, competitive: window.competitiveLesson,
    };
  }
  if (fastRevision == null) window.STUDY = resultData;
  else window.PRACTICE = { updated, practice: window.brokenPractice ? {} : resultData.practice };
}

// Executed by Chrome next to the real dashboard script. A virtual clock
// exercises the real timer interval without a wall-clock wait in CI.
async function verify(firstVisit, skills, checkSpectator) {
  const byId = (id) => document.getElementById(id);
  const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  function check(ok, reason) {
    if (!ok) throw new Error(reason);
  }
  async function until(predicate, reason) {
    for (let i = 0; i < 100 && !predicate(); i++) await pause(50);
    check(predicate(), reason);
  }
  function change(id, value) {
    byId(id).value = value;
    byId(id).dispatchEvent(new Event("change"));
  }
  function layout() {
    check(document.documentElement.scrollWidth <= innerWidth + 1, "Overflow at " + innerWidth);
    const usage = byId("systemUsage").getBoundingClientRect();
    check(usage.width > 0 && usage.right <= innerWidth, "Missing or clipped resource meters");
    if (innerWidth > 960) {
      const heading = [...document.querySelectorAll("h1")].find(h => h.getClientRects().length)?.getBoundingClientRect();
      check(heading && usage.left >= heading.right && usage.top < heading.bottom && usage.bottom > heading.top,
        "Meters should be beside the heading at " + innerWidth);
    }
  }
  async function resourceMeters() {
    const previous = window.fetch;
    const GiB = 2 ** 30, calls = [];
    const descriptor = window.resourceEndpoint = { port:46464, token:"aa111111-2222-4333-8444-555555555555" };
    let row = { cpuPercent:0,gpuPercent:95.8,ramUsedBytes:31.5*GiB,ramTotalBytes:64*GiB,
      vramUsedBytes:8*GiB,vramTotalBytes:16*GiB };
    window.fetch = async (url, options) => {
      calls.push({url, options});
      return { ok:!!row, json:()=>({ sampledAt:Date.now(), ...row }) };
    };
    const value = name => byId("system" + name).textContent;
    await until(()=>value("Cpu")==="0%", "No resource reading with manual dashboard refresh");
    check(value("Gpu")==="95.8%" && value("Ram")==="31.5 / 64 GiB" && value("Vram")==="8 / 16 GiB",
      "Wrong memory units, zero handling or processor readings");
    check(byId("systemVram").parentElement.querySelector("i").style.width==="50%", "Wrong VRAM fill");
    layout();
    Object.assign(row,{cpuPercent:51,gpuPercent:null,vramUsedBytes:17*GiB});
    await until(()=>value("Cpu")==="51%", "Resource meter did not update independently");
    check(value("Gpu")==="—" && value("Vram")==="—" && value("Ram")==="31.5 / 64 GiB",
      "Invalid or unavailable GPU values should clear independently");
    row.sampledAt = Date.now()-15000;
    await until(()=>value("Ram")==="—", "Retained stale host telemetry");
    window.resourceEndpoint = row = null;
    const n = calls.length;
    await until(()=>calls.length>n, "No resource reconnect attempt");
    check(calls.every(({url,options})=>url==="http://127.0.0.1:46464/resources" &&
      options.method==="POST" && options.headers["X-Norm-Token"]===descriptor.token &&
      options.redirect==="error" && options.credentials==="omit"), "Unsafe resource request");
    window.fetch = previous;
  }
  function preserved() {
    check(document.querySelector('#modes button[value="2"][aria-pressed="true"]'), "Lost selected mode");
    check(byId("situation").value === "onBall" && byId("source").value === "history", "Lost selected filters");
    check(!byId("replayPage").querySelector("button").disabled, "Returned to the first replay page");
  }
  const count = () => Number(document.querySelector("#totals dd")?.textContent);
  const auto = byId("autoRefresh");
  const visible = (id) => byId(id).getClientRects().length > 0;
  const scores = () => ["motionScores", "tacticScores"].every((id) => byId(id).querySelector(".meter"));
  async function leagueOverview() {
    const technical = byId("leagueTechnical");
    check(visible("leagueOverview") && visible("leagueTechnical") && visible("competitiveStop"),
      "Large training should land on the overview with training controls");
    check(!technical.open,"Technical details did not collapse after the legacy report");
    check(!visible("leagueBreakout") && !visible("leagueLearningOverview"), "Older training invented a learning schedule");
    // Chrome can return layout boxes for content inside a closed details element.
    check(!byId("leagueDesignControls").checkVisibility() && !byId("leagueLargeSimulation").checkVisibility(),
      "Large training leaked details into the compact overview");
    const pace = byId("leaguePace").textContent, contest = byId("leagueContest").textContent;
    check(["Replay library","Training pace","Next candidate","48"].every(label => pace.includes(label)) &&
      byId("leagueDrivingRows").textContent.includes("Waiting") &&
      ["Residual check","G688","3 wins","6 / 12 games"].every(label => contest.includes(label)),
      "Overview mixed the training pace, frozen candidate or opponent");
    function cards() {
      layout();
      const boxes = ["leaguePace","leagueContest","leagueDrivingSignals"].map(id => byId(id).getBoundingClientRect());
      const [stats,left,right] = boxes;
      check(boxes.every(b => b.width>0 && b.left>=0 && b.right<=innerWidth+1) && stats.bottom<=left.top &&
        (innerWidth>=1100 ? left.right<right.left && Math.abs(left.top-right.top)<1 : left.bottom<right.top),
        "Incorrect league overview layout at "+innerWidth);
    }
    cards();
    if (window.parent !== window) {
      for (const width of [2560,1440,1024,760,360]) {
        window.parent.postMessage({width},"*");
        await until(() => innerWidth===width, "Unable to resize the league overview");
        cards();
      }
    }
    technical.querySelector("summary").click();
    check(technical.open && visible("leagueDesignControls") && visible("leagueLargeSimulation"),
      "Could not expand the technical training report");
    const guide = byId("leagueControlGuide");
    check(!guide.open && !byId("leagueAirEstimate").checkVisibility(), "Method notes should start folded");
    guide.querySelector("summary").click();
    check(visible("leagueAirEstimate") && byId("leagueAirEstimate").innerText.includes("2,035 known inputs"),
      "Opening the method notes did not reveal air input quality");
    guide.querySelector("summary").click();
  }
  async function independentBenchmark(s) {
    const contest=byId("leagueContest"), matches=byId("leagueDesignMatches");
    const nexto=()=>byId("leagueNextoBenchmark");
    const result=(wins,losses)=>({games:wins+losses,wins,losses,draws:0,goalsFor:wins,goalsAgainst:losses});
    const combined=(wins,losses)=>({...result(3*wins,3*losses),
      byMode:Object.fromEntries([1,2,3].map(size=>[size,result(wins,losses)]))});
    async function publish(changes,ready,reason) {
      Object.assign(s,changes);
      window.fastRevision++;
      byId("refresh").click();
      await until(ready,reason);
      check(!/Residual|including Nexto|undefined|NaN/.test(contest.textContent+matches.textContent+
        byId("leagueDesignScope").textContent), "Mixed previous and independent opponents");
    }
    s.designs[0].match=combined(4,1);
    await publish({independentNexto:true,stage:"confirmation",candidate:700,challengedChampion:293,
        games:15,planned:24,parallel:true,nexto:null},
      ()=>nexto()&&contest.innerText.includes("15 / 24 games"),"Missing champion-only progress");
    check(contest.innerText.includes("G700 vs G293") && contest.innerText.includes("12 wins") &&
      !contest.innerText.includes("Champion retained") && !byId("leagueSearchDecision").textContent &&
      !visible("leagueChampionHistory") &&
      !nexto().querySelector(".track") && nexto().innerText.includes("Follows the champion check") &&
      byId("leagueDesignScope").textContent.includes("Only games against the champion decide promotion"),
      "Champion screen attributed an earlier decision or future benchmark to the candidate");
    s.designs[0].match=combined(16,8);
    const decision={candidateUpdate:700,championUpdate:293,phase:"confirmation",promote:true,
      headToHead:result(48,24),activeSeconds:384,reason:"Promoted."};
    const championHistory=[decision,...[608,576,544,512].map(candidateUpdate=>({
      candidateUpdate,championUpdate:293,phase:"screen",promote:false,headToHead:result(10,14),
      reason:"Champion retained. No head-to-head lead worth confirming."}))];
    await publish({stage:"assessment",champion:700,games:6,planned:12,nexto:combined(0,2),
        lastDecision:"Promoted.",championHistory},
      ()=>byId("competitiveState").textContent==="Benchmarking against Nexto","Nexto benchmark did not start");
    check(contest.innerText.includes("G700 vs G293") && contest.innerText.includes("Promoted.") &&
      contest.innerText.includes("48 wins") && nexto().innerText.includes("6 losses") &&
      nexto().innerText.includes("6 / 12 games") && nexto().innerText.includes("No effect on promotion") &&
      nexto().querySelector(".track i").style.width==="50%" && contest.querySelectorAll(".track").length===1 &&
      matches.textContent.includes("Champion G293") && matches.textContent.includes("48–0–24") &&
      matches.textContent.includes("Nexto benchmark") && matches.textContent.includes("0–0–6"),
      "Nexto changed the promotion decision or overwrote the original champion");
    const history=byId("leagueChampionDecisions"), rows=history.children;
    check(visible("leagueChampionHistory") && contest.contains(history) && rows.length===5 &&
      rows[0].innerText.includes("Update 700") && rows[0].innerText.includes("Promoted over 293") &&
      rows[0].innerText.includes("Active time 6m 24s") && rows[0].innerText.includes("48–0–24 W–D–L vs champion · Both rounds") &&
      rows[4].innerText.includes("Update 512") && rows[4].innerText.includes("Retained 293") &&
      rows[4].innerText.includes("10–0–14 W–D–L vs champion · Initial round") &&
      rows[4].innerText.includes("No head-to-head lead") && !rows[4].innerText.includes("Active time") &&
      !history.innerText.includes("Nexto") && !byId("leagueTechnical").open, "Champion history lost timing or used a separate benchmark");
    if (window.parent !== window) {
      for (const width of [2560,1800,1440,1100,760,360]) {
        window.parent.postMessage({width},"*");
        await until(()=>innerWidth===width,"Unable to resize the independent benchmark");
        const score=contest.querySelector(".checkScore").getBoundingClientRect();
        const bench=nexto().getBoundingClientRect(), driving=byId("leagueDrivingSignals").getBoundingClientRect();
        const recent=history.getBoundingClientRect();
        check(recent.width>0 && recent.right<=innerWidth && history.scrollWidth<=history.clientWidth+1 &&
          (width>=1800 ? bench.right<recent.left && recent.right<driving.left :
            width>=1100 ? recent.top>Math.max(bench.bottom,driving.bottom) :
            recent.top>bench.bottom && recent.bottom<driving.top), "Champion history overlaps another card at "+width);
        check(score.bottom<bench.top && bench.right<=innerWidth &&
          (width>=1100?bench.right<driving.left:bench.bottom<driving.top),
          "Independent Nexto score overlaps other checks at "+width);
        layout();
      }
    }
    layout();
    await publish({stage:"practice",parallel:false,games:0,planned:0,nexto:combined(0,4)},
      ()=>nexto()?.innerText.includes("12 losses"),"Lost a completed benchmark");
    check(!contest.querySelector(".track") && contest.innerText.includes("48 wins") &&
      contest.innerText.includes("Promoted.") && rows.length===5 && !byId("leagueTechnical").open,
      "Completed benchmark hid the champion record or kept a live progress bar");
    await publish({nexto:combined(0,2),nextoUnavailable:true},
      ()=>nexto()?.innerText.includes("6 / 12 games saved"),"Partial benchmark claimed a complete result");
    await publish({nexto:null,nextoUnavailable:true},
      ()=>nexto()?.innerText.includes("unavailable")&&!nexto().querySelector(".checkScore"),
      "Missing benchmark still marked pending");
    check(!nexto().innerText.includes("Waiting") && !nexto().innerText.includes("12 losses") &&
      contest.innerText.includes("Promoted."),"Unavailable benchmark showed a stale score or blocked promotion");
    await publish({championHistory:undefined},()=>!visible("leagueChampionHistory")&&!rows.length,
      "An older snapshot kept another learner's history");
  }
  async function rewardChecks(s) {
    const panel=byId("leagueRewardDiagnostics"),details=byId("leagueRewardDetails"),
      highlights=byId("leagueRewardHighlights"),tables=byId("leagueRewardTables");
    check(!visible(panel.id),"Saved trainer totals appeared as current match rewards");
    const keys=["team","touch","boost","speed","demo","pickup","movement","mechanic","wrongSide","rotation",
      "spacing","challenge","fifty","possession","save","ownGoal","bonus","shot","forcedSave","beat","pass",
      "assist","rebound","pressure","chance","netIdle","boostWaste"];
    const totals=Object.fromEntries(keys.map(k=>[k,{earned:0,cost:0,positive:0,negative:0}]));
    s.rewardDiagnostics={version:1,since:565,windows:192,decisions:20000,byMode:{1:0,2:18000,3:2000},
      totals,conflicts:6,blocked:3};
    async function publish(ready,reason) {
      window.fastRevision++;
      byId("refresh").click();
      await until(ready,reason);
    }
    await publish(()=>visible(panel.id),"Missing match rewards");
    check(!details.open && highlights.textContent.includes("No personal points") &&
      panel.innerText.includes("20,000 learner car decisions") && panel.innerText.includes("G565") &&
      !/NaN|undefined|Infinity|null/.test(panel.textContent),"Empty reward sample invented a dominant category");
    Object.assign(totals.team,{earned:120,cost:100,positive:20,negative:20});
    Object.assign(totals.pass,{earned:3,positive:44});
    Object.assign(totals.rotation,{earned:1,cost:4,positive:12,negative:24});
    Object.assign(totals.boostWaste,{cost:.000014,negative:1});
    const summary=details.querySelector("summary");
    summary.click();
    summary.focus({preventScroll:true});
    await publish(()=>highlights.textContent.includes("Completed pass"),"Missing top personal reward");
    const row=key=>tables.querySelector('[data-reward="'+key+'"]');
    check(details.open && document.activeElement===summary && tables.querySelectorAll("[data-reward]").length===27 &&
      keys.every(row) && highlights.textContent.includes("75% of 4 personal points") &&
      highlights.textContent.includes("Rotation") && highlights.textContent.includes("24 of 26") &&
      highlights.textContent.includes("Mixed decisions6") && highlights.textContent.includes("Bonuses withheld3 decisions") &&
      panel.innerText.includes("18,000 decisions") && panel.innerText.includes("passer and receiver") &&
      row("boostWaste").textContent.includes("Rare") && row("boostWaste").textContent.includes("0.000014") &&
      row("rotation").cells[1].textContent.includes("12 · 6 / 10k") &&
      row("rotation").cells[2].textContent.includes("24 · 12 / 10k") && !row("rotation").innerText.includes("0.015"),
      "Match rewards mixed team, personal or archived points, changed focus or lost rate details");
    if(window.parent!==window) {
      for(const width of [2560,1440,700,420,360]) {
        window.parent.postMessage({width},"*");
        await until(()=>innerWidth===width,"Unable to resize match rewards");
        layout();
        check([panel,highlights,tables,...tables.querySelectorAll("table")].every(el=>el.scrollWidth<=el.clientWidth+1),
          "Clipped match rewards at "+width);
      }
    }
    delete s.rewardDiagnostics;
    await publish(()=>!visible(panel.id),"Stale match rewards");
  }
  async function teamworkChecks(s) {
    const panel = byId("leagueTeamwork"), skills = byId("leagueTeamSkills");
    const details = byId("leagueTeamDetails"), tables = byId("leagueTeamChecks");
    check(!visible("leagueTeamwork"),"Legacy network had teamwork results");
    const run = (hit,n) => ({fields:64,counts:{rotation:[hit,n],cover:[0,13],spacing:[10,10],passing:[0,0],
      receiving:[1,3],transition:[10,20],discipline:[12,18],aerial:[2,20]}});
    const report = s.teamwork={version:1,practice:{batches:3,fields:192,optimized:10746,byMode:{2:64,3:128},
      byPartner:{aggressive:64,passive:0,erratic:0,nexto:0,champion:128},aerials:{launches:124,high:87,frames:2480},
      passes:{passes:23,frames:484}},history:[]};
    async function publish(ready,reason) {
      window.fastRevision++;
      byId("refresh").click();
      await until(ready,reason);
    }
    await publish(()=>visible("leagueTeamwork"),"Missing team practice before first check");
    check(!skills.childElementCount && !details.open && panel.innerText.includes("192 practice starts") &&
      !visible("leagueTeamFilter"),"Empty team report claimed results");
    const prior={aggressive:run(2,10),passive:run(3,10),erratic:run(3,10),nexto:run(2,10)};
    const two={aggressive:run(7,10),passive:run(0,20),erratic:run(5,10),nexto:run(8,10)};
    const three={aggressive:run(8,10),passive:run(10,10),erratic:run(10,10),nexto:run(2,10)};
    const scripts={aggressive:run(1,10),passive:run(5,10),erratic:run(4,10)};
    report.practice.outcomes={criteria:2,batches:1,...run(1,8)};
    Object.assign(report.practice.passes,{rotations:12,rotationFrames:133});
    report.history=[{update:420,modes:{2:prior,3:prior}},{update:520,modes:{2:scripts,3:scripts}},
      {update:620,modes:{2:two,3:three}}];
    await publish(()=>skills.childElementCount===8,"Missing completed team check");
    check(!details.open && panel.innerText.includes("No effect on promotion") &&
      skills.children[0].textContent.includes("2v240%3v375%") && skills.children[1].textContent.includes("2v20%") &&
      skills.children[3].textContent.includes("2v2—") && skills.children[7].textContent.includes("High aerials"),
      "Incorrect eligible totals, team sizes, high aerials or missing opportunity");
    details.querySelector("summary").click();
    check(tables.innerText.includes("G420") && !tables.innerText.includes("G520") && tables.innerText.includes("+15 pp") &&
      tables.innerText.includes("20 / 50") && panel.innerText.includes("Norm champions · 128") &&
      panel.innerText.includes("2,480 decisions") && panel.innerText.includes("87 at 700+") &&
      panel.innerText.includes("23 completed passes") && panel.innerText.includes("484 passer and receiver decisions"),
      "Team comparison included different partners or mixed practice into results");
    const training = byId("leagueTeamPractice");
    check(panel.innerText.includes("Previous criteria") && training.innerText.includes("Training results") &&
      training.innerText.includes("64 starts under current criteria") && training.innerText.includes("Rotate out 12.5% (1 / 8)") &&
      training.innerText.includes("Passing —") && training.innerText.includes("Receiving 33.3% (1 / 3)") &&
      training.innerText.includes("12 rotations") && training.innerText.includes("133 decisions"),
      "Team practice mixed in unscored fields, held-out successes or replay demonstrations");
    change("leagueTeamPartner","aggressive");
    check(tables.innerText.includes("G520") && tables.innerText.includes("+60 pp") && visible("leagueTeamCaution") &&
      skills.children[4].textContent.includes("33.3%*") && training.innerText.includes("All partners"),
      "Partner comparison ignored filter, filtered training totals or overstated small samples");
    const partner=byId("leagueTeamPartner");
    partner.focus({preventScroll:true});
    report.issue=true;
    await publish(()=>visible("leagueTeamIssue"),"Missed teamwork error");
    check(partner.value==="aggressive" && document.activeElement===partner && details.open && tables.innerText.includes("+60 pp"),
      "Teamwork refresh reset details, filter, last good results or focus");
    if(window.parent!==window) {
      for(const width of [2560,1440,1139,700,420,360]) {
        window.parent.postMessage({width},"*");
        await until(()=>innerWidth===width,"Unable to resize teamwork");
        layout();
        check([panel,skills,tables,...skills.children,...tables.querySelectorAll("table")]
          .every(el=>el.scrollWidth<=el.clientWidth+1),"Clipped teamwork results at "+width);
      }
    }
    change("leagueTeamPartner","nexto");
    report.history.push({update:720,criteria:2,modes:{2:scripts,3:scripts}});
    report.issue=false;
    await publish(()=>panel.innerText.includes("G720"),"No team check without Nexto");
    check(!visible("leagueTeamIssue") && partner.value==="all" && partner.lastElementChild.disabled &&
      !/NaN|undefined|Infinity|null/.test(panel.textContent),"Team check kept a missing partner");
    check(!tables.innerText.includes("G520") && !tables.innerText.includes("Change") &&
      !panel.innerText.includes("Previous criteria"),"Compared results across different scoring criteria");
    report.history.push({update:820,criteria:2,modes:{2:scripts,3:scripts}});
    await publish(()=>tables.innerText.includes("G820"),"No second check after the criteria changed");
    check(tables.innerText.includes("G720") && tables.innerText.includes("Change"),
      "Team comparison did not resume under matching criteria");
    details.querySelector("summary").click();
    delete s.teamwork;
    await publish(()=>!visible("leagueTeamwork"),"Stale teamwork report");
  }
  async function learningInsights() {
    const ids = ["leagueTiming","leagueAnticipation","leagueAerial","leagueLearningOverview"];
    const breakout = byId("leagueBreakout");
    check(breakout.open && visible("leagueInsights") && ids.every(id => byId(id).checkVisibility()) &&
      !byId("leagueTechnical").open, "Overview insights should be available without opening the technical report");
    const lines = id => [...byId(id).querySelectorAll(":scope > div")].map(line =>
      [...line.children].map(cell => cell.textContent).join("|"));
    const timing = lines("leagueTiming"), anticipation = byId("leagueAnticipation").textContent;
    check(timing.includes("Jump|41%|+10 pp") && timing.includes("Boost|7%|0 pp") && timing.includes("Powerslide|—|—"),
      "Timing used rolling matches, lost the 1,000-replay comparison or invented an absent powerslide measurement");
    check(["20% lower","25% higher","—"].every(value => anticipation.includes(value)) && !anticipation.includes("50%"),
      "Anticipation must use the 500, 1,000 and 3,000 ms test windows");
    const aerial = lines("leagueAerial"), learning = lines("leagueLearningOverview");
    check(aerial.includes("Attempted|6 / 8|75%") && aerial.includes("Completed|4 / 6|66.7%") &&
      aerial.includes("Under pressure|2 / 3|66.7%"), "Aerial results used the wrong stage or denominator");
    check(["Replay rate|105% of base","Decisions stored|320","Decisions rehearsed|2,580","Saved contenders|1"]
      .every(line => learning.includes(line)), "Learning overview lost the replay rate, memory or contender count");
    function cards() {
      layout();
      const boxes = ids.map(id => byId(id).getBoundingClientRect());
      const columns = innerWidth>=1600 ? 4 : innerWidth>=820 ? 2 : 1;
      check(boxes.every((b,i) => b.width>0 && b.left>=0 && b.right<=innerWidth+1 &&
        (i%columns===0 || (boxes[i-1].right<b.left && Math.abs(b.top-boxes[i-1].top)<1)) &&
        (i<columns || boxes[i-columns].bottom<b.top)), "Incorrect learning insights layout at "+innerWidth);
    }
    cards();
    if (window.parent !== window) {
      for (const width of [2560,1600,1440,820,760,360]) {
        window.parent.postMessage({width},"*");
        await until(() => innerWidth===width,"Unable to resize learning insights");
        cards();
      }
    }
    const toggle = breakout.querySelector("summary");
    toggle.click();
    check(!byId("leagueInsights").checkVisibility() && visible("leagueContest") && !byId("leagueTechnical").open,
      "Folding practice details changed the rest of the dashboard");
    toggle.click();
  }
  async function learningProgress(architecture) {
    const view = byId("progressView"), skill = byId("progressSkill"), range = byId("progressRange");
    const panel = byId("progressPanel"), trend = () => byId("progressTrend").textContent;
    const row = name => byId("progressRows").querySelector('button[data-skill="' + name + '"]');
    const valid = () => !/NaN|undefined|Infinity|\bnull\b/.test(panel.innerText);
    check(visible("progressView") && !visible("progressPanel"), "Learning progress should open separately");
    view.click();
    check(view.getAttribute("aria-pressed")==="true" && visible("progressEmpty") && !visible("progressData") && !visible("competitivePanel") &&
      !visible("matchPanel") && !visible("brainPanel") && valid(), "A driver without benchmarks invented progress");
    layout();
    const bench = i => ({ trained:i*100, values:{
      approaches:42+4*i, defense:[3,5,7,9,10,11,12,13,14,15,11,8][i-1],
      positioning:0, recovery:8, steer:.25-i*.01, throttle:.14, buttons:.78,
      jump:.35, boost:.02, jumpRecall:.30+i*.01, boostRecall:.07, forecast500:.18
    } });
    const publish = count => {
      // Use a fresh snapshot so a poll must detect the change without a full page reload.
      const rows = Array.from({ length:count }, (_,i) => bench(i+1));
      const {trained, values} = rows.at(-1);
      const best = Object.fromEntries(Object.entries(values).map(([key,value]) => [key, { trained,value }]));
      if(count >= 10) best.defense = {trained:1000,value:15};
      window.competitiveLesson = { ...window.competitiveLesson, architecture:{
        ...architecture, trained, learner:500000+trained, progress:{version:1,interval:100,games:9,rows,best},
        learning:{scale:1.05,rate:.00001,stored:320,count:1,latest:500098,best:{2:500098},checks:6,
          reason:"plateau",stable:4,smoothed:.68,rehearsals:14,reviewed:2580,mentored:6,modes:[110,100,110]}
      } };
      window.fastRevision++;
    };
    publish(1);
    byId("refresh").click();
    await until(() => visible("progressData") && !visible("progressEmpty"), "Missing the first fixed benchmark");
    const learning = byId("progressLearning");
    check(visible("progressLearning") && !learning.open && learning.innerText.includes("105% of base"),
      "Learning status should start compact");
    learning.open=true;
    check(learning.innerText.includes("2v2 · G500,098") && learning.innerText.includes("6 batches with a teacher"),
      "Missing saved contender or rehearsal totals");
    check(skill.value==="approaches" && range.value==="100" && trend().includes("Waiting") && valid(),
      "A single snapshot cannot establish a trend");
    publish(11);
    byId("refresh").click();
    await until(() => trend().includes("Improving"), "Repeated fixed approaches did not show an improvement");
    const chart = byId("progressPlot");
    check(chart.querySelector("svg")?.getBoundingClientRect().width>0 && chart.querySelectorAll("circle").length===11 &&
      row("steer") && row("defense") && valid(), "Missing progress chart, controls or driving tests");
    const last = chart.querySelector('circle[tabindex="0"]');
    last.focus();
    last.dispatchEvent(new KeyboardEvent("keydown",{key:"ArrowLeft"}));
    check(byId("progressReadout").textContent.includes("G501,000") &&
      byId("progressReadout").textContent.includes("82 / 120"), "Arrow key did not inspect the prior generation");
    change("progressSkill","defense");
    check(trend().includes("Regressing") && row("defense").lastElementChild.textContent==="15 / 24" &&
      byId("progressNumbers").textContent.includes("G501,000"), "Missed the latest drop or best result in saves");
    change("progressRange","500");
    check(trend().includes("Steady"), "Comparison did not use the same score from 500 replays ago");
    change("progressRange","1000");
    check(trend().includes("Improving"), "Missed the longer improvement in saves");
    change("progressSkill","recovery");
    check(trend().includes("Possible plateau"), "Five consecutive flat scores should flag a possible plateau");
    byId("progressGroups").querySelector('button[data-group="Controls"]').click();
    check(row("steer").getClientRects().length && !row("defense").getClientRects().length,
      "Skill list should isolate the selected group");
    row("steer").click();
    check(skill.value==="steer" && trend().includes("Improving"), "Lower steering error should be better");
    layout();
    if (window.parent !== window) {
      for (const width of [2560,1024,760,360]) {
        window.parent.postMessage({width},"*");
        await until(() => innerWidth===width,"Unable to resize progress view");
        layout();
        const graph = byId("progressPlot").querySelector("svg").getBoundingClientRect();
        check(graph.width>0 && graph.right<=innerWidth+1 && skill.value==="steer" && range.value==="1000",
          "Learning chart clipped or filters lost after resizing to "+width);
      }
    }
    byId("competitiveView").click();
    check(visible("leagueOverview") && !visible("progressPanel") && visible("leagueOpenProgress") &&
      !byId("leagueTechnical").open, "Navigation lost the compact league overview");
    check(["Driving progress","Ball approaches","Saves","G501,100","86 / 120","11 / 24"].every(label =>
      byId("leagueDrivingSignals").innerText.includes(label)) &&
      byId("leagueDrivingRows").querySelectorAll("svg").length===4, "Missing driving benchmarks on the overview");
    await learningInsights();
    byId("leagueOpenProgress").click();
    check(skill.value==="steer" && range.value==="1000" && visible("progressData"), "Tab switch lost the comparison");
    check(!auto.checked, "Learning progress changed the refresh preference");
    auto.click();
    skill.focus();
    const y = scrollY, polls = window.polls;
    publish(12);
    await until(() => window.polls>polls && panel.innerText.includes("501,200"), "No live benchmark refresh");
    check(visible("progressData") && learning.open && skill.value==="steer" && row("steer").getClientRects().length && range.value==="1000" &&
      document.activeElement===skill && scrollY===y && valid(), "A poll moved the reader or reset the selected skill");
    auto.click();
    publish(12);
    delete window.competitiveLesson.architecture.progress.rows[1].values.steer;
    byId("refresh").click();
    await until(() => trend().includes("Waiting"), "An absent 1,000-replay baseline borrowed an unrelated sample");
    check(valid() && skill.value==="steer" && range.value==="1000" &&
      chart.querySelector("path").getAttribute("d").split("M").length===3, "Chart joined across an unmeasured checkpoint");
    layout();
    byId("competitiveView").click();
  }
  async function academyDashboard() {
    if (!visible("practice")) document.querySelector('a[href="#practice"]').click();
    await until(() => visible("practice") && !auto.checked, "Lost refresh preference on academy switch");
    window.fastRevision = 100;
    window.lesson = { skill: "Ground driving", active: false, phase: "paused" };
    byId("refresh").click();
    await until(() => visible("academy"), "No academy view");
    check(!visible("lessonPath"), "A report without a curriculum invented training levels");
    check(!visible("driveReward"), "A report without practice results invented a reward");
    check(!visible("driveHolds"), "A report without hold measurements invented late stops");
    check(!visible("driveSkills") && !visible("driveSkillRule"), "A report without measurements invented proficiency");
    check(!visible("drivePace") && !visible("driveSpeed") && !visible("driveResources"), "An idle report invented workload");
    check(visible("academyHeading") && !visible("aiNeural") && !visible("aiVersions") &&
      !visible("studyTabs") && !visible("studyNav") && !visible("studyFooter") &&
      ![...document.querySelectorAll(".tabs a")].some(link => link.getClientRects().length),
      "Old gameplay navigation still visible");
    location.hash = "#readiness";
    await until(() => location.hash === "#practice" && visible("academy") && !visible("readiness"),
      "An old study bookmark opened a retired page");
    check(!byId("aiStart").disabled && byId("aiStop").disabled && visible("driveEmpty") &&
      byId("driveScore").textContent === "—" && !visible("driveHistory"), "Missing scores turned into results");
    const resources = { workers: 8, practiceWorkers: 8, evaluationWorkers: 6,
      workerMiB: 688, largestWorkerMiB: 90, trainerMiB: 1711, restarts: 2 };
    Object.assign(window.lesson, { resources, pauseReason: "memory", updatedAt: new Date().toISOString() });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => byId("aiTrainingState").textContent.includes("protect memory"), "Missing memory pause reason");
    check(!visible("driveResources") && byId("aiTrainingScope").textContent.includes("Free up") &&
      !byId("aiStart").disabled, "Memory pause retained live measurements or blocked restart");
    delete window.lesson.pauseReason;
    const proficiency = n => ({ completion: n, precision: n, speed: n, efficiency: n, stability: n });
    const score = (a, b, c) => ({
      passed: a+b+c, total: 60, groups: { straight: [a,20], turn: [b,20], reverse: [c,20] },
      seconds: a ? 3.2 : null, miss: a ? 61 : null, proficiency: proficiency(a+b+c),
    });
    const success = score(20,19,20);
    Object.assign(window.lesson, {
      active: true, phase: "exam", gpu: "Test GPU", generation: 3, bestGeneration: 3, examplesPerSecond: 81234,
      baseline: score(0,0,0), blind: score(2,0,0), teacher: score(20,20,20),
      current: { ...success, proficiency: undefined }, best: success,
      history: [0, 25, 41, 59].map((passed, generation) => ({ generation, passed, total: 60 })),
      exams: [success, score(20,20,17)], // 95% overall, but facing away fell below 90%.
      trace: { passed: true, initialTarget: [0,750], retargetFrame: 1, target: [30,1800], frames: [
        [0,0,Math.PI/2,1,0,800],[20,900,Math.PI/2-.2,0,-.5,650],...Array(16).fill([30,1770,1,0,0,0]),
      ] },
    });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => visible("driveStage"), "No recorded attempt");
    check(!visible("driveSkills") && byId("driveSkillRule").textContent.includes("unavailable"),
      "A historical report invented current individual scores");
    check(byId("driveHistory").querySelectorAll("circle").length === 4 &&
      byId("driveComparison").textContent.includes("61 uu") && byId("driveDevice").textContent === "Test GPU" &&
      byId("driveCounts").textContent.includes((81234).toLocaleString()), "Missing trend, quality or GPU readings");
    check(byId("driveMastery").textContent === "1 / 3 passed" && byId("driveExamRows").querySelector("td.amber") &&
      byId("aiTrainingState").textContent.includes("exam") && !byId("aiStop").disabled, "Missed an exam failure");
    const workerStats = () => [...byId("driveResourceStats").querySelectorAll("dd")].map(node => node.textContent);
    check(visible("driveResources") && !visible("driveSpeed") && workerStats().join("|") ===
      "8 / 8|6 / 8|688 MiB|" + (1711).toLocaleString() + " MiB" &&
      byId("driveResourceNote").textContent.includes("90 MiB") && byId("driveResourceNote").textContent.includes("Pool restarts 2"),
      "Exam lost worker participation or mixed up private memory");
    layout();
    // Both overhead cameras draw Norm last. Sample the car's actual screen
    // transform when scrubbing so a mirrored map can't pass on labels alone.
    function overheadPose(canvas, slider, frame, poses) {
      const ctx = canvas.getContext("2d"), rotate = ctx.rotate;
      let pose;
      ctx.rotate = function(angle) {
        rotate.call(this, angle);
        pose = this.getTransform();
        poses?.push(pose);
      };
      try {
        slider.value = String(frame);
        slider.dispatchEvent(new Event("input"));
      } finally {
        delete ctx.rotate;
      }
      return pose;
    }
    const seek = byId("driveSeek"), field = byId("driveField").toDataURL();
    const straight = overheadPose(byId("driveField"), seek, 0);
    check(field !== byId("driveField").toDataURL() && byId("driveReadout").textContent.includes("800 uu/s") &&
      byId("driveReadout").textContent.includes("750 uu"), "Seeking lost the initial target or car state");
    const left = overheadPose(byId("driveField"), seek, 1);
    check(left.e > straight.e && left.f < straight.f && left.b < 0 && byId("driveReadout").textContent.includes("50% L"),
      "Driving left must bend up when facing screen right");
    check(byId("driveReadout").textContent.includes("900 uu"), "A changed target did not update the replay");
    seek.value = "0";
    seek.dispatchEvent(new Event("input"));
    Object.assign(window.lesson, { active: false, phase: "mastered", generation: 4, exams: [success,success,success] });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => visible("driveLatest"), "New report interrupted an inspected run");
    check(!visible("driveResources"), "Completed lesson kept showing live worker counts");
    check(seek.value === "0" && byId("driveSource").textContent.includes("Gen 3"), "New result replaced scrubbed frame");
    byId("driveLatest").click();
    check(byId("driveSource").textContent.includes("Gen 4") && !byId("aiStart").disabled && byId("aiStop").disabled &&
      byId("lessonGate").textContent.includes("level 2") && byId("driveNext").textContent.includes("177 of 180"),
      "A saved level-one certificate blocked continued training");
    byId("drivePlay").click();
    check(byId("drivePlay").textContent === "Pause", "No replay control");
    byId("drivePlay").click();
    byId("driveSeek").value = byId("driveSeek").max;
    byId("driveSeek").dispatchEvent(new Event("input"));
    const records = ["Controlled stops", "Speed and turning", "Momentum and redirects", "Precision at speed",
      "Fine braking", "Center accuracy"]
      .map((name, i) => ({ name, level: i+1, generation: 2*i+2, passed: 177, total: 180 }));
    const curriculum = {
      level: 3, levels: records.length, name: records[2].name, description: "Recover from a change of target.",
      radius: 78, accuracy: 55, timeLimit: 1.08, allowance: .55,
      successes: 900, needed: 1800, practiceRadius: 96.5, practiceAllowance: .675,
      cleared: records.slice(0, 2), retention: [],
    };
    function checkLessonPath(cleared, currentLevel = null) {
      const path = byId("lessonPath");
      check(path?.matches("ol") && visible("lessonPath"), "Missing training level list");
      const steps = path.querySelectorAll(":scope > li");
      check(steps.length === curriculum.levels, "Wrong number of training levels");
      check(visible("lessonLevel") && visible("lessonName") &&
        byId("lessonLevel").textContent === "Level " + curriculum.level + " of " + curriculum.levels &&
        byId("lessonName").textContent === curriculum.name, "Lesson heading out of sync with the curriculum");
      for (const [index, step] of steps.entries()) {
        const level = index + 1;
        const state = level <= cleared ? "cleared" : level === currentLevel ? "current" : "upcoming";
        check(step.getClientRects().length && step.dataset.state === state, "Expected level " + level + " to be " + state);
        check(step.getAttribute("aria-current") === (level === currentLevel ? "step" : null),
          "Incorrect current step marker on level " + level);
        const name = level === curriculum.level ? curriculum.name : curriculum.cleared[index]?.name;
        check(step.ariaLabel?.includes("Level " + level) && (!name || step.ariaLabel.includes(name)),
          "Missing accessible label for level " + level);
        if (name && innerWidth > 760) check(step.innerText.includes(name), "Missing level name " + name);
      }
    }
    Object.assign(window.lesson, {
      curriculum, active: true, phase: "learning", exams: [], history: [{ generation: 4, passed: 50, total: 60 }],
      updatedAt: new Date().toISOString(), throughput: { generationsPerMinute: 75, secondsPerGeneration: .8,
        updateSeconds: .075, workers: 6, window: 4, accepted: 2 }, resources: { ...resources, workers: 6, practiceWorkers: 6 },
      reward: { level: 3, generation: 4, attempts: 40, passed: 35, comparisons: 32, improved: 11,
        mean: .69, completion: .35, precision: .14, speed: .08, efficiency: .08, stability: .04, slope: 1.3 },
      trace: { ...window.lesson.trace, targets: [[0,100,0],[1,20,1300],[2,30,1800]] },
    });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => visible("lessonProgress"), "No progress on the harder level");
    checkLessonPath(2, 3);
    check(visible("drivePace") && byId("drivePace").textContent === "75 generations/min" &&
      visible("driveSpeed") && byId("driveSpeedStats").textContent.includes((.8).toLocaleString()+" s") &&
      byId("driveSpeedStats").textContent.includes("75 ms") &&
      byId("driveSpeedStats").textContent.includes("2 / 4") &&
      byId("driveSpeedNote").textContent.includes("4 generations with 6 simulation workers") &&
      byId("driveCounts").textContent.includes((81234).toLocaleString()), "Generation speed confused with GPU speed");
    check(visible("driveReward") && byId("driveRewardMean").textContent === "69 / 100" &&
      !byId("driveReward").open, "Missing compact practice reward");
    byId("driveReward").open = true;
    check(byId("driveRewardParts").querySelectorAll("dd").length === 5 &&
      byId("driveRewardParts").textContent.includes("14 / 30") &&
      byId("driveRewardRuns").textContent.includes("35 of 40 random practice stops") &&
      byId("driveRewardTrials").textContent.includes("11 of 32") &&
      byId("driveRewardPrecision").textContent.includes((15.7).toLocaleString()),
      "Reward breakdown mixed up practice, alternatives or development tests");
    layout();
    check(byId("lessonProgress").position === .5 &&
      byId("lessonLimits").textContent.includes((96.5).toLocaleString()) &&
      byId("driveExamRule").textContent.includes("twice") && byId("driveStopRule").textContent.includes("78") &&
      byId("driveEntry").textContent.includes("55") && byId("driveEntry").textContent.includes("8%") &&
      byId("driveNext").textContent.includes("median error") && byId("driveComparison").querySelector("td.amber") &&
      byId("driveHistory").querySelectorAll("circle").length === 1, "Mixed standards across levels");
    check(byId("driveSource").textContent.includes("Level 3"), "Replay stayed on a previous level");
    for (const [frame, distance] of [100,400,30].entries()) {
      seek.value = String(frame);
      seek.dispatchEvent(new Event("input"));
      check(byId("driveReadout").textContent.includes(distance + " uu"), "Wrong redirect on frame " + frame);
    }
    byId("lessonRecord").open = true;
    Object.assign(curriculum, {
      successes: 1936, practiceRadius: 78, practiceAllowance: .55, retention: [{ ...records[0], qualified: false }],
    });
    Object.assign(window.lesson, { phase: "exam", exams: [success,success,success] });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => byId("lessonGate").textContent.includes("fell short"), "A failed retention check was hidden");
    checkLessonPath(2, 3);
    check(byId("driveReward").open, "Refresh closed the inspected reward");
    check(!visible("drivePace") && !visible("driveSpeed"), "The exam kept showing active training speed");
    check(byId("lessonProgress").position === 1 && byId("lessonRecord").open &&
      byId("lessonRows").querySelector("td.amber") && byId("lessonRows").children.length === 2 &&
      !byId("aiStop").disabled, "Failed retention reported as final mastery");
    layout();
    Object.assign(curriculum, {
      level: 4, name: records[3].name, radius: 48, accuracy: 30, timeLimit: 1.05, allowance: .33,
      practiceRadius: 48, practiceAllowance: .33, successes: 2456, needed: 2400, cleared: records.slice(0,4),
      retention: records.slice(0,3).map(row => ({ ...row, qualified: true })),
    });
    Object.assign(window.lesson, { phase: "mastered", active: false, generation: 8 });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => byId("lessonLevel").textContent.includes("4 of 6"), "New levels did not appear");
    checkLessonPath(4);
    check(!visible("driveReward"), "An earlier practice batch carried over to a newer level");
    check(!byId("aiStart").disabled && byId("lessonGate").textContent.includes("level 5"),
      "An old final certificate blocked narrower levels");
    Object.assign(records[3], { radius: 48, maxSpeed: 20, miss: 26, p95: 39 });
    Object.assign(curriculum, {
      level: 5, name: records[4].name, radius: 24, accuracy: 13, tail: 18, maxSpeed: 8, timeLimit: 1.045,
      allowance: .26, practiceRadius: 36, practiceAccuracy: 21.5, practiceTail: 29, practiceSpeed: 14,
      practiceAllowance: .295, overall: .98, direction: .95, successes: 1800, needed: 3600, retention: [],
    });
    const precise = { ...success, miss: 12, p95: 17, timeBudget: 3.3 };
    Object.assign(window.lesson, {
      generation: 9, active: true, phase: "learning", exams: [], current: { ...precise, ...score(20,20,18), miss: 12, p95: 19 },
      updatedAt: new Date(Date.now()-180000).toISOString(),
    });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => visible("driveTail"), "New error measurements are hidden");
    checkLessonPath(4, 5);
    check(!visible("drivePace") && !visible("driveSpeed") && !visible("driveResources") &&
      byId("aiTrainingState").textContent.includes("out of date"), "A stale report showed live workload");
    check(byId("driveRates").textContent.includes("98%") && byId("driveRates").textContent.includes("95%") &&
      byId("driveScore").classList.contains("amber") && byId("driveAngles").querySelector("dd.amber") &&
      byId("driveNext").textContent.includes("P95 error") && byId("driveComparison").querySelector("td:last-child.amber") &&
      byId("lessonLimits").textContent.includes("14 → 8 uu/s") && byId("lessonLimits").textContent.includes("29 → 18 uu") &&
      byId("lessonRows").textContent.includes("Highest P95 39 uu") && byId("lessonRows").textContent.includes("48 uu radius"),
      "Tighter thresholds or prior accuracy records missing");
    layout();
    Object.assign(curriculum, { successes: 3700, practiceRadius: 24, practiceTail: 18, practiceAccuracy: 13, practiceSpeed: 8 });
    Object.assign(window.lesson, {
      phase: "exam", generation: 10, current: precise, exams: [precise, { ...precise, p95: 19 }, { ...precise, seconds: 3.31 }],
    });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => byId("driveExamRows").querySelectorAll(".accuracyRow").length === 3, "Unseen exam margins missing");
    check(byId("driveMastery").textContent === "1 / 3 passed" &&
      byId("driveExamRows").querySelectorAll(".accuracyRow .amber").length === 2,
      "Pass rates hid imprecise or late stops");
    layout();
    const centered = { ...precise, miss: 4, p95: 7 };
    Object.assign(curriculum, {
      level: 6, name: records[5].name, radius: 12, accuracy: 5, tail: 8, maxSpeed: 2, timeLimit: 1.04,
      allowance: .2, successes: 4900, needed: 4800, cleared: records, retention: records.slice(0,5).map(row => ({ ...row, qualified: true })),
    });
    Object.assign(window.lesson, {
      phase: "mastered", active: false, generation: 12, current: centered, exams: [centered,centered,centered],
    });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => byId("driveMastery").textContent === "Skill passed", "Final level did not finish the skill");
    checkLessonPath(6);
    check(byId("driveStopRule").textContent.includes("at 2 units per second") &&
      byId("lessonRetention").textContent.includes("5 of 5") && !byId("aiStart").disabled &&
      byId("aiStop").disabled && byId("driveNext").textContent.includes("177 of 180"), "Final certificate incomplete");
    layout();
    // A new level can supersede a previous final certificate. One miss must
    // remain visible even when rounded percentages would call it perfect.
    const sweep = { ...score(20,20,20), miss: .9, p95: 1.5, worst: 1.995, timeBudget: 3.25 };
    const almost = { ...sweep, passed: 29999, total: 30000, proficiency: proficiency(29999),
      groups: { straight: [9999,10000], turn: [10000,10000], reverse: [10000,10000] } };
    const fresh = { ...sweep, qualified: true, passed: 294, total: 300, proficiency: proficiency(294),
      groups: { straight: [98,100], turn: [98,100], reverse: [98,100] } };
    const weakTurn = { ...fresh, passed: 297, qualified: false, proficiency: proficiency(297),
      groups: { straight: [100,100], turn: [97,100], reverse: [100,100] } };
    Object.assign(curriculum, {
      levels: 7, level: 7, name: "Precision stop", radius: 2, accuracy: 1, tail: 1.7, maxSpeed: 1,
      timeLimit: 1.03, overall: .98, direction: .98, successes: 6100, needed: 6000, cleared: records,
      retention: [{ ...records[0], ...fresh }, { ...records[1], ...weakTurn }],
    });
    Object.assign(window.lesson, {
      phase: "exam", active: true, generation: 13, current: almost, best: almost,
      history: [{ generation: 13, passed: almost.passed, total: almost.total }],
      exams: [almost, { ...sweep, worst: 2.001 }, weakTurn],
    });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => visible("lessonStrict") && byId("lessonLevel").textContent.includes("7 of 7"), "Final standard missing");
    checkLessonPath(6, 7);
    check(byId("lessonStrict").textContent.includes("98% in every starting direction") &&
      byId("lessonStrict").textContent.includes("2 units") && byId("lessonGate").textContent.includes("fell short") &&
      byId("driveRates").textContent.includes("98% overall and 98%") && byId("lessonRetention").textContent.includes("1 of 6"),
      "Earlier-level retest ignored the final per-direction rates or final limits unclear");
    check(byId("driveScore").textContent !== "100%" && !byId("driveBest").textContent.includes("100%") &&
      !byId("driveHistory").getAttribute("aria-label").includes("100%") &&
      byId("driveAngles").querySelector("dd").textContent === (99.99).toLocaleString() + "%" &&
      byId("driveExamRows").querySelector("td").textContent !== "100%", "A near-perfect score rounded up to 100%");
    check(byId("driveComparison").querySelector("td.worst").textContent.includes((1.995).toLocaleString()) &&
      byId("driveExamRows").querySelector(".accuracyRow .amber").textContent.includes("Worst") &&
      byId("driveMastery").textContent === "1 / 3 passed", "An error over two units counted as a pass");
    check(visible("graduation") && byId("graduationTally").textContent === "0 / 3 passed" &&
      byId("graduationStatus").textContent.includes("qualification and all earlier-level retests"), "Graduation conflated with qualification");
    Object.assign(window.lesson, {
      current: { ...fresh, insideLate: 5, shortHolds: 4, holdRestarts: 12 },
      reward: { profile: "controlled-stop", level: 7, generation: 13, passed: 9, attempts: 10, slope: 2,
        mean: .83, completion: .54, precision: .03, speed: .1, efficiency: .08, stability: .08,
        comparisons: 10, improved: 4 },
    });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => visible("driveHolds"), "Missing development hold information");
    check(byId("driveHolds").textContent.includes("12 of 300 starts") &&
      byId("driveHolds").textContent.includes("4 of 5 late stops") &&
      byId("driveMisses").textContent.includes("1 ended outside"), "Mixed up interrupted and late holds");
    const parts = byId("driveRewardParts").textContent, explanation = byId("driveRewardPrecision").textContent;
    check(visible("driveReward") && byId("driveRewardMean").textContent === "83 / 100" &&
      parts.includes("54 / 60") && parts.includes("3 / 5") && parts.includes("8 / 10") &&
      explanation.includes("uninterrupted first hold") && explanation.includes((3.75).toLocaleString()) &&
      explanation.includes("two-unit limit") && explanation.includes((1.8).toLocaleString()+" of 5 precision points"),
      "The final-level driving practice reward used the wrong scale or changed the exam limits");
    layout();
    const slow = { ...fresh, passed: 288, qualified: false, insideLate: 0,
      groups: { straight: [96,100], turn: [96,100], reverse: [96,100] },
      proficiency: { ...proficiency(300), speed: 288 } };
    Object.assign(window.lesson, { current: slow, phase: "learning", exams: [] });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => byId("driveNext").textContent.includes("98% speed"), "Speed failure did not block qualification");
    check(!visible("driveHolds"), "Old hold counts were carried into a new score");
    const skillRows = byId("driveSkillRows");
    check(visible("driveSkills") && skillRows.children.length === 5 && byId("driveTarget").textContent.includes("98%") &&
      skillRows.querySelectorAll("tr.amber").length === 1 && skillRows.querySelector("tr.amber").textContent.includes("Speed") &&
      skillRows.querySelector("tr.amber").textContent.includes("6 short") && skillRows.textContent.includes("288 / 300") &&
      byId("driveMisses").textContent.includes("12 completed the hold") &&
      byId("driveSkillRule").textContent.includes("3% extra travel time"), "Quality failures were hidden or counted as physical misses");
    // Driving alternates whole batches. Finishing the focused half alone
    // cannot imply that the next readiness check is available.
    curriculum.correction = {
      active: true, level: 2, name: records[1].name, misses: 2, startedGeneration: 12, checking: false,
      practice: 192, focused: 192, target: 192, checks: 0, trigger: curriculum.retention[1],
    };
    window.fastRevision++;
    byId("refresh").click();
    await until(() => visible("correction"), "Driving corrective practice missing");
    check(byId("correctionProgress").position === .5 && byId("correctionStats").textContent.includes("0 / 192 mixed") &&
      byId("driveNext").textContent.includes("both sets") && byId("graduationHeadline").textContent.includes("Level 2 retest") &&
      byId("graduationGroups").textContent.includes("Turning") && !visible("correctionCheck"),
      "Half a driving practice cycle appeared ready or lost the original retest");
    layout();
    delete curriculum.correction;
    Object.assign(curriculum, {
      retention: records.map(row => ({ ...row, ...fresh })),
      graduation: [fresh, weakTurn],
    });
    Object.assign(window.lesson, { phase: "exam", current: fresh, best: fresh, exams: [fresh,fresh,fresh] });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => byId("graduationTally").textContent === "1 / 3 passed", "Missing qualified graduation batch");
    checkLessonPath(6, 7);
    check(byId("lessonRetention").textContent.includes("6 of 6") && skillRows.querySelectorAll("tr.mint").length === 5 &&
      byId("graduationRows").querySelector("td.amber").textContent === "97%" &&
      byId("graduationRows").textContent.includes("High speed with two redirects") &&
      byId("driveMastery").textContent === "3 / 3 passed" && !byId("aiStop").disabled,
      "A 97% direction passed or qualification changed during graduation");
    layout();
    curriculum.graduation = [fresh,fresh,fresh];
    Object.assign(window.lesson, { phase: "mastered", active: false });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => byId("graduationTally").textContent === "3 / 3 passed", "Final graduation result missing");
    checkLessonPath(7);
    check(!byId("aiStart").disabled && byId("aiStop").disabled && byId("driveMastery").textContent === "Skill passed" &&
      byId("lessonGate").textContent.includes("next skill"), "Old driving certificate blocked the new suite");
    layout();
    const lessons = ["driving", ...skills].map((id, i) => ({
      id, name: i ? id.replaceAll("_", " ") : "Ground driving", category: "Driving and recovery",
      metric: "Heading error to ball before impact", units: "degrees",
    }));
    const suite = { active: "driving", lessons, finished: false, completed: [] };
    Object.assign(window.lesson, { phase: "learning", active: true, suite });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => visible("roadmap"), "Training roadmap missing");
    check(!byId("roadmap").open && visible("driveStage") && !visible("studyTabs") &&
      byId("roadmapProgress").textContent.includes("0 of 84"), "Roadmap disrupted the level view");
    byId("roadmap").open = true;
    const list = byId("roadmapList"), search = byId("roadmapSearch");
    check(list.children.length === 84 && list.firstChild.ariaCurrent === "step" &&
      list.lastChild.textContent.includes("Locked"), "Missing gated curriculum");
    search.value = "WAVE dash";
    search.dispatchEvent(new Event("input"));
    check(list.querySelectorAll("li:not([hidden])").length === 1 &&
      list.querySelector("li:not([hidden])").textContent.includes("wave dash"), "Roadmap search did not filter by skill");
    layout();
    const index = lessons.findIndex(row => row.id === "car_control");
    suite.active = lessons[index].id;
    suite.completed = lessons.slice(0,index).map(row => row.id);
    const mechanic = { ...sweep, groups: { standard: [20,20], varied: [20,20], pressure: [20,20] }, timeBudget: 6, qualified: true };
    Object.assign(curriculum, { description: lessons[index].metric, graduation: [mechanic], allowance: null,
      retention: records.map(row => ({ ...row, ...mechanic })),
      practiceAllowance: null, practiceRadius: 2, maxSpeed: null, practiceSpeed: null });
    Object.assign(window.lesson, { phase: "exam", skill: lessons[index].name, current: mechanic, best: mechanic,
      updatedAt: new Date().toISOString(), resources: { ...resources, practiceWorkers: 0, evaluationWorkers: 8 },
      teacher: null, blind: null, baseline: null, exams: [mechanic], generation: 21,
      reward: { level: 7, generation: 21, attempts: 40, passed: 35, comparisons: 32, improved: 11,
        mean: .69, completion: .35, precision: .14, speed: .08, efficiency: .08, stability: .04, slope: 2 } });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => byId("academySkill").textContent === lessons[index].name, "Lesson change did not update the title");
    check(byId("roadmap").open && search.value === "WAVE dash" && list.querySelectorAll("li:not([hidden])").length === 1,
      "Roadmap lost search on refresh");
    byId("roadmapCurrent").click();
    check(!search.value && list.children[index].ariaCurrent === "step" &&
      list.firstChild.textContent.includes("Passed") && list.children[index+1].textContent.includes("Locked") &&
      byId("roadmapNext").textContent.includes(lessons[index+1].name), "Missed skill advancement");
    check(!visible("driveReplay") && !visible("driveStage") && visible("mechanicReplay") &&
      visible("mechanicEmpty") && !visible("mechanicStage") && !visible("drivingMeasure") && !visible("studyTabs") &&
      byId("lessonLimits").textContent.includes("degrees") && byId("lessonLimits").textContent.includes("6 s") &&
      byId("lessonDescription").textContent.includes("Heading error") && byId("driveAngles").textContent.includes("Pressure") &&
      byId("driveComparison").textContent.includes("°") && byId("driveExamRows").textContent.includes("Competitive") &&
      byId("driveExams").textContent.includes("Varied") && byId("graduationTally").textContent === "1 / 3 passed" &&
      byId("driveRewardParts").textContent.includes("14 / 30") && !visible("driveHolds") &&
      byId("driveRewardRuns").textContent.includes("practice attempts") && !byId("academy").innerText.includes("instructor") &&
      byId("driveSkillRule").textContent.includes("drill clock") && byId("driveRewardPrecision").textContent.includes("12 of 15"),
      "Mechanical skill inherited driving-only measurements");
    checkLessonPath(6, 7);
    check(visible("driveResources") && workerStats()[0] === "—" && workerStats()[1] === "8 / 8",
      "Mechanics exam invented practice participation or lost evaluation counts");
    check(!visible("driveAssessment") && !visible("driveFocus"), "Legacy report invented a schedule or training emphasis");
    const replay = (passed, generation) => ({
      skill: "car_control", level: 7, generation, group: "pressure", size: 2, passed, success: true,
      failed: passed ? [] : ["precision"], radius: 2, error: passed ? .083 : 3.21,
      frames: [0,1,2,3].map(i => [
        [0, 200+i*40, 95+i*15],
        [45-i*20, -750+i*300, 17, Math.PI/2+i*.1, 0, 0, 1200, 78-i, Number(i===3), 0],
        [200, 800-i*70, i ? 160 : 17, -Math.PI/2, i===1 ? .3 : 0, i===2 ? Math.PI : 0, 800, 54, 0, 0],
        [850, -2000, 17, 1.25, 0, 0, 0, 22, 0, 0],
        [0, 2200, 17, -1.2, 0, 0, 0, 45, 0, 0],
        i === 1 ? [.725, .25, .375, -.125, .625, 0, 1, 0] :
          i === 2 ? [-.5, -.35, -.9999, .25, -.025, 0, 0, 0] : [0, 0, 0, 0, 0, 0, 0, 0],
      ]),
    });
    window.lesson.replays = [replay(true,19),replay(false,18)];
    window.lesson.lastExam = { skill: "car_control", level: 7, generation: 16, overall: .98, direction: .98,
      accuracy: 1.6, radius: 2, tail: 1.95, exams: [{ ...mechanic, qualified: false, passed: 59,
        groups: { ...mechanic.groups, pressure: [19,20] },
        proficiency: { completion: 59, precision: 59, speed: 59, efficiency: 59, stability: 59 } }],
      retention: [], graduation: [] };
    window.lesson.reward.focus = { completion: .1, precision: .425, speed: .175, efficiency: .2, stability: .1 };
    Object.assign(window.lesson, { phase: "learning", resources, exams: [],
      assessmentInterval: 8, developmentGeneration: 16,
      history: [8,16].map(generation => ({ generation, passed: 60, total: 60 })),
      guidance: { level: 7, generation: 21, starts: 120, passed: 81, rescued: 14, verified: 88, stalled: true, weakGroup: "pressure", repairCount: 2,
        reviewLevel: 4, reviewStarts: 9, reviewPassed: 7 },
      throughput: { ...window.lesson.throughput, kind: "mechanics", workers: 8, practicePerMinute: 1800 } });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => visible("driveSpeed"), "Missing mechanics throughput");
    check(visible("mechanicStage") && !visible("driveReplay") && byId("mechanicSource").textContent.includes("Gen 19") &&
      byId("clipMetric").textContent.includes("0.083°") && byId("clipPass").ariaPressed === "true",
      "Missing real mechanics replay or incorrect practice grade");
    check(visible("lastExamNote") && byId("lastExamNote").textContent.includes("Gen 16") &&
      byId("driveExamRows").innerText.includes("59 / 60") &&
      byId("driveExamRows").innerText.includes("Pressure 19/20 · 1 short of 20") &&
      byId("driveExamRows").innerText.includes("1 incomplete · 0 completed but outside the limits"),
      "Discarded the last mastery exam or lost the reason an overall pass missed a scenario requirement");
    if (innerWidth > 950) check(byId("mechanicReplay").getBoundingClientRect().left >
      byId("driveProgress").getBoundingClientRect().left, "Replay is missing from the right pane");
    byId("clipMiss").click();
    const slider = byId("clipSeek"), canvas = byId("mechanicField");
    check(byId("clipSpeed").value === "1" && !visible("clipPinch") &&
      byId("clipReadout").textContent.includes("Car speed"), "Replay default must show real time and identify the car");
    check(visible("clipContact") && byId("clipContact").textContent.includes("0.20 s"),
      "Missing first contact timestamp");
    byId("clipContact").click();
    check(slider.value === slider.max && byId("clipActions").querySelector(".touch") &&
      byId("clipPlay").textContent === "Replay" && byId("clipCursor").style.left === "100%",
      "First contact did not pause at the corresponding speed and control sample");
    const axes = () => [...byId("clipReadout").querySelectorAll(".axis dd")].map(dd=>dd.textContent);
    const axis = (n,dir) => n.toLocaleString()+"% "+dir;
    check(axes().join("|")==="0%|0%|0%|0%|0%" &&
      !byId("clipReadout").querySelector("[data-active]"), "Neutral frame retained previous inputs");
    overheadPose(canvas, slider, 2);
    check(axes().join("|") === [axis(50,"Rev"),axis(35,"L"),axis(99.99,"Down"),axis(25,"R"),axis(2.5,"L")].join("|") &&
      byId("clipActions").querySelector('[aria-label="Braking active"]') &&
      byId("clipReadout").querySelector("[data-braking]"), "Forward travel with reverse input lost braking or signed axes");
    check([...byId("clipReadout").querySelectorAll("dd")].every(dd => dd.scrollWidth <= dd.clientWidth + 1 &&
      dd.offsetHeight <= 25), "Axis readout wrapped or overflowed at " + innerWidth);
    layout();
    function checkRightTurn() {
      const start = overheadPose(canvas, slider, 0), right = overheadPose(canvas, slider, 1);
      check(right.e > start.e && right.f > start.f && right.b > 0 && byId("clipReadout").textContent.includes("25% R"),
        "Practice right turn must bend down when facing screen right");
    }
    checkRightTurn();
    check([...byId("clipReadout").querySelectorAll(".axis dt")].map(dt=>dt.textContent).join("|") ===
      "Throttle|Steer|Pitch|Yaw|Roll" &&
      axes().join("|") === [axis(72.5,"Fwd"),axis(25,"R"),axis(37.5,"Up"),axis(12.5,"L"),axis(62.5,"R")].join("|") &&
      byId("clipActions").querySelector('[aria-label="Forward active"]') &&
      !byId("clipReadout").querySelector("[data-braking]"), "Analog driving or aerial inputs were rounded or mirrored");
    check(byId("clipPlay").textContent === "Play" && byId("clipResult").textContent.includes("precision") &&
      byId("clipReadout").textContent.includes("25% R") && byId("clipActions").querySelectorAll(".held").length === 2 &&
      byId("mechanicSource").textContent.includes("Gen 18"), "Failed attempt, controls or timeline were lost");
    const close = canvas.toDataURL();
    byId("clipField").click();
    checkRightTurn();
    const fieldView = canvas.toDataURL();
    byId("clipSide").click();
    check(fieldView !== close && canvas.toDataURL() !== fieldView && byId("clipSide").ariaPressed === "true",
      "Replay camera did not change");
    // Sample one wheel per car. The canvas transform gives the nose direction
    // and the wheel's vertical offset from the car's longitudinal axis.
    function sidePoses(frame) {
      const ctx = canvas.getContext("2d"), arc = ctx.arc, cars = [];
      ctx.arc = function(x, y, radius, ...args) {
        if (radius === 3.5 && x === 8) {
          const { a, b, d } = this.getTransform();
          cars.push({ noseX: a, noseY: b, wheelY: d*y });
        }
        return arc.call(this, x, y, radius, ...args);
      };
      try {
        slider.value = String(frame);
        slider.dispatchEvent(new Event("input"));
      } finally {
        delete ctx.arc;
      }
      return cars;
    }
    const [defender, norm] = sidePoses(0).slice(-2);
    check(defender.noseX < 0 && norm.noseX > 0 && defender.wheelY > 0 && norm.wheelY > 0,
      "Facing the other car turned an upright car upside down");
    check(sidePoses(2).at(-2).wheelY < 0, "Side view hid an actual roll onto the roof");
    const jumping = sidePoses(1).at(-2);
    check(jumping.noseX < 0 && jumping.noseY < 0 && jumping.wheelY > 0,
      "Left-facing defender lost its nose-up pitch");
    change("clipSpeed", ".25");
    window.lesson.replays = [replay(false,20)];
    const focus = byId("driveFocusParts");
    check(visible("driveFocus") && focus.children.length === 5 &&
      [...focus.querySelectorAll("dt")].map(n => n.textContent).join("|") === "Completion|Precision|Speed|Efficiency|Stability" &&
      [...focus.querySelectorAll("dd")].map(n => n.textContent).join("|") ===
        [10, 42.5, 17.5, 20, 10].map(n => n.toLocaleString()+"%").join("|") &&
      byId("driveFocus").textContent.includes("recent practice") && byId("driveFocus").textContent.includes("all five") &&
      byId("driveRewardMean").textContent === "69 / 100" && byId("driveRewardParts").textContent.includes("14 / 30"),
      "Training emphasis replaced or mixed up raw reward points");
    check(visible("driveGuidance") && byId("driveGuidance").textContent.includes("No new best") &&
      byId("driveGuidance").textContent.includes("Extra Level 4 practice supplied 7 of 9") &&
      byId("driveGuidance").textContent.includes("no credit toward graduation") &&
      byId("driveGuidance").textContent.includes("fresh pressure starts") &&
      byId("driveGuidance").textContent.includes("2 verified corrections") &&
      byId("driveGuidance").textContent.includes("14 after") && byId("driveGuidance").textContent.includes("88 starts"),
      "Practice feedback mixed up instructor alternatives and verified starts");
    check(workerStats()[0] === "8 / 8" && byId("driveSpeedNote").textContent.includes("8 simulation workers") &&
      !byId("driveSpeedNote").textContent.includes("proposes"), "Mechanics borrowed driving update rules");
    check(byId("drivePace").textContent.includes("generations/min") &&
      byId("drivePace").textContent.includes((1800).toLocaleString()+" practice starts/min") &&
      byId("driveGeneration").textContent.includes("Gen 16") && byId("lessonNow").textContent.includes("Gen 21") &&
      visible("driveAssessment") && byId("driveAssessment").textContent.includes("Gen 21") &&
      byId("driveAssessment").textContent.includes("8 updates") && byId("driveNext").textContent.includes("before exams") &&
      byId("driveComparison").querySelector("th").textContent === "Gen 16" &&
      byId("driveHistory").querySelectorAll("circle").length === 2 &&
      byId("driveHistory").getAttribute("aria-label").includes("generation 16"),
      "Between assessments, the latest generation inherited an older score or training speed went missing");
    check(visible("executionEvidence") && byId("executionGen").textContent.includes("Gen 16") &&
      byId("executionSetup").textContent.includes("not recorded"), "Older assessment invented step measurements");
    window.lesson.current = { ...mechanic, passed: 53, qualified: false,
      groups: { standard: [20,20], varied: [18,20], pressure: [15,20] },
      proficiency: { ...proficiency(55), precision: 53 },
      execution: { minimum: .5, difficulty: [.7, 1], averages: { precision: 3.24 }, checks: [
        { target: "Reach the ball first", passed: 56, unreached: 0,
          misses: [{ reason: "An opponent got there first", count: 4 }] },
        { target: "Make contact by 2.12 s + 0.52 s × difficulty", passed: 55, unreached: 4,
          misses: [{ reason: "Late hit", count: 1 }] }
      ] } };
    window.fastRevision++;
    byId("refresh").click();
    await until(() => byId("executionMilestones").textContent.includes("Reach the ball first"),
      "Missing mechanic step breakdown");
    const steps = byId("executionMilestones").innerText, requirements = byId("executionRequirements").innerText;
    check(steps.includes("56 / 60") && steps.includes("4 × An opponent got there first") &&
      steps.includes("4 never reached") && steps.includes("1 × Late hit") &&
      steps.includes((2.484).toLocaleString()+"–"+(2.64).toLocaleString()+" s") &&
      byId("executionSummary").textContent.includes("6 short") && byId("executionSummary").textContent.includes("Pressure") &&
      requirements.includes("53 / 55") && requirements.includes("2°") && requirements.includes("15 uu per boost point") &&
      requirements.includes((3.24).toLocaleString()+"°") && requirements.includes("within 6 s") &&
      byId("executionLimits").textContent.includes("P95 error"), "Execution criteria, denominators or reasons incorrect");
    layout();
    window.lesson.current = mechanic;
    delete window.lesson.reward.focus;
    window.lesson.developmentGeneration = 21;
    window.lesson.history.push({ generation: 21, passed: 60, total: 60 });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => byId("driveGeneration").textContent.includes("Gen 21"), "New full assessment missing");
    check(!byId("executionMilestones").textContent.includes("Reach the ball first") &&
      byId("executionGen").textContent.includes("Gen 21"), "Execution evidence carried over to another model");
    check(visible("clipLatest") && byId("mechanicSource").textContent.includes("Gen 18") &&
      slider.value === "1" && byId("clipSpeed").value === ".25" && byId("clipSide").ariaPressed === "true",
      "Refresh replaced the paused replay");
    byId("clipLatest").click();
    check(byId("mechanicSource").textContent.includes("Gen 20") && !visible("clipLatest") &&
      byId("clipPlay").textContent === "Pause", "New attempt did not play");
    byId("clipPlay").click();
    check(!visible("driveFocus") && !focus.children.length && visible("driveRewardParts"),
      "A legacy report kept earlier priorities or lost its raw points");
    check(!byId("driveAssessment").textContent.includes("awaits") &&
      byId("driveHistory").querySelectorAll("circle").length === 3 &&
      byId("driveComparison").querySelector("th").textContent === "Gen 21", "Assessment label remained stale");
    window.lesson.phase = "exam";
    window.fastRevision++;
    byId("refresh").click();
    await until(() => !visible("lastExamNote"), "Prior mastery exam still visible in a new attempt");
    check(!byId("driveExamRows").innerText.includes("59 / 60"), "Prior exam counted for a new generation");
    check(!visible("clipDirections") && !visible("clipHandbrake") && byId("clipActions").textContent.includes("Slide"),
      "Powerslide indicators leaked into Car control");
    // The car points down but moves right across the two surrounding samples.
    // One-sided differences would incorrectly point diagonally.
    const slide = replay(true,20);
    slide.skill = suite.active = "powerslide";
    suite.completed = lessons.slice(0,lessons.findIndex(row=>row.id==="powerslide")).map(row=>row.id);
    window.lesson.recall = { skill: "car_control", passed: 8, total: 9, certified: 10, generation: 19 };
    const turn = [[0,0],[-60,60],[0,120],[0,200]];
    slide.frames.forEach((row,i) => {
      row[0][0] = 500; // Force the side camera to use X as the horizontal axis.
      row[1].splice(0, 4, ...turn[i], 17, Math.PI);
      row.at(-1)[7] = Number(i===1);
    });
    Object.assign(window.lesson, { skill: lessons.find(l => l.id === slide.skill).name, replays: [slide] });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => visible("clipHandbrake"), "Missing Powerslide input legend");
    check(visible("driveRecall") && byId("driveRecall").textContent.includes("8/9 fresh Level 7") &&
      byId("driveRecall").textContent.includes("certified controls from Gen 10"), "Missing earlier skill check");
    delete window.lesson.recall;
    check(!visible("clipDirections"), "Side view showed a top-down angle");
    const sliding = sidePoses(1).at(-1);
    check(sliding.noseX < 0 && sliding.wheelY > 0, "Side view inverted a car facing negative X");
    byId("clipClose").click();
    const poses = [];
    overheadPose(canvas, slider, 1, poses);
    check(visible("clipDirections") && byId("clipDirections").textContent.includes("estimated") &&
      byId("clipSeparation").textContent === "90° apart" && poses.at(-2).a > 1 && poses.at(-1).b > 1 &&
      byId("clipActions").querySelector('[aria-label="Handbrake active"]'),
      "Powerslide mixed up the handbrake, facing and estimated direction of travel");
    const motion = byId("clipMotion").getContext("2d");
    check(motion.getImageData(1,1,1,1).data[2] === 255 && motion.getImageData(600,1,1,1).data[2] !== 255,
      "Handbrake was not shown on the interval leading to its sample");
    byId("clipField").click();
    check(byId("clipSeparation").textContent === "90° apart", "Field camera lost the slip angle");
    overheadPose(canvas, slider, 2);
    check(byId("clipSeparation").textContent === "—" && byId("clipActions").querySelector('[aria-label="Handbrake inactive"]'),
      "Powerslide estimated motion across an impact or retained a released input");
    check(byId("clipActions").querySelector('[aria-label="Reverse active"]') &&
      !byId("clipReadout").querySelector("[data-braking]"), "Backing up was labeled as braking");
    layout();
    const shot = { ...replay(true, 20), skill: "ground",
      shot: { points: [[0, 2000, 350], [0, 3900, 275], [0, 5270, 100]], scored: true, seconds: 20/120 } };
    const offTarget = { ...shot, passed: false, success: false, failed: ["completion"], generation: 19,
      shot: { points: [[1200, 4800, 98]], scored: false, reason: "The shot was wide or hit a post" } };
    suite.active = shot.skill;
    Object.assign(window.lesson, { skill: lessons.find(l => l.id === shot.skill).name, replays: [shot, offTarget] });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => visible("clipShot"), "No attacking goal in Ground shooting");
    check(canvas.ariaLabel.includes("orange goal on the right") && byId("clipResult").textContent.includes("Would score") &&
      slider.max === "6", "Ball flight did not extend the ground shot replay");
    for (const view of ["Close", "Side", "Field"]) {
      byId("clip" + view).click();
      byId("clipContact").click();
      check(slider.value === "3" && byId("clipActions").querySelector(".touch") &&
        axes().every(value => value === "0%"), "Ground shooting lost the contact frame");
      const atContact = canvas.toDataURL();
      const recorder = canvas.getContext("2d"), shade = recorder.createRadialGradient;
      let ball;
      recorder.createRadialGradient = function(...args) {
        ball = this.getTransform().transformPoint({ x: args[3], y: args[4] });
        return shade.apply(this, args);
      };
      try {
        slider.value = slider.max;
        slider.dispatchEvent(new Event("input"));
      } finally {
        delete recorder.createRadialGradient;
      }
      check(ball.x > canvas.width * .75 && ball.x < canvas.width && ball.y > 0 && ball.y < canvas.height &&
        byId("clipClock").textContent === "0.37 / 0.37 s", "Shot ended outside the target view or overstated flight time");
      check(canvas.toDataURL() !== atContact && byId("clipFlight").textContent.includes("Unopposed") &&
        !byId("clipActions").querySelector(".touch,.held") && axes().every(value => value === "—") &&
        byId("clipCursor").style.left === "100%", "Ground shot projected extra car movement or controls");
    }
    byId("clipMiss").click();
    byId("clipContact").click();
    check(slider.max === "4" && byId("clipResult").textContent.includes("No goal") &&
      byId("clipMetric").textContent === offTarget.shot.reason &&
      byId("clipFlight").textContent.includes("Dashed"), "Ground shot missed flight or mixed up outcomes");
    layout();
    for (const [id, kind, label, outcome] of [
      ["direction", "lane", "Open lane · 30°", "Reached lane"],
      ["aerial", "lane", "Upfield →", "Reached target"],
      ["low_boost_save", "clear", "Defend blue goal", "Cleared"],
      ["flip_reset", "lane", "Keep ball in reach", "In reach"],
      ["double_touch", "goal", "Orange goal", "Would score"],
      ["placement", null, "550 uu", "Passed"],
    ]) {
      const clip = { ...replay(true, 20), skill: id };
      if (kind) {
        clip.shot = { kind, met: true, scored: kind === "goal",
          points: [[-100, 800, 400], kind === "goal" ? [0, 5230, 94] : [-693, 1520, 94]], seconds: 2/15 };
        if (id === "double_touch") clip.frames[1][1][8] = 1;
      }
      else {
        // A placement can finish on the recorded field, with active cars.
        const end = structuredClone(clip.frames.at(-1));
        end[0] = [-550, 5230, 98];
        end[1][8] = 0;
        clip.frames.push(end);
      }
      suite.active = id;
      Object.assign(window.lesson, { skill: lessons.find(l => l.id === id).name, replays: [clip] });
      window.fastRevision++;
      byId("refresh").click();
      await until(() => byId("clipTarget").textContent.includes(label), "Missing target for " + id);
      check(byId("clipResult").textContent.includes(outcome) &&
        byId("clipResult").textContent.includes("Would score") === (kind === "goal") &&
        slider.max === (kind ? "5" : "4"), "Misleading ball outcome for " + id);
      for (const view of ["Close", "Side", "Field"]) {
        byId("clip" + view).click();
        slider.value = slider.max;
        slider.dispatchEvent(new Event("input"));
        check(byId("clipFlight").textContent.includes("Unopposed") === !!kind &&
          axes().every(value => value === "—") === !!kind, "Mixed ball-only flight with real cars for " + id);
      }
      if (id === "low_boost_save") check(canvas.ariaLabel.includes("blue goal on the left"), "Save showed wrong goal");
      if (id === "aerial") check(!canvas.ariaLabel.includes("30 degrees"), "Aerial borrowed the direction target");
      if (id === "placement") check(byId("clipFlight").textContent.includes("0.07 s after first touch"),
        "Live placement lost the duration after contact");
      // The fixture's keeper starts at positive X, leaving negative X open.
      // Inspect the target ring in the fixed-scale, top-down field view.
      if (id === "direction" || id === "placement") {
        const proto = CanvasRenderingContext2D.prototype, arc = proto.arc, rings = [];
        proto.arc = function(x,y,r,...args) {
          if (r === 9) rings.push([x,y]);
          return arc.call(this,x,y,r,...args);
        };
        try { byId("clipField").click(); } finally { proto.arc = arc; }
        const scale = 294/8192;
        const [side, depth] = id === "direction" ? [-1200/Math.sqrt(3), 320+1200] : [-550, 5120];
        check(rings.some(([x,y]) => Math.abs(x-(320+depth*scale)) < .01 && Math.abs(y-(160-side*scale)) < .01),
          "Marker on wrong side of the open target for " + id);
      }
      check(visible("clipRelease") === (id === "double_touch"), "Last hit shortcut on incorrect attempt");
      if (id === "double_touch") {
        byId("clipContact").click();
        check(slider.value === "1", "First touch lost the setup");
        byId("clipRelease").click();
        check(slider.value === "3" && byId("clipActions").querySelector(".touch"), "Last hit skipped the finish");
      }
      layout();
    }
    const pinch = { ...replay(true, 20), skill: "kuxir",
      pinch: { speeds: [400, 300, 200, 4000, 3500], seconds: 30/120, horizontal: true, scored: true } };
    const goal = structuredClone(pinch.frames.at(-1));
    goal[0][1] = 5230;
    goal[1][8] = 0;
    pinch.frames.push(goal);
    suite.active = pinch.skill;
    Object.assign(window.lesson, { skill: lessons.find(l => l.id === pinch.skill).name,
      replays: [pinch, { ...replay(false, 19), skill: pinch.skill }] });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => visible("clipPinch"), "Pinch replay has no measured ball speed");
    byId("clipContact").click();
    check(byId("clipBallLabel").textContent === "Horizontal ball speed" &&
      byId("clipBallSpeed").textContent === "144 km/h · 89 mph" &&
      visible("clipAtGoal") && byId("clipGoalSpeed").textContent === "126 km/h · 78 mph" &&
      byId("clipLaunchSpeed").textContent === byId("clipBallSpeed").textContent &&
      byId("clipSpeed").value === ".25", "Missing measured launch speed or lost slow motion");
    slider.value = slider.max;
    slider.dispatchEvent(new Event("input"));
    check(byId("clipBallSpeed").textContent === "126 km/h · 78 mph" &&
      byId("clipGoalSpeed").textContent === byId("clipBallSpeed").textContent &&
      byId("clipLaunchSpeed").textContent === "144 km/h · 89 mph" &&
      byId("clipClock").textContent === "0.25 / 0.25 s", "Lost post-contact speed or precise shot duration");
    layout();
    byId("clipMiss").click();
    check(!visible("clipPinch") && byId("clipSpeed").value === ".25", "Old clip inherited a speed or reset playback");
    window.lesson.replays = [{ ...replay(false, 20), skill: pinch.skill, success: false, failed: ["completion"],
      pinch: { speeds: [400, 300, 200, 3333.32], horizontal: true, scored: false } }];
    window.fastRevision++;
    byId("refresh").click();
    await until(() => !byId("clipLatest").hidden, "Missing failed pinch");
    byId("clipLatest").click();
    byId("clipContact").click();
    check(!visible("clipAtGoal") && byId("clipLaunchSpeed").textContent.startsWith((119.99).toLocaleString()+" km/h"),
      "The failed pinch invented a goal or rounded a miss up to passing speed");
    const carry = { ...replay(true, 20), skill: "air_bump",
      airBump: { keeperSlot: 3, touches: [1, 3], release: 4, bump: 5, scored: true, seconds: 44/120 } };
    const failedCarry = { ...replay(false, 19), skill: "air_bump", success: false, failed: ["completion"],
      airBump: { keeperSlot: 1, touches: [3], scored: false, failure: "The ball got away" } };
    carry.frames[1][1][8] = 1;
    for (const y of [4400, 4900, 5220]) {
      const row = structuredClone(carry.frames.at(-1));
      row[1][8] = 0;
      row[0][1] = y;
      carry.frames.push(row);
    }
    suite.active = carry.skill;
    Object.assign(window.lesson, { skill: lessons.find(l => l.id === carry.skill).name, replays: [carry, failedCarry] });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => visible("clipBumpEvents"), "Missing live carry and bump markers");
    const marks = byId("clipBumpEvents").children;
    check(marks.length === 5 && byId("clipSide").ariaPressed === "true" &&
      !visible("clipRelease") && !visible("clipContact"), "Air bump replay did not highlight the carry sequence");
    for (const [index, at, label] of [[0, 1, "1 verified carry touch"], [1, 3, "2 verified carry touches"],
      [2, 4, "Ball released"], [3, 5, "Keeper bumped"], [4, 6, "Goal"]]) {
      marks[index].click();
      check(slider.value === String(at) && marks[index].ariaCurrent === "step" &&
        byId("clipFlight").textContent.includes(label), "Air bump marker skipped " + label);
    }
    check(byId("clipClock").textContent === "0.37 / 0.37 s" && axes().every(value => value !== "—"),
      "Keeper play lost controls or overstated the terminal substep");
    const keeperLabels = [], paint = canvas.getContext("2d"), drawText = paint.fillText;
    paint.fillText = function(text, x, y, ...args) {
      if (text === "Keeper") keeperLabels.push(x);
      return drawText.call(this, text, x, y, ...args);
    };
    try { byId("clipField").click(); } finally { delete paint.fillText; }
    check(keeperLabels.length === 1 && Math.abs(keeperLabels[0] - (320+2200*294/8192)) < .01,
      "Keeper label followed the wrong opponent");
    layout();
    byId("clipMiss").click();
    marks[0].click();
    check(marks.length === 1 && byId("clipMetric").textContent === failedCarry.airBump.failure &&
      byId("clipFlight").textContent.includes("The ball got away"), "Miss inherited a bump or lost its reason");
    const legacyBump = { ...replay(false, 20), skill: "air_bump" };
    window.lesson.replays = [legacyBump];
    window.fastRevision++;
    byId("refresh").click();
    await until(() => visible("clipLatest"), "No newer legacy replay");
    byId("clipLatest").click();
    check(!visible("clipBumpEvents") && visible("clipContact"), "A legacy replay invented verified bump events");
    // The designated receiver in slot 2 can be farther away than the
    // covering teammate. Keep that car visible even before the release.
    const passing = { ...replay(true, 20), skill: "pass_play", size: 3 };
    const bank = { ...replay(false, 19), skill: "pass_play", size: 1,
      shot: { kind: "clear", met: true, scored: false, seconds: 2/15,
        points: [[-3200, 1800, 120], [-3050, 1900, 105]] } };
    const carAt = (x,y,hit=false) => [x,y,17,Math.PI/2,0,0,900,40,+hit,0];
    const idle = [0,0,0,0,0,0,0,0];
    passing.frames = Array.from({ length: 8 }, (_,i) => [
      [0, Math.max(0,i-1)*150, 95], carAt(0,-260+i*70,i===1), carAt(1300, 1850),
      carAt(100,2250-i*160,i===7), carAt(-1300,2300), carAt(-300,200), carAt(0,3800), idle,
    ]);
    bank.frames = passing.frames.map((row,i) => [
      [-3980+Math.abs(i-4)*180, i*200, 100],carAt(-3260,i*170,i===1||i===7),row[2],idle,
    ]);
    suite.active = passing.skill;
    Object.assign(window.lesson, { skill: lessons.find(l => l.id === passing.skill).name, replays: [passing,bank] });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => byId("clipTarget").textContent === "Team pass", "Missing team pass guide");
    byId("clipContact").click();
    check(visible("clipPassPath") && byId("clipRelease").textContent.includes("Receiver") &&
      byId("clipMetric").textContent.includes("Release angle") && slider.value === "1" &&
      byId("executionSetup").textContent.includes("side wall"), "Pass replay lost the assigned receiver or mixed the two modes");
    const proto = CanvasRenderingContext2D.prototype, label = proto.fillText, line = proto.lineTo;
    const markers = [], route = [];
    proto.fillText = function(text,x,y,...args) {
      if (text==="Receiver") markers.push([x,y]);
      return label.call(this,text,x,y,...args);
    };
    proto.lineTo = function(x,y) {
      if (this.getLineDash().join() === "6,5") route.push([x,y]);
      return line.call(this,x,y);
    };
    try { byId("clipField").click(); byId("clipClose").click(); }
    finally { proto.fillText = label; proto.lineTo = line; }
    check(markers.length===2 && Math.abs(markers[0][0]-(320+2090*294/8192))<.01 &&
      markers[1][0]<640 && markers[1][0]>0 && route.length===12 &&
      Math.abs(route[5][0]-(320+900*294/8192))<.01, "Pass path or label used the wrong car, frames or camera");
    byId("clipRelease").click();
    check(slider.value==="7" && byId("clipFlight").textContent.includes("Receiver · 0.40 s"),
      "Receiver touch shortcut lost the time since release");
    byId("clipMiss").click();
    byId("clipSide").click();
    byId("clipRelease").click();
    check(byId("clipTarget").textContent === "Side-wall self-pass" && !visible("clipMate") &&
      byId("clipMetric").textContent.includes("Finish angle") && byId("clipFlight").textContent.includes("Norm again") &&
      slider.value==="7" && slider.max==="9", "The 1v1 rebound was labeled as a pass to a teammate");
    slider.value=slider.max;
    slider.dispatchEvent(new Event("input"));
    check(byId("clipFlight").textContent.includes("Projected") && byId("clipResult").textContent.includes("Advanced upfield"),
      "Bank follow-through confused the actual second touch and projected flight");
    layout();
    const stolen = { ...passing, passed: false, success: false, failed: ["completion"], size: 2,
      frames: passing.frames.slice(0,6).map((row,i) => [row[0],row[1],carAt(100,600,i===5),row[3],row[4],idle]) };
    window.lesson.replays = [stolen];
    window.fastRevision++;
    byId("refresh").click();
    await until(() => visible("clipLatest"), "New team pass did not become available");
    byId("clipLatest").click();
    byId("clipRelease").click();
    check(slider.value==="5" && byId("clipMetric").textContent.includes("opponent took the next touch") &&
      byId("clipRelease").textContent.includes("Opponent") && visible("clipMate"),
      "An intercepted pass inherited a solo bank, a projected shot or receiver credit");
    const passFailure = "Another car took the ball before the receiver had control.";
    window.lesson.replays = [{ ...passing, generation: 18, passed: false, success: false, failed: ["completion"], passFailure }];
    window.fastRevision++;
    byId("refresh").click();
    await until(() => byId("clipMetric").textContent === passFailure, "The receiver touch hid a loss of control");
    suite.active = "joint_pass";
    const joint = { ...passing, skill: suite.active, receiverSlot: 4,
      frames: passing.frames.map(row => [row[0], row[1], row[2], row[5], row[4], row[3], row[6], row[7]]) };
    Object.assign(window.lesson, { skill: lessons.find(l => l.id === joint.skill).name, replays: [joint] });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => byId("clipTarget").textContent === "Coordinated pass", "Missing coordinated pass clip");
    byId("clipRelease").click();
    check(slider.value === "7" && byId("clipFlight").textContent.includes("Receiver") &&
      byId("executionSetup").textContent.includes("both the passer"), "Wrong receiver in a three-car team");
    // Every difficulty reaches 98%, but the ground launch still misses the independent target.
    const wave = lessons.find(s => s.id === "wave_dash");
    suite.active = wave.id;
    const dash = { ...mechanic, total: 300, passed: 294, proficiency: proficiency(294), qualified: false,
      groups: { standard: [98,100], varied: [98,100], pressure: [98,100] },
      starts: { ground: [144,150], airborne: [150,150] } };
    Object.assign(window.lesson, { skill: wave.name, current: dash, exams: [dash], replays: [] });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => byId("executionSummary").textContent.includes("Ground starts"), "Missing wave dash starts");
    for (const id of ["executionSummary", "driveExamRows"]) {
      const text = byId(id).textContent;
      check(text.includes("Ground starts · 144 / 150 (96%) · 3 short") &&
        text.includes("Airborne starts · 150 / 150 (100%)"), "Mixed up wave dash starts in " + id);
    }
    layout();
    window.lesson.current = mechanic;
    // Regression for a perfect Speed development test followed by a failed
    // short sprint retest. The time budget and approach speed are independent.
    const speed = lessons.find(s => s.id === "speed");
    Object.assign(speed, { name: "Speed", metric: "Approach speed below the 2300 limit", units: "percent" });
    suite.active = speed.id;
    const short = { ...mechanic, name: "Foundation", level: 1, total: 300, passed: 281, qualified: false,
      groups: { standard: [92,100], varied: [93,100], pressure: [96,100] },
      proficiency: { ...proficiency(299), precision: 281 } };
    Object.assign(curriculum, { retention: [], graduation: [], description: speed.metric });
    Object.assign(window.lesson, { skill: speed.name, phase: "learning", exams: [],
      lastExam: { skill: speed.id, level: 7, generation: 20, overall: .98, direction: .98,
        accuracy: 1.6, radius: 2, tail: 1.95, exams: [mechanic,mechanic,mechanic],
        retention: [short], graduation: [] } });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => byId("graduationHeadline").textContent.includes("281/300"), "Lost failed Speed retest");
    check(visible("graduationReason") && byId("graduation").getBoundingClientRect().top <
      byId("driveProgress").getBoundingClientRect().top && byId("driveScore").textContent === "100%" &&
      byId("graduationSource").textContent.includes("Last exam · Speed · Gen 20") &&
      byId("examCount").textContent === "3 / 3 passed" && byId("retestCount").textContent === "0 / 6 passed" &&
      byId("graduationHeadline").textContent.includes("Level 1 retest · Short sprints") &&
      byId("graduationHeadline").textContent.includes("13 short of 294") &&
      byId("graduationReason").textContent.includes("1 incomplete") &&
      byId("graduationReason").textContent.includes("18 completed runs were below "+(2254).toLocaleString()+" uu/s") &&
      byId("graduationGroups").textContent.includes("6 short of 98") && !byId("graduationDetails").open,
      "Speed retest gap, physical threshold or generation is unclear");
    byId("graduationDetails").open = true;
    check(byId("retestRows").innerText.includes("Foundation") && byId("retestRows").innerText.includes("281 / 300"),
      "Retest not available under graduation tests");
    layout();
    const correction = curriculum.correction = {
      active: true, level: 1, name: short.name, misses: 2, startedGeneration: 20,
      practice: 24, focused: 12, target: 96, checks: 0, checking: false, trigger: short,
    };
    window.fastRevision++;
    byId("refresh").click();
    await until(() => visible("correction"), "Missing corrective training after two misses");
    check(byId("graduation").contains(byId("correction")) && byId("correctionTitle").textContent.includes("Short sprints") &&
      byId("aiTrainingState").textContent.includes("Corrective training · Speed · Level 1") &&
      byId("aiTrainingScope").textContent.includes("294 of 300") && byId("aiTrainingScope").textContent.includes("98 of 100") &&
      byId("correctionPractice").textContent.includes("2 consecutive retest misses · 50%") &&
      byId("correctionProgress").position === .125 && !visible("correctionCheck") &&
      !byId("driveNext").textContent.includes("Ready for new exams"), "Correction lost its reason, targets or practice split");
    Object.assign(correction, { practice: 192, focused: 96, checking: true });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => byId("aiTrainingState").textContent.includes("Readiness check"), "Readiness phase missing");
    check(byId("correctionNext").textContent.includes("300 fresh starts") && visible("lastExamNote") &&
      byId("graduationHeadline").textContent.includes("281/300"), "Readiness replaced graduation results");
    Object.assign(correction, { checking: false, practice: 0, focused: 0, checks: 1, checkedGeneration: 21,
      result: { ...short, passed: 297, groups: { standard: [100,100], varied: [97,100], pressure: [100,100] },
        proficiency: { ...proficiency(300), precision: 297 } } });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => visible("correctionCheck"), "Readiness score missing");
    check(byId("correctionProgress").position === 0 && byId("correctionHeadline").textContent.includes("Gen 21 · 297/300") &&
      byId("correctionHeadline").textContent.includes("Missed") && byId("correctionGroups").textContent.includes("1 short of 98") &&
      byId("correctionReason").textContent.includes("3 completed runs were below") &&
      byId("graduationSource").textContent.includes("Gen 20"), "Group miss hidden by overall rate or attributed to wrong exam");
    layout();
    Object.assign(correction, { active: false, checks: 2, practice: 192, focused: 96,
      result: { ...short, passed: 294, qualified: true, groups: { standard: [98,100], varied: [98,100], pressure: [98,100] },
        proficiency: { ...proficiency(300), precision: 294 } } });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => byId("aiTrainingState").textContent.includes("Readiness passed"), "Missing readiness pass");
    check(!visible("correctionProgress") && byId("correctionNext").textContent.includes("three fresh exams") &&
      byId("retestCount").textContent === "0 / 6 passed", "Readiness counted toward graduation");
    delete curriculum.correction;
    delete window.lesson.lastExam;
    Object.assign(window.lesson, { phase: "exam", exams: [mechanic,mechanic,mechanic] });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => byId("aiTrainingState").textContent.includes("Retesting level 1"), "Missing live retest phase");
    check(!visible("correction") && !byId("graduation").textContent.includes("281/300") && byId("graduationDetails").open &&
      !visible("graduationGroups") && byId("graduationHeadline").textContent.includes("Level 1 retest"),
      "A new exam counted old retests or closed the breakdown");
    curriculum.retention = records.map(row => ({ ...row, ...mechanic }));
    window.fastRevision++;
    byId("refresh").click();
    await until(() => byId("aiTrainingState").textContent.includes("Random graduation batch 1"),
      "First random batch reported as qualification");
    check(byId("retestCount").textContent === "6 / 6 passed" &&
      byId("graduationHeadline").textContent.includes("Random batch 1"), "Retest progress was lost");
    byId("graduationDetails").open = false;
    Object.assign(suite, { finished: true, active: lessons.at(-1).id, completed: lessons.map(row => row.id) });
    curriculum.graduation = [mechanic,mechanic,mechanic];
    Object.assign(window.lesson, { skill: lessons.at(-1).name, phase: "mastered", active: false,
      exams: [mechanic,mechanic,mechanic] });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => byId("aiTrainingState").textContent === "All skills mastered", "Missing final suite result");
    check(!visible("mechanicStage") && byId("aiStart").disabled && byId("aiStop").disabled && byId("driveMastery").textContent === "Mastered" &&
      byId("roadmapProgress").textContent.includes("84 of 84") && !list.querySelector("[aria-current]") &&
      byId("lessonGate").textContent.includes("graduation tests passed"), "Finished suite retained pending skills");
    layout();
    window.matchLesson = { phase: "idle", active: false };
    window.fastRevision++;
    byId("refresh").click();
    await until(() => visible("matchPanel"), "Missing Phase 2 training page");
    check(!visible("academy") && !visible("roadmap") && !visible("lessonPath") && !visible("studyTabs") &&
      !byId("aiStart").disabled && byId("aiStop").disabled && byId("matchTests").textContent.includes("Waiting") &&
      byId("matchTotals").textContent.includes("—"), "Initial match training state invented results or resumed another trainer");
    const scrimmages = { games: 12, wins: 6, draws: 3, losses: 3, goalsFor: 9, goalsAgainst: 5,
      touches: 14, shots: 5, saves: 4, decisions: 3700, decisionMs: 1.2, boostPickups: 70 };
    window.matchLesson = { phase: "evaluating", active: true, stage: 1, stageName: "First touches", mode: 1,
      stageGoal: "Take possession quickly and finish the play.", stageProgress: .3, stageUpdates: 4,
      generation: 5, approvedGeneration: 0, workers: 12, device: "NVIDIA GeForce RTX 5070 Ti", updatedAt: new Date().toISOString(),
      ladder: { mode: 1, tier: 2, tiers: 7, delayMs: 333, games: 35, fullGames: 7, windowSize: 24,
        window: { games: 4, wins: 1, draws: 1, losses: 2, goalsFor: 2, goalsAgainst: 4 } },
      executionBaseline: 2, optimizer: { executionSamples: 400, examples: 500, executionRms: .062, clippedFraction: .14 },
      training: { ...scrimmages, skills: { driving: 200, powerslide: 120 }, reward: .045,
        plannedDecisions: 1850, plansConsidered: 7400, executionDecisions: 2960,
        finishingStarts: 2, finishingShots: 3,
        kickoffShots: 2, retained: 7, giveaways: 2, completedPasses: 0, contestedTouches: 4,
        controlHz: 120, motorHz: 15, controlTicks: 28800, brakeRequests: 120, brakeTicks: 30,
        observations: { inputs: 805, decisions: 500, allPads: 500, playerHistory: 400, projected: 450, longestHistorySeconds: 12.5 } },
      totals: { games: 240, decisions: 100200 }, retention: { skill: "driving", checked: 5, passed: 4 },
      replays: { available: 1435, used: 640, archiveUsed: 500, ssl: 120, elite: 380, pro: 0 },
      benchmarks: ["Frozen G0", "Balanced", "Nexto"].map(opponent => ({ ...scrimmages, generation: 4, opponent, mode: 1,
        ...(opponent === "Nexto" && { kickoffShots: 1 }) })),
      streak: 1, nexto: true, pairedReference: { ...scrimmages, generation: 0, testedAt: 4, mode: 1 },
      history: [1, 2, 3, 4].map(generation => ({ ...scrimmages, stage: 1, generation, mode: 1, goalsFor: generation * 2 })) };
    window.fastRevision++;
    byId("refresh").click();
    await until(() => byId("aiTrainingState").textContent === "Benchmark in progress", "Match training activity missing");
    check(byId("aiStart").disabled && !byId("aiStop").disabled && byId("matchStageName").textContent === "First touches" &&
      byId("matchMode").textContent === "1v1" && byId("matchTotals").textContent.includes("Original baseline") &&
      byId("matchForm").textContent.includes("6 wins") && byId("matchTrend").querySelectorAll(".bars i").length === 2 &&
      byId("matchTrend").textContent.includes("G3") &&
      byId("matchTests").textContent.includes("Frozen G0") && byId("matchTests").textContent.includes("Nexto") &&
      byId("matchTests").textContent.includes("same Nexto starts") && byId("matchProgress").textContent.includes("1 of 2") &&
      byId("matchSkills").textContent.includes("120") && byId("matchRetention").textContent.includes("4 of 5") &&
      byId("matchReplays").textContent.includes("500"), "Match evidence missing");
    layout();
    // Chrome may return layout rects for content inside a closed disclosure.
    const shown = id => byId(id).checkVisibility();
    check(shown("matchPulse") && !shown("matchResults") && !shown("matchForm") &&
      !shown("matchPractice") && !shown("matchFreedom") && !shown("matchPlayGuide"),
      "Match dashboard opened diagnostics by default or invented learner scores");
    for (const id of ["matchStandardFold", "matchGamesFold", "matchStrategyFold", "matchSourcesFold"]) {
      byId(id).querySelector("summary").click();
    }
    check(shown("matchTests") && shown("matchForm") && shown("matchReplays"), "Match details did not open");
    const form = byId("matchForm");
    check(!form.textContent.includes("Attack practice starts") && !form.textContent.includes("Sustained attacks") &&
      !form.textContent.includes("Defenders beaten") && !form.textContent.includes("Shots after two setup touches"),
      "Older reports invented attacking outcomes");
    const ladder = byId("matchLadder"), choices = byId("matchChoices");
    check(visible("matchPractice") && ladder.textContent.includes("Tier 2 of 7") && ladder.textContent.includes("333 ms") &&
      ladder.textContent.includes("4 of 24 games") && ladder.textContent.includes("7 of 35 Nexto practice games") &&
      !byId("matchTests").textContent.includes("333 ms"), "Practice difficulty leaked into the benchmark");
    check(choices.textContent.includes("Weighed options50%") && choices.textContent.includes("Options per plan4") &&
      choices.textContent.includes("Fine control80%") && choices.textContent.includes("Outside clip range14%") &&
      choices.textContent.includes("Adjustment size0.062") && choices.textContent.includes("Fine control400"),
      "Match plans and fine controls mixed up recent batches and the latest update");
    check(form.textContent.includes("Open-play shots5") && form.textContent.includes("Kickoff shots2") &&
      form.textContent.includes("3 of 5 open-play shots") && form.textContent.includes("Kept possession7") && form.textContent.includes("Giveaways2") &&
      form.textContent.includes("Completed passes0") && form.textContent.includes("Contested touches4") &&
      byId("matchTests").textContent.includes("1 kickoff shot") && byId("matchTests").textContent.includes("Earlier shots"),
      "Open-play outcomes and legacy kickoff counts mixed together");
    byId("matchOptimizer").open = true;
    check(form.textContent.includes("120 Hz") && form.textContent.includes("15 Hz") &&
      form.textContent.includes("Motor inference") && form.textContent.includes("25% active") &&
      form.textContent.includes("Brake on for 30 of 120 ticks"), "Missing motor and partial braking measurements");
    check(form.textContent.includes("805 model inputs") && form.textContent.includes("12.5 s") &&
      form.textContent.includes("All 34 boost pads100%") && form.textContent.includes("Player tendencies80%") &&
      form.textContent.includes("Predicted ball path90%") && form.textContent.includes("450 of 500 decisions"),
      "Missing observation coverage or the wrong decision count");
    Object.assign(window.matchLesson.training, { brakeRequests: 0, brakeTicks: 0 });
    Object.assign(window.matchLesson.ladder, { tier: 7, delayMs: 0 });
    window.matchLesson.training.observations.playerHistory = 0;
    window.fastRevision++;
    byId("refresh").click();
    await until(() => form.textContent.includes("No requests"), "Missing zero braking state");
    check(form.textContent.includes("Player tendencies0%"), "Zero player history coverage did not refresh");
    check(byId("matchOptimizer").open && ladder.textContent.includes("Nexto plays at full strength") &&
      !ladder.textContent.includes("333 ms"), "Practice details or full-strength tier failed to refresh");
    check(!visible("matchRotationCheck") && !form.textContent.includes("Team rotations"), "1v1 invented rotation samples");
    const rotations = { rotationSamples: 5000, crowdedTicks: 350, doubleCommits: 60, extraChallengers: 69,
      supportDecisions: 2200, yields: 42 };
    const rotationTest = { ...scrimmages, ...rotations, generation: 64, mode: 3 };
    Object.assign(window.matchLesson.training, rotations, { observations: { ...window.matchLesson.training.observations, inputs: 821 } });
    Object.assign(window.matchLesson, { stage: 6, mode: 3, generation: 65, rotationBaseline: 33,
      benchmarks: [{ ...rotationTest, opponent: "Frozen G0", generation: 32 },
        { ...rotationTest, opponent: "Frozen G0" },
        { ...rotationTest, opponent: "Patient", rotationSamples: 3000, crowdedTicks: 250, doubleCommits: 25, extraChallengers: 25 },
        { ...rotationTest, opponent: "Confirm G0" }, { ...rotationTest, opponent: "Nexto" }] });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => visible("matchRotationCheck"), "3v3 stage check missing");
    const rotationCheck = byId("matchRotationCheck");
    check(rotationCheck.textContent.includes("1.06% · Above 1% limit") && rotationCheck.textContent.includes("7.5%") &&
      rotationCheck.textContent.includes("G64 · 24 tests"), "Rotation rate mixed generations, averaged percentages or included the wrong opponents");
    check(form.textContent.includes("Double commits1.2%") && form.textContent.includes("Two or more nearby7%") &&
      form.textContent.includes("Extra challengers69") && form.textContent.includes("Gave way42") &&
      form.textContent.includes("Only extra challengers") && form.textContent.includes("821 model inputs") &&
      byId("matchTests").textContent.includes("Open play · Double commits 1.2%"), "Missing team rotation evidence");
    layout();
    Object.assign(window.matchLesson.benchmarks[2], { doubleCommits: 20, extraChallengers: 20 });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => rotationCheck.textContent.includes("1% · Within 1% limit"), "Exactly 1% failed the rotation check");
    window.matchLesson.benchmarks[2].rotationSamples = 2999;
    window.fastRevision++;
    byId("refresh").click();
    await until(() => rotationCheck.textContent.includes(">1% · Above 1% limit"), "Rounding hid a missed rotation limit");
    window.matchLesson.benchmarks.push({ ...rotationTest, opponent: "Frozen G0", generation: 65 });
    window.matchLesson.training = { ...scrimmages };
    delete window.matchLesson.ladder;
    delete window.matchLesson.optimizer;
    window.fastRevision++;
    byId("refresh").click();
    await until(() => !form.textContent.includes("Partial braking"), "Legacy match invented braking data");
    check(!form.textContent.includes("120 Hz"), "Legacy match retained a stale control rate");
    check(!form.textContent.includes("What Norm could see"), "Legacy match retained stale observation coverage");
    check(!visible("matchRotationCheck") && !form.textContent.includes("Team rotations"), "Incomplete tests inherited a stale rotation rate");
    check(!visible("matchPractice") && !form.textContent.includes("Open-play shots"), "Legacy match invented plans or new shot scoring");
    byId("academyView").click();
    check(!visible("matchPanel") && !visible("matchPlay") && visible("roadmap") && visible("academy") && byId("roadmapProgress").textContent.includes("84 of 84") &&
      byId("aiStop").textContent === "Stop match training" && !byId("aiStop").disabled, "Academy archive changed the active trainer");
    const priorMatch = window.matchLesson;
    window.matchLesson = { ...priorMatch, phase: "paused", stage: 7, active: false };
    window.competitiveLesson = {
      phase:"learning", running:true, enabled:true, league:true, updatedAt:new Date().toISOString(),
      parentGeneration:123, updates:44, championUpdate:0, fields:120,
    };
    window.fastRevision++;
    byId("refresh").click();
    await until(()=>visible("competitiveView")&&byId("competitiveView").textContent.includes("Live"),
      "Active league missing from archive");
    byId("competitiveView").click();
    check(!visible("aiControls")&&!visible("matchPanel")&&!visible("academy")&&visible("leagueReport")&&
      !byId("competitiveStop").disabled&&byId("competitiveStart").disabled,"Training panels overlap");
    const originalFetch = window.fetch, originalEndpoint = window.endpoint, competitiveCalls = [];
    window.endpoint = { port: 44444, token: "aa111111-2222-4333-8444-555555555555" };
    window.fetch = async (url, options) => {
      competitiveCalls.push({url, options});
      const resume = url.endsWith("/start");
      window.competitiveLesson = { ...window.competitiveLesson, gpuPractice:undefined,
        running:resume, phase:resume?"learning":"paused" };
      window.fastRevision++;
      return { ok:true, json:()=>({ state:resume?"running":"stopping" }) };
    };
    byId("competitiveStop").click();
    await until(() => !byId("competitiveStart").disabled && byId("competitiveStop").disabled &&
      byId("competitiveStart").textContent.includes("Resume league"), "Paused league did not save");
    byId("competitiveStart").click();
    await until(() => byId("competitiveStart").disabled && !byId("competitiveStop").disabled,
      "Competitive start did not refresh with automatic updates off");
    check(competitiveCalls.length === 2 && competitiveCalls.every(({url,options},i)=>
      url === "http://127.0.0.1:44444/competitive/" + (i ? "start" : "stop") &&
      options.method === "POST" && options.headers["X-Norm-Token"] === window.endpoint.token &&
      options.redirect === "error" && !options.body), "Wrong competitive control route or capability");
    window.fetch = originalFetch;
    window.endpoint = originalEndpoint;
    const vs={games:10,wins:3,draws:2,losses:5,goalsFor:18,goalsAgainst:23,touchesFor:32,touchesAgainst:52,overtimes:2};
    const group={self:{games:20,draws:0,goals:58,touches:80,overtimes:1},champion:vs,nexto:vs,history:vs};
    const pairings={headToHead:vs,candidateNexto:vs,championNexto:vs};
    const exam={...pairings,candidateUpdate:52,championUpdate:0,promote:null,completed:30,total:72,
      handoff:{decisions:64,midpoints:31,maxAnalogError:.000004,buttonDifferences:0,directSpawns:2,contested:12,attempts:22}};
    const prior={...exam,candidateUpdate:21,completed:72,promote:false,reason:"Champion retained. A mode regressed."};
    window.competitiveLesson={
      league:true, enabled:true, running:true, phase:"learning", updates:68, championUpdate:0, promotions:0,
      fields:120, mode:2, fieldSeconds:9000, fieldSecondsPerSecond:124.1, decisions:1246, moveUpdates:54,
      parentGeneration:123, updatedAt:new Date().toISOString(), modes:{1:group,2:group,3:group},
      lastExam:prior, exam, examHistory:[prior],
    };
    window.fastRevision++;
    byId("refresh").click();
    await until(()=>visible("leagueReport")&&byId("leagueMetrics").textContent.includes("68")&&
      byId("leagueCheckStatus").textContent.includes("52"),"League report missing learner or frozen check");
    check(!byId("competitiveReport")&&byId("matchPageTitle").textContent==="Autonomous League"&&
      byId("leagueMetrics").textContent.includes("150")&&byId("leagueMetrics").textContent.includes("simulated min/s")&&
      byId("leagueBreakdown").children.length===3&&
      byId("leagueHistory").children.length===1&&byId("leagueHistory").textContent.includes("regressed")&&
      byId("leagueCheck").textContent.includes("Candidate vs Nexto")&&
      byId("leagueCheck").textContent.includes("all eight controls on 64 replay decisions")&&
      byId("leagueCheck").textContent.includes("2 of 5 spawns")&&
      byId("leagueCheck").textContent.includes("30 / 72")&&!byId("leagueCheck").textContent.includes("Active time"),
      "Wrong opponent, totals, decision, timing or check");
    layout();
    byId("leagueModes").children[3].click();
    check(byId("leagueBreakdown").children.length===1&&byId("leagueBreakdown").textContent.includes("3v3")&&
      byId("leagueBreakdown").textContent.includes("32–52"),"League filter lost touch results");
    check(!visible("leagueSignals")&&!visible("leagueRules")&&!visible("leagueLearning"), "Old snapshots invented adaptive practice data");
    check(!visible("leagueStrength")&&!visible("leagueSparring")&&!visible("leaguePromotionRules")&&!visible("leagueMemory"),
      "Legacy results invented strength or confirmation details");
    const point=(update,champion,wins)=>{
      const score=n=>({games:8*n,wins:wins*n,draws:2*n,losses:(6-wins)*n,goalsFor:9*n,goalsAgainst:8*n});
      return {candidateUpdate:update,championUpdate:champion,promote:update===11,
        headToHead:score(3),modes:{1:score(1),2:score(1),3:score(1)}};
    };
    const inspected=point(21,11,2);
    inspected.modes[1].goalsFor=7;
    inspected.modes[3].goalsFor=11;
    Object.assign(window.competitiveLesson,{championUpdate:11,historyUpdate:21,
      drivingSince:21,driveTrials:1617,steeringSince:33,routeExamples:35,routeTests:235,turnExamples:1024,
      fundamentals:[11,21,33].map(update=>({update,
        left:{hits:update===11?12:4,total:60},right:{hits:25,total:60},recovery:{hits:1,total:18},
        positioning:{hits:12,total:24},defense:{hits:5,total:24}})),
      strengthHistory:[point(11,0,6),inspected,point(33,11,4)],sparring:{
        recent:8,retained:2,distinct:9,selected:"specialist",capacity:6,updates:[21,33]},
      skillRecords:{1:{control:{update:10,value:62.8,games:8}},2:{},3:{
        defense:{update:21,value:5.25,games:8},kickoffs:{update:33,value:50,games:8}}},
      practiceProfiles:{
        1:{waves:5,firstUpdate:41,lastUpdate:54,previousWaves:0,previousFirstUpdate:null,previousLastUpdate:null,
          skills:{challenge:{hits:1,attempts:1,previousHits:0,previousAttempts:0}}},
        3:{waves:64,firstUpdate:41,lastUpdate:64,previousWaves:64,previousFirstUpdate:11,previousLastUpdate:40,
          skills:{defense:{hits:21,attempts:30,previousHits:15,previousAttempts:30},
            kickoff:{hits:0,attempts:0,previousHits:1,previousAttempts:2},
            aerial:{hits:29,attempts:29,previousHits:15,previousAttempts:31}}}},
      playMemory:{since:12,modes:{3:{
        shot:{kept:2,fromUpdate:35,offers:101,uses:24,successes:9,failures:6,retired:1},
        save:{kept:0,fromUpdate:null,offers:15,uses:5,successes:0,failures:5,retired:1}}}},
      lastExam:{...prior,activeSeconds:204.5},examHistory:[{...prior,activeSeconds:204.5}],
      exam:{...exam,phase:"confirmation",total:144,completed:89,championUpdate:11,activeSeconds:391.9,
        initial:point(52,11,4),headToHead:{...vs,games:30,wins:18,draws:6,losses:6,goalsFor:39,goalsAgainst:24},
        modes:Object.fromEntries([1,2,3].map(m=>[m,{...pairings,headToHead:{...vs,wins:6,losses:2,goalsFor:13,goalsAgainst:8}}]))}});
    Object.assign(window.competitiveLesson,{precision:true,fineDecisions:567,exploration:.32,anchorWeight:.002,
      explorationReason:"Exploring more approaches.",memory:{sequences:12,capacity:128,accepted:129,
        byKind:{shot:2,save:3,aerial:2,recovery:4,challenge:1}}});
    const allocation = { self:40, champion:30, nexto:25, history:5 };
    const leagueObserved = { ticks:18000, possessionTicks:10, opposingPossessionTicks:90,
      touches:8, opposingTouches:12, challenges:8, challengeWins:4, kickoffs:10, kickoffWins:3,
      shots:5, conversions:2, threats:2, interventions:2, boostTicks:100, usefulBoostTicks:15,
      recoveries:4, quickRecoveries:3, aerials:0, aerialHits:0, goalsFor:3, goalsAgainst:4 };
    const stable = { actual:allocation, target:allocation, cycles:2, required:3, reason:"Gathering evidence.",
      changes:[], sampleComplete:false, sample:{self:leagueObserved,champion:leagueObserved,nexto:leagueObserved,history:null} };
    const moving = { ...stable, cycles:0, actual:{ ...allocation, champion:32.5, nexto:22.5 },
      target:{ ...allocation, champion:35, nexto:20 }, reason:"Giving Norm more contests.",
      changes:[{update:45,from:"nexto",to:"champion",reason:"Gained little possession against Nexto."}] };
    window.competitiveLesson.allocation = {1:stable,2:stable,3:moving};
    window.fastRevision++;
    byId("refresh").click();
    await until(()=>visible("leagueSignals")&&byId("leagueChanges")?.textContent.includes("Update 45"),
      "Allocation changes and practice measurements missing");
    check(visible("leagueStrength")&&visible("leaguePromotionRules")&&
      byId("leaguePromotionRules").textContent.includes("Only games against the champion decide promotion")&&
      byId("leagueCheckHelp").textContent.includes("Confirmation round")&&
      byId("leagueCheck").textContent.includes("Active time 6m 31s")&&
      byId("leagueHistory").textContent.includes("Active time 3m 24s")&&
      byId("leagueCheck").textContent.includes("17 / 72 extra games")&&
      byId("leagueCheck").textContent.includes("Confirmation · 2 / 16 games · 2–0–0 W–D–L · +4")&&
      byId("leagueCheck").textContent.includes("Both rounds · 3v3")&&
      byId("leagueSparring").textContent.includes("2 / 6 protected")&&
      byId("leagueScore").textContent.includes("3v3 vs champion 11")&&
      byId("leagueScore").textContent.includes("62.5%")&&
      byId("leagueTrends").textContent.includes("+25 pp")&&
      byId("leaguePlot").querySelectorAll("circle").length===2,
      "Wrong direct strength, sparring pool or confirmation round");
    byId("leagueLedger").open=true;
    check(!byId("leagueFundamentals").hidden&&byId("leagueDriveSummary").textContent.includes("Left 4 / 60")&&
      byId("leagueDriveTable").textContent.includes("21 · Baseline")&&
      byId("leagueDriveTable").textContent.includes("11 · Champion")&&
      byId("leagueDriveTable").textContent.includes("33 · Before steering practice")&&
      byId("leagueTurnPractice").textContent.includes("35 useful alternatives from 235")&&
      byId("leagueDriveTable").textContent.includes("(5/24)")&&
      byId("leagueLearning").textContent.includes("Driving trials"),"Missing mirrored driving results");
    byId("leagueSkillRecords").open=true;
    byId("leagueMemory").open=true;
    const matchResult=byId("leagueGenerationResult"),driveChecks=byId("leagueGenerationChecks");
    check(visible("leagueGeneration")&&matchResult.textContent.includes("Update 33 vs champion 11"),
      "Inspector failed to default to the latest completed check");
    change("leagueGenerationSelect","11");
    check(matchResult.textContent.includes("Update 11 vs champion 0")&&matchResult.textContent.includes("Promoted")&&
      byId("leagueGenerationNote").textContent.includes("No checks on file for champion 0")&&
      driveChecks.querySelectorAll("tbody tr").length===1,"Inspector assumed an absent champion baseline");
    change("leagueGenerationSelect","21");
    check(matchResult.textContent.includes("Update 21 vs champion 11 · First round 3v3 · 2–2–4 W–D–L · Goals 11–8")&&
      matchResult.textContent.includes("Champion retained")&&byId("leagueGenerationNote").textContent.includes("Separate driving checks")&&
      driveChecks.textContent.includes("Update 214 / 56")&&driveChecks.textContent.includes("Champion 1112 / 48"),
      "Inspector mixed first-round results with the wrong generation, mode or driving check");
    const profile=byId("leagueProfileTable"),plays=byId("leaguePlayTable");
    check(visible("leaguePlayMemory")&&!visible("leagueMemoryMode")&&
      byId("leagueMemorySummary").textContent.includes("3v3 · 2 examples kept")&&
      byId("leaguePlayWindow").textContent.includes("Since update 12")&&
      byId("leaguePlayMemory").textContent.includes("a missed challenge or an own goal")&&
      byId("leaguePlayMemory").textContent.includes("three failures without a success in between")&&
      plays.textContent.includes("ShotUpdate 35")&&!plays.textContent.includes("SaveUpdate")&&
      Array.from(plays.querySelectorAll("tr:last-child td"),cell=>cell.textContent).join(",")==="2,101,24,9,6,9,1",
      "Play memory omitted retired plays, counted unclear uses as failures or showed the wrong source");
    check(byId("leagueProfileTitle").textContent.includes("3v3 practice vs champion 11")&&
      byId("leagueProfileWindow").textContent.includes("updates 41–64. Earlier 64 · updates 11–40")&&
      profile.textContent.includes("+20 pp")&&profile.textContent.includes("21 / 30")&&profile.textContent.includes("9 other")&&
      profile.textContent.includes("Few samples")&&!/NaN|100%/.test(profile.textContent)&&
      Array.from(profile.querySelectorAll("tbody td:last-child"),cell=>cell.textContent).join(",")==="+20 pp,—,—",
      "Champion practice compared sparse or empty windows");
    check(byId("leagueSkillSummary").textContent.includes("2 / 6")&&
      byId("leagueSkillTable").textContent.includes("5.25Update 21")&&
      byId("leagueSkillTable").textContent.includes("50%Update 33")&&
      byId("leagueSparring").textContent.includes("holds a skill record"),
      "Wrong skill record count, winning candidate, percentage or per-five-minute rate");
    change("leagueBaseline","0");
    check(byId("leaguePlot").querySelectorAll("circle").length===1&&
      byId("leagueScoreTable").textContent.includes("6–2–0")&&
      byId("leagueComparison").textContent.includes("One completed check"),
      "Compared across champions or lost initial game counts");
    layout();
    const details = byId("leagueBreakdown"), signals = byId("leagueSignalTable");
    const learning = byId("leagueLearning");
    check(visible("leagueLearning")&&["30 Hz","567 extra decisions","0.32×","0.002","Exploring more approaches.",
      "12 / 128","129 accepted","Aerials 2","Recoveries 4","Challenges 1"].every(text=>learning.textContent.includes(text)),
      "League precision, exploration or memory missing");
    check(learning.textContent.includes("The champion penalty limits")&&!learning.textContent.includes("Match rewards"),
      "Legacy report claimed to use the new rewards");
    check(visible("leagueRules")&&details.textContent.includes("Nexto → Champion")&&details.textContent.includes("57.1%")&&
      details.textContent.includes("Giving Norm more contests.")&&details.textContent.includes("32.5%")&&
      details.textContent.includes("35%")&&byId("leagueSampleStatus").textContent.includes("in progress"),
      "Field turnover, decision share or reason missing");
    check(signals.querySelector("tbody tr:nth-child(2) td").textContent==="—"&&
      signals.querySelector("tbody tr:nth-child(2) td:nth-of-type(2)").textContent.includes("10%")&&
      signals.textContent.includes("2 / 5")&&signals.textContent.includes("15 / 100")&&
      signals.textContent.includes("3 / 4")&&!signals.textContent.includes("NaN")&&
      [...signals.querySelectorAll("tbody tr:nth-child(10) td")].every(cell=>cell.textContent==="—"),
      "Unsupported self comparisons or empty practice rates visible");
    byId("leagueDefinitionsPanel").open=true;
    layout();
    moving.sampleComplete=true;
    window.fastRevision++;
    byId("refresh").click();
    await until(()=>byId("leagueSampleStatus").textContent.includes("completed"), "Completed interval did not replace the partial one");
    check(byId("leagueDefinitionsPanel").open&&byId("leagueMemory").open,"Automatic refresh hid practice details");
    check(byId("leagueLedger").open&&byId("leagueBaseline").value==="0",
      "Automatic refresh reset the historical champion comparison");
    change("leagueBaseline","");
    byId("leagueLedger").open=false;
    byId("leagueModes").children[0].click();
    check(visible("leagueMemoryMode")&&byId("leagueMemoryMode").value==="1"&&!visible("leaguePlayMemory")&&
      byId("leagueGenerationSelect").value==="21"&&matchResult.textContent.includes("First round 1v1 · 2–2–4 W–D–L · Goals 7–8")&&
      byId("leagueProfileWindow").textContent.includes("5 / 64 batches")&&!profile.textContent.includes("Earlier"),
      "Partial practice invented earlier results or inherited another mode’s plays");
    change("leagueMemoryMode","3");
    check(visible("leaguePlayMemory")&&profile.textContent.includes("+20 pp"),"Play memory selector ignored");
    check(byId("leagueSkillRecords").open&&byId("leagueSkillSummary").textContent.includes("3 / 18")&&
      byId("leagueSkillTable").textContent.includes("62.8%Update 10")&&
      byId("leagueSkillTable").querySelectorAll("tbody td").length===18,
      "Skill table lost other modes or collapsed during refresh");
    check(byId("leagueScoreTable").textContent.includes("12–6–6")&&
      byId("leagueCheck").textContent.includes("Confirmation · 6 / 48 games · 6–0–0 W–D–L · +12")&&
      byId("leagueScore").textContent.includes("All modes vs champion 11"),
      "All-mode scores did not reset after a per-mode view");
    check(details.children.length===3&&!visible("leagueSignals")&&
      details.children[0].textContent.includes("2 / 3 intervals")&&
      details.children[2].textContent.includes("32.5% → 35%"),"Field target or review progress lost in summary");
    layout();
    byId("leagueModes").children[1].click();
    check(!visible("leagueMemoryMode")&&!visible("leaguePlayMemory")&&visible("leaguePracticeProfile")&&
      byId("leagueProfileTitle").textContent.includes("1v1"),"Memory selector overrode the selected league mode");
    check(byId("leagueSignalTitle").textContent.includes("1v1")&&!byId("leagueChanges")&&
      details.textContent.includes("Gathering evidence."),"Stale changes from the previous mode");
    byId("leagueModes").children[3].click();
    byId("leagueDefinitionsPanel").open=false;
    window.competitiveLesson.strengthHistory.push(point(45,11,1));
    Object.assign(window.competitiveLesson,{updates:160,outcomeSince:47});
    window.fastRevision++;
    byId("refresh").click();
    await until(()=>learning.textContent.includes("Steering warmup · 127 / 128 updates"),
      "Steering warmup ended too early");
    check(byId("leagueGenerationSelect").value==="21","A new result reset the chosen generation");
    change("leagueGenerationSelect","45");
    check(!visible("leagueGenerationChecks")&&!driveChecks.textContent&&
      byId("leagueGenerationNote").textContent.includes("No separate driving checks on file for update 45"),
      "Inspector reused driving results from the previous selection");
    check(learning.textContent.includes("Since update 47")&&!learning.textContent.includes("Champion penaltyOff")&&
      !learning.textContent.includes("Bonuses awarded")&&!learning.textContent.includes("Learning rate"),
      "Warmup lost its reward start or champion penalty");
    Object.assign(window.competitiveLesson,{updates:161,anchorWeight:0,impactCredits:123,entryCredits:37,
      speedCredits:0,learningRate:.0000075,explorationReason:"Reduced the learning rate after weaker practice results."});
    window.fastRevision++;
    byId("refresh").click();
    await until(()=>learning.textContent.includes("Steering warmup complete"),"Steering warmup did not finish");
    check(["Champion penaltyOff","Teammates share","Goal +4.5","Conceded −5","Win +2","Loss −2",
      "uncontested possession −0.18","shot danger alone earns no points","best touch per play","toward their goal or away from ours",
      "+0.06 on the ground","+0.09 with height and airtime","+0.02 once","first useful touch","within 1 second",
      "more than 1.5 seconds away","Touch improvements 123 · Boost on entry 37 · Speed 0","Learning rate0.0000075",
      "Reduced the learning rate","Car speed before contact","touch quality","up to +0.03 once per play","Within 2 seconds",
      "six decisions","touch cancels pending credit"].every(text=>learning.textContent.includes(text))&&
      !learning.textContent.includes("temporary signal")&&!learning.textContent.includes("matching the champion")&&
      !learning.textContent.includes("The champion penalty limits")&&
      byId("leagueTurnPractice").textContent.includes("35 useful alternatives from 235")&&
      byId("leagueTurnPractice").textContent.includes("These totals are historical."),
      "Full matches still show steering lessons or the wrong team rewards");
    const rewards=byId("leagueRewards");
    check(!visible("leagueRewards"),"Legacy snapshots invented new reward categories");
    const rewardKeys=["team","touch","boost","speed","demo","pickup","movement","mechanic","wrongSide",
      "rotation","spacing","challenge","fifty","possession","save","ownGoal","bonus"];
    const totals=Object.fromEntries(rewardKeys.map(k=>[k,{earned:0,cost:0}]));
    totals.team={earned:2418,cost:2975.18};
    totals.rotation={earned:.015,cost:.024};
    Object.assign(window.competitiveLesson,{rewardsSince:160,rewardTotals:totals});
    window.fastRevision++;
    byId("refresh").click();
    await until(()=>visible("leagueRewards"),"No league reward breakdown");
    check(!rewards.open&&!learning.textContent.includes("Goal +4.5")&&
      learning.textContent.includes("Since update 160")&&learning.textContent.includes("Goal +6"),
      "Old payout amounts or start update in expanded league");
    rewards.open=true;
    const rows=()=>Array.from(byId("leagueRewardTable").querySelectorAll('th[scope="row"]'));
    check(rows().length===17&&!rewards.textContent.includes("Offense")&&!rewards.textContent.includes("A fast retreat")&&
      ["Sustained control","+0.30","−0.60","−0.0075","+0.003","1.10×",
      "Supersonic dodge","Ready support","50/50","Musty"].every(s=>rewards.textContent.includes(s)),
      "Reward categories or amounts missing");
    const cells=name=>Array.from(rows().find(r=>r.firstChild.textContent===name).parentNode.cells).slice(1)
      .map(c=>c.textContent).join("/");
    check(cells("Rotation")==="0.015/0.024"&&cells("Save")==="0/0","Signed costs or zero amounts lost");
    layout();
    const scroller=rewards.querySelector(".leagueTable");
    scroller.scrollTop=52;
    totals.rotation.cost=.048;
    window.fastRevision++;
    byId("refresh").click();
    await until(()=>cells("Rotation")==="0.015/0.048","Reward totals did not refresh");
    check(rewards.open&&scroller.scrollTop===52,"Reward table closed or lost its scroll during refresh");
    window.competitiveLesson.offenseSince=161;
    window.fastRevision++;
    byId("refresh").click();
    await until(()=>rows().length===25,"Offense rows missing after upgrade");
    check(rewards.open&&rewards.textContent.includes("Since update 160")&&
      rewards.textContent.includes("Offense since update 161")&&!rewards.textContent.includes("Shot danger alone")&&
      rewards.textContent.includes("Waiting for offense totals")&&cells("Rotation")==="0.015/0.048"&&cells("Shot on target")==="—/—",
      "Offense inherited earlier totals or lost the original baseline");
    const offense={shot:.15,forcedSave:.05,beat:.1,pass:.08,assist:.32,rebound:.06,pressure:.00133,chance:0};
    for(const [key,earned] of Object.entries(offense))totals[key]={earned,cost:0};
    scroller.scrollTop=180;
    window.fastRevision++;
    byId("refresh").click();
    await until(()=>cells("Forced save")==="0.05/0","Offense totals did not refresh");
    check(cells("Shot on target")==="0.15/0"&&cells("Defender beaten")==="0.1/0"&&
      cells("Completed pass")==="0.08/0"&&cells("Assist")==="0.32/0"&&cells("Offensive rebound")==="0.06/0"&&
      cells("Attacking pressure")==="0.00133/0"&&cells("Chance creation")==="0/0"&&
      ["+0.20 total","+0.40 total","+0.02 per second","four seconds","share this limit","A fast retreat"].every(s=>rewards.textContent.includes(s))&&
      !rewards.textContent.includes("Waiting for offense totals")&&
      scroller.scrollTop===180&&rewards.open,"Offense rewards, limits or scroll position lost");
    layout();
    Object.assign(window.competitiveLesson,{updates:162,netIdleSince:162});
    window.fastRevision++;
    byId("refresh").click();
    await until(()=>rows().length===26,"Net idle penalty missing after upgrade");
    check(cells("Idle in net")==="—/—"&&cells("Assist")==="0.32/0"&&cells("Rotation")==="0.015/0.048"&&
      ["Idle in net since update 162","Waiting for idle penalties","either net","facing away from the field",
      "−0.015 per second","three seconds on the ground","60 units","75 units per second","get bumped",
      "challenge from behind the ball","25%","50%","−0.0075","0.4-second","back quarter","A fast retreat"]
        .every(s=>rewards.textContent.includes(s)),"Missing positioning rules or mixed reward periods");
    totals.netIdle={earned:0,cost:.015};
    window.competitiveLesson.netIdleWindow={waves:4,ticks:15,decisions:1500,hz:15};
    scroller.scrollTop=205;
    window.fastRevision++;
    byId("refresh").click();
    await until(()=>cells("Idle in net")==="0/0.015","Idle penalty did not refresh");
    check(rewards.textContent.includes("Pushing against the wall still counts")&&
      rewards.textContent.includes("last 4 practice batches")&&rewards.textContent.includes("under the idle penalty"),
      "Missing the recent idle rate or the wall contact rule");
    check(rows().length===26&&!rewards.textContent.includes("Waiting for idle penalties")&&
      scroller.scrollTop===205&&rewards.open,"Idle refresh duplicated rows or lost the open table");
    layout();
    check(!visible("leagueTransfer")&&!learning.textContent.includes("Optimization passes"),
      "Legacy reports invented button choices or optimization passes");
    const controls={waves:4,commands:100,sampledJump:6,directJump:2,jumpAgreement:96,
      sampledBoost:25,directBoost:21,boostAgreement:90,sampledSlide:3,directSlide:1,slideAgreement:98,
      opportunities:12,sampledLaunch:4,directLaunch:0,launchAgreement:8};
    Object.assign(window.competitiveLesson,{waves:180,duelFocusSince:165,passSince:152,maxPasses:2,
      hostMemory:{privateMiB:6144,limitMiB:16384,freeMiB:28672,commitFreeMiB:24576},
      optimizationPasses:17,lastPasses:2,transfer:{1:{...controls,waves:8,opportunities:0,sampledLaunch:0,
        launchAgreement:0},3:controls},boostSince:162,boostUsage:{3:{waves:4,decisions:100,
      empty:67,burns:31,dryRequests:9,dryCommands:30,cappedBurns:1,capped:10,pickups:6,dryFollowed:4,dryBurned:3}}});
    totals.boostWaste={earned:0,cost:.002};
    window.fastRevision++;
    byId("refresh").click();
    await until(()=>rows().length===27,"Boost usage missing after upgrade");
    check(cells("Wasted boost")==="0/0.002"&&rewards.textContent.includes("Boost waste since update 162"),
      "Lost boost waste costs or baseline");
    byId("leagueBoost").open=true;
    check(["67%","30%","31%","75%"].every(s=>byId("leagueBoostTable").textContent.includes(s)),
      "Boost use table mixed actual burn and requests");
    const transfer=byId("leagueTransfer"),table=byId("leagueTransferTable");
    check(["Trainer private memory","6 / 16 GiB","28 GiB RAM available","24 GiB Windows commit available",
      "GPU VRAM is separate"].every(s=>learning.textContent.includes(s)),"Trainer memory limit missing");
    check(visible("leagueTransfer")&&!transfer.open&&["1v1 every other batch","15 batches","2 / 2 last batch",
      "17 passes accepted since update 152","same batch of play","less input variation"].every(s=>learning.textContent.includes(s)),
      "Missing practice priority, optimizer passes or control comparison");
    transfer.open=true;
    const buttons=()=>[...table.querySelectorAll("tbody tr")].map(tr=>[...tr.cells].map(cell=>
      (cell.querySelector("span")??cell).firstChild.textContent));
    check(buttons().length===4&&buttons()[0].slice(1).join("/")==="100/6/2/96"&&
      buttons()[1][0]==="3v3 · Launch"&&table.textContent.includes("33.3%")&&
      buttons()[2][0].includes("Boost")&&buttons()[3][0].includes("Powerslide")&&
      byId("leagueTransferWindow").textContent.includes("4 / 64 batches")&&
      transfer.textContent.includes("exact same inputs"),"Wrong button counts or launch denominator");
    byId("leagueModes").children[0].click();
    check(buttons().length===8&&buttons()[1][0]==="1v1 · Launch"&&buttons()[1][1]==="0"&&
      buttons()[1].slice(2).every(s=>s==="—"),"No launch chances turned into a rate");
    byId("leagueModes").children[2].click();
    check(!visible("leagueTransfer")&&!table.textContent,"Mode without controls kept stale results");
    byId("leagueModes").children[3].click();
    layout();
    window.competitiveLesson.lastPasses=0;
    window.competitiveLesson.hostMemory.commitFreeMiB=null;
    delete window.competitiveLesson.boostSince;
    delete window.competitiveLesson.boostUsage;
    delete window.competitiveLesson.netIdleSince;
    window.fastRevision++;
    byId("refresh").click();
    await until(()=>rows().length===25&&!rewards.textContent.includes("Idle in net")&&
      !rewards.textContent.includes("challenge from behind the ball"),"Older report kept the new positioning rules");
    check(transfer.open&&learning.textContent.includes("0 / 2 last batch"),
      "Refresh closed the control comparison or hid a rejected batch");
    check(learning.textContent.includes("6 / 16 GiB")&&!learning.textContent.includes("Windows commit"),
      "Missing commit measurement retained a stale value");
    delete window.competitiveLesson.hostMemory;
    delete window.competitiveLesson.transfer;
    delete window.competitiveLesson.offenseSince;
    window.fastRevision++;
    byId("refresh").click();
    await until(()=>rows().length===17&&!rewards.textContent.includes("Offense"),"Older report kept stale offense rows");
    check(!learning.textContent.includes("Trainer private memory"),"Older report kept a stale memory limit");
    rewards.open=false;
    layout();
    const study=window.competitiveLesson.replayStudy={since:151,epoch:1,index:20,total:300000,trained:15,
      validation:2,skipped:1,duplicates:2,frames:65000,examples:158000,passes:30,batches:60,replayPct:100,
      filesPerSecond:12.5,examplesPerSecond:387000,resumeReplayPct:75,
      bySource:{pro:5,ssl:8,elite:2},byMode:{1:7,2:3,3:5},heldOut:null,baseline:null};
    window.fastRevision++;
    byId("refresh").click();
    const library=byId("leagueReplay");
    await until(()=>visible("leagueReplay")&&library.textContent.includes("Waiting for enough"),"Missing replay study");
    check(!library.textContent.includes("Reading the play"),"Invented play study data for an older trainer");
    check(!visible("leaguePracticeData")&&!visible("leagueLearning")&&visible("leagueStrength")&&visible("leagueCheck")&&
      byId("competitiveState").textContent.includes("Learning from replays")&&
      byId("leagueMeta").textContent.includes("158,000 player examples")&&
      byId("leagueMeta").textContent.includes("387,000 player examples/s")&&
      byId("leagueMeta").textContent.includes("6 h 40 min left")&&
      library.textContent.includes("75% replays and 25% simulated matches")&&
      ["20 of 300,000","2 held out","2 duplicates","1 skipped","2v2 3","SSL 8"].every(s=>library.textContent.includes(s)),
      "Replay phase used stale practice data, lost check results or counted unavailable games");
    study.baseline={steer:.457,throttle:.2,jumpF1:0,boostF1:32,slideF1:36,score:47};
    study.heldOut={...study.baseline,jumpF1:25,score:52};
    study.noHistoryBaseline={...study.baseline,score:28.5};
    study.noHistory={...study.baseline,score:31.7};
    study.playStudy={since:157,examples:90000,distinct:85000,setups:18200,contacts:819,outcomes:705};
    window.fastRevision++;
    byId("refresh").click();
    await until(()=>library.textContent.includes("Jump F10%25%"),"Missing held-out button comparison");
    check(library.textContent.includes("Previous controls hidden28.5%31.7%"),"Missing hidden-input test");
    check(!library.textContent.includes("Known air controls"),"Invented an unavailable air control score");
    check(["90,000 player frames studied since update 157","Counts overlap","Fresh car states85,000",
      "Within 1 s before a touch18,200","Clear player touches819","Uncontested outcomes705",
      "Waiting for the starting driver and candidate"].every(text=>library.textContent.includes(text)),
      "Missing play study counts or pending simulation status");
    study.playStudy.execution={baselineUpdate:151,candidateUpdate:161,attempts:32,
      baseline:{contacts:9,directions:0},candidate:{contacts:19,directions:13}};
    study.knownControlsBaseline={...study.baseline,score:39.5};
    study.knownControls={...study.baseline,score:44.8};
    window.fastRevision++;
    byId("refresh").click();
    await until(()=>library.textContent.includes("Known air controls39.5%44.8%"),"Missing known air control comparison");
    check(library.textContent.includes("Recorded controls47%52%Known air controls39.5%44.8%Previous controls hidden28.5%31.7%")&&
      library.textContent.includes("missing prior pitch, yaw and roll as known neutral inputs")&&
      library.textContent.includes("See Champion checks for match results"),"Replay comparisons lost their context or order");
    check(byId("leagueMetrics").textContent.includes("+5 percentage points"),"Wrong change in imitation quality");
    const execution=library.querySelector('table[aria-label="Replay execution in simulation"]');
    check(execution&&[...execution.tBodies[0].rows].map(row=>[...row.cells].map(cell=>cell.textContent).join("/")).join("|")===
      "Starting driver · 151/9/0|Candidate · 161/19/13"&&library.textContent.includes("same 32 situations")&&
      library.textContent.includes("Only Champion checks decide promotion")&&!library.textContent.includes("Waiting for the starting driver"),
      "Simulation results lost a driver, mixed up touches and directions or implied promotion");
    const training = byId("leagueTraining").getBoundingClientRect(), checks = byId("leagueExams").getBoundingClientRect();
    if (innerWidth >= 1440) check(training.width+checks.width > innerWidth*.9 && training.right < checks.left &&
      Math.abs(training.top-checks.top)<1,"Wide monitors should show study and champion checks side by side");
    else check(training.bottom < checks.top,"Narrow league sections should stack");
    if (window.parent !== window) {
      for (const width of [2560,1440,1366,1024,760,360]) {
        window.parent.postMessage({ width },"*");
        await until(()=>innerWidth===width,"Unable to resize study viewport");
        layout();
        const left=byId("leagueTraining").getBoundingClientRect(),right=byId("leagueExams").getBoundingClientRect();
        check(width>=1440?left.right<right.left:left.bottom<right.top,"Incorrect card flow after resizing to "+width);
        check(visible("leagueReplay")&&byId("leagueModes").children[3].getAttribute("aria-pressed")==="true",
          "Lost active report or filter on resize");
      }
    }
    await resourceMeters();
    layout();
    {
      const record={games:2,wins:1,losses:1,draws:0,goalsFor:4,goalsAgainst:3};
      const architecture=window.competitiveLesson.architecture={
        cycle:1,stage:"practice",rung:1,rungs:3,trained:8,validation:2,skipped:1,index:11,total:321000,
        waves:48,target:96,champion:293,incumbent:null,games:0,planned:0,epoch:1,peakVRAMMiB:1536,
        inverseEnabled:true,simulations:14,airLabels:10811,
        inverseValidation:{validation:2035,maxError:.02,maxP95:.07},
        designs:["baseline","residual","attention","motion","gru","joint"].map((name,i)=>({
          name,active:i!==0,updates:20,params:206500,examples:1204000,simSteps:125,seconds:65.3,latencyMs:.234,
          validation:i?{steer:.3,throttle:.2,pitch:.342,yaw:.3,roll:.2,buttons:.663,airSamples:128,
            pitchExtreme:.5,expectedExtreme:.14}:null,
          match:null,drills:null
        }))
      };
      window.fastRevision++;
      byId("refresh").click();
      await until(()=>visible("leagueSearch")&&!visible("leagueTraining"),"Network comparison missing");
      check(!visible("leagueExams")&&!visible("leagueBenchmarks")&&!visible("progressView")&&
        !visible("leagueOverview")&&byId("leagueTechnical").open&&visible("leagueDesignControls")&&
        byId("competitiveState").textContent==="Training designs"&&
        byId("leagueSearchMetrics").textContent.includes("5 / 6")&&
        byId("leagueSearchMetrics").textContent.includes("LAN champion293")&&
        byId("brainTraining").textContent==="GPU self-play"&&
        byId("leagueSearchBar").firstElementChild.style.width==="50%"&&
        byId("leagueSearchMeta").textContent.includes("Peak GPU memory 1.5 GiB")&&
        byId("leagueSearchMeta").textContent.includes("Air input estimator on")&&
        byId("leagueAirEstimate").textContent.includes("2,035 known inputs")&&
        byId("leagueAirEstimate").textContent.includes("95th percentile error was 0.07")&&
        byId("leagueSearchMeta").textContent.includes("10,811 pitch estimates")&&
        byId("leagueSearchDetails").textContent.includes("65.3 s0.234 ms")&&
        byId("leagueDesignControls").textContent.includes("66.3%")&&
        byId("leagueDesignControls").textContent.includes("0.342")&&
        byId("leagueDesignControls").textContent.includes("50% / 14%")&&
        !/NaN|undefined|Infinity|[Nn]ull/.test(byId("leagueSearch").textContent),
        "Search combined previous results, lost air metrics or fabricated missing data");
      layout();
      byId("leagueSearchArchive").click();
      check(visible("leagueTraining")&&visible("leagueCheck")&&
        byId("leagueTrainingTitle").textContent==="Saved league report"&&
        !byId("leagueMeta").textContent.includes("examples/s")&&
        !byId("leagueCheckHelp").textContent.includes("continues during"),
        "Archive showed the old training worker as still active");
      Object.assign(architecture,{stage:"confirmation",rung:3,incumbent:"motion",games:15,planned:60,parallel:true,trainingPerMinute:123,
        lastDecision:"Motion cleared the previous comparison."});
      architecture.designs[3].match={games:6,wins:3,draws:0,losses:3,goalsFor:12,goalsAgainst:9,
        byMode:{1:record,2:record,3:record}};
      architecture.designs[3].drills={defense:16,recovery:9,approaches:67};
      window.fastRevision++;
      byId("refresh").click();
      await until(()=>byId("competitiveState").textContent==="Confirming results","Network stage did not advance");
      check(visible("leagueTraining")&&byId("leagueSearchMetrics").textContent.includes("Motion")&&
        visible("leagueSearchDecision")&&byId("leagueSearchDecision").textContent.includes("Motion cleared")&&
        byId("leagueSearchProgress").textContent.includes("48 / 96 training replays toward the next check")&&
        byId("leagueSearchProgress").textContent.includes("123 training replays in the last minute")&&
        byId("leagueSearchBar").firstElementChild.style.width==="25%"&&
        byId("leagueDesignScope").textContent.includes("Nexto")&&
        byId("leagueDesignMatches").textContent.includes("3–0–3")&&
        byId("leagueDesignMatches").textContent.includes("12–9")&&
        byId("leagueDesignDrills").textContent.includes("16 / 24"),
        "Confirmation mixed scores with round progress or lost the open archive");
      byId("leagueSearchArchive").click();
      layout();
      check(!visible("normPlaytime"),"Prior policy field hours leaked into current playtime");
      Object.assign(architecture, { large:true, stage:"assessment", rung:1, rungs:1, games:6, planned:12,
        candidate:688, learner:736, history:32, actorParams:4669045, comparison:architecture.designs[3].match,
        designs:[{ ...architecture.designs[3], name:"large", params:4734838, match:null }],
        simStats:{ decisions:1200, optimized:2100, steps:41, regulation:11, handovers:3, finished:12,
          goals:71, touches:195, draws:2, duel:6, doubles:4, standard:4 } });
      window.fastRevision++;
      byId("refresh").click();
      await until(()=>byId("competitiveState").textContent==="Testing against Residual","Missing large network");
      await leagueOverview();
      check(visible("normPlaytime")&&byId("playtimeTotal").textContent==="0h 01m 20s"&&
        !visible("playtimeDetails"), "Playtime counted optimizer passes or failed to restore saved decisions");
      byId("normPlaytime").click();
      check(visible("playtimeDetails")&&byId("playtimeLan").textContent==="No time recorded",
        "Missing LAN history was presented as measured time");
      architecture.simStats.decisions=25*3600*15+14;
      window.matchLesson.lanPlayMs=60100;
      check(byId("leagueSearchTitle").textContent==="Large network training"&&
        byId("leagueSearchRound").textContent.includes("736")&&
        byId("leagueSearchMetrics").textContent.includes("4,734,838")&&
        byId("leagueSearchMetrics").textContent.includes("4,669,045")&&
        byId("leagueLargeModel").textContent.includes("32 previous motion samples")&&
        byId("leagueSearchProgress").textContent.includes("6 / 12 games")&&
        byId("leagueSearchBar").firstElementChild.style.width==="50%"&&
        byId("leagueDesignTitle").textContent.includes("688")&&
        byId("leagueDesignMatches").textContent.includes("Residual")&&
        byId("leagueDesignMatches").textContent.includes("3–0–3")&&
        byId("leagueLargeOutcomes").textContent.includes("12 matches completed")&&
        !visible("leaguePlayTransfer")&&!byId("leaguePlayTransferNote").textContent&&
        byId("leagueLargeUpdates").textContent.includes("2,100 examples")&&
        !/NaN|undefined|Infinity|[Nn]ull/.test(byId("leagueSearch").textContent),
        "Large driver capacity, practice counts or assessment got mixed with previous designs");
      layout();
      check(!visible("leaguePlanning")&&!visible("leaguePlanningTest")&&!visible("leagueWorld"),
        "Older practice displayed planning scores");
      architecture.world={version:1,updates:0,replaySamples:0,simulationSamples:0,trainingGroups:0,transfers:0,
        replay:null,alternatives:null};
      Object.assign(architecture.simStats, {competitiveDecisions:734,competitiveGoals:18,explorationGoals:10,
        competitiveTouches:54,explorationTouches:36,playClips:3,playCommands:75,replayedEdges:12,matchedEdges:9});
      architecture.planning={version:1,mix:[35,35,20,10],replay:21,regulation:7,alternatives:4,targeted:2,
        focus:"air",unavailable:2,groups:12,diverged:10,observed:9,contrasts:3,better:21,opportunities:8,
        attempts:6,completed:4,retained:3,pressureAttempts:3,pressureCompleted:2};
      const press={presses:10,matched:3,predicted:7,late:5};
      architecture.world.exposure={regulationToDriver:1000,competitiveToDriver:167,replayToDriver:128,alternativeToDriver:63};
      architecture.designs[0].validation.planning={games:3,
        channelGames:3,channels:Array.from({length:48},()=>({samples:100,positives:50,brier:.125,base:.25})),
        timing:{jump:press,boost:{...press,retry:{trials:5,withPlayer:4,withNorm:1}},
        handbrake:{presses:0,matched:0,predicted:0,late:0}},window:{boost:{presses:8,exact:3,early:2,after:1}},
        horizons:[100,250,500,1000,3000].map(ms=>ms===3000?{ms,count:0,base:null,brier:null}:
          {ms,count:2048,base:.2,brier:ms===100?.1:ms===500?.16:.25})};
      window.fastRevision++;
      byId("refresh").click();
      await until(()=>visible("leaguePlanningTest"),"Missing held-out planning tests");
      const transfer=byId("leaguePlayTransfer"),transferNote=byId("leaguePlayTransferNote");
      check(byId("leagueForecastRows").querySelectorAll("tbody tr").length===48 &&
        byId("leagueForecastRows").textContent.includes("Opponent advances")&&
        transferNote.textContent.includes("167 of 1,000"),"Missing driver forecasts or supervised exposure");
      check(visible("leaguePlayTransfer")&&transfer.textContent.includes("18–10 goals")&&
        transfer.textContent.includes("60% of touches for competitive Norm")&&
        transfer.textContent.includes("3 successful clips rehearsed")&&
        transfer.textContent.includes("75% of button changes matched before rehearsal")&&
        transferNote.textContent.includes("734 competitive decisions")&&transferNote.textContent.includes("9 of 12")&&
        transferNote.textContent.includes("75 commands"),"Self-play compared the wrong teams or misstated practice agreement");
      Object.assign(architecture.simStats,{competitiveTouches:0,explorationTouches:0,replayedEdges:0,matchedEdges:0});
      check(visible("playtimeDetails")&&byId("playtimePractice").textContent==="25h 00m 00s"&&
        byId("playtimeLan").textContent==="0h 01m 00s"&&byId("playtimeTotal").textContent==="25h 01m 01s",
        "Timer wrapped at a day, lost partial seconds or closed during refresh");
      byId("normPlaytime").click();
      delete window.matchLesson.lanPlayMs;
      const cells=(id,row)=>[...byId(id).querySelectorAll("tbody tr")[row].cells].map(cell=>cell.textContent).join("|");
      check(byId("leagueTechnical").open&&visible("leaguePlanning")&&!byId("leagueLargeSchedule").textContent.includes("Every fourth")&&
        byId("leaguePlanMix").textContent.includes("21 replays")&&byId("leaguePlanMix").textContent.includes("7 / 20")&&
        byId("leaguePlanChoices").textContent.includes("21 of 48")&&
        cells("leaguePlanMechanics",2).endsWith("|2 / 3|66.7%")&&cells("leaguePlanMechanics",3).endsWith("|3 / 4|75%")&&
        cells("leaguePlanTiming",0)==="Jump|10|3 · 30%|—|42.9%|4"&&cells("leaguePlanTiming",2)==="Powerslide|0|—|—|—|0"&&
        cells("leaguePlanTiming",1)==="Boost|10|3 · 30%|6 / 8 · 75%|42.9%|4"&&
        !byId("leaguePlanTiming").textContent.includes("One frame late")&&
        cells("leagueRetryScores",0)==="Boost|5|80%|20%"&&byId("leagueRetryScores").querySelectorAll("tbody tr").length===1&&
        cells("leaguePlanForecast",0).endsWith("|50%")&&cells("leaguePlanForecast",1).endsWith("|-25%")&&
        cells("leaguePlanForecast",4)==="3 s|0|—|—|—"&&byId("leagueDesignMatches").textContent.includes("Residual")&&
        !/NaN|undefined|Infinity|[Nn]ull/.test(byId("leagueSearch").textContent),
        "Planning confused attempts, held-out timing, simulation outcomes or opponent results");
      check(visible("leagueWorld")&&byId("leagueWorld").textContent.includes("Advisory")&&
        !visible("leagueSequences")&&!visible("leagueAdaptive")&&!visible("leagueBallResults")&&!visible("leagueInteractions")&&
        byId("leagueWorldTotals").textContent.includes("Warmup 0 / 64")&&
        byId("leagueWorldReplay").textContent.includes("Waiting")&&
        byId("leagueWorldSim").textContent.includes("Waiting")&&!byId("leagueWorldPairs").textContent,
        "World model invented scores before its first check");
      const horizons=[400,1000,2000].map(ms=>({ms,samples:128,ball:159.3,ballBase:201.1,car:100,carBase:95,
        touches:79,touch:.3264,touchBase:.4}));
      const replay={batches:4,pairs:0,correct:0,horizons};
      const touchError={samples:14,ball:75.3,action:92.4,base:94.5};
      const ballForecast={version:1,updates:91,batches:4,horizons:horizons.map(({ms})=>({
        ms,flight:{samples:58,ball:ms/10,action:117.5,base:118},rebound:{...touchError,ball:0},
        self:touchError,ally:touchError,rival:touchError,unknown:{samples:0,ball:null,action:null,base:null}}))};
      const tacticalHorizons=[1,2,3,4].map(i=>({ms:1000*i,samples:64,ball:30*i,ballBase:33*i,
        car:26*i,carBase:27*i,first:.12,second:.36,possession:.4,goal:null,goals:0,opponent:.15}));
      Object.assign(architecture.world,{updates:125,replaySamples:32768,simulationSamples:2048,trainingGroups:20,
        ballForecast,
        tactics:{updates:119,replaySamples:1520,simulationSamples:826,transfers:28,goals:12,
          validation:{batches:4,horizons:tacticalHorizons},
          simulation:{batches:2,horizons:tacticalHorizons.map(h=>({...h,goal:.086,goals:5}))}},
        reviewSince:333,
        interactions:{version:1,updates:32,samples:7800,batches:3,trust:[0,.3,.45],
          horizons:horizons.map(({ms})=>({ms,samples:98,hits:27,first:.32,base:.35,
            velocity:444,velocityBase:550,ball:318,ballBase:345,ballRaw:255,
            behaviors:Array.from({length:5},()=>({samples:333,positive:25,brier:.028,base:.05}))}))},
        impact:{matched:horizons.map(h=>({...h,hits:3,timing:80,timingBase:100,velocity:90,velocityBase:130,
          path:900,pathBase:950}))},
        planner:{version:1,updates:60,groups:500,ready:true,forecastUpdates:170,
          responses:horizons.map(h=>({ms:h.ms,pairs:100,correct:66,error:52,base:62})),
          calibration:horizons.map(h=>({ms:h.ms,samples:120,ball:159,ballError:210,car:135,carError:111,
            others:298,other:102,otherError:114,otherBase:155}))},
        shadow:{version:1,origins:30,changed:20,won:12,lost:3,tied:5},
        lessons:{attack:23,defense:17,generated:30,updates:6,uses:72},
        sequences:{groups:80,attack:13,defense:7,ticks:750,updates:9,uses:27,trainedTicks:960,
          horizonMs:6400,maxMs:4000,hz:15},
        adaptive:{version:1,batches:2,updates:5,defense:{controlled:15,emergency:7,rebound:6,miss:4},
          skills:{defense:{slots:4,trials:32,hits:15,rate:.375,trend:-.025,stalled:true},
            recovery:{slots:3,trials:16,hits:6,rate:.5,trend:.01,stalled:false},
            boost:{slots:2,trials:16,hits:0,rate:0,trend:0,stalled:false},
            powerslide:{slots:1,trials:0,hits:0,rate:null,trend:null,stalled:false},
            aerial:{slots:2,trials:16,hits:6,rate:.5,trend:null,stalled:false},
            attack:{slots:4,trials:48,hits:6,rate:.1,trend:.04,stalled:false}}},
        previousShadow:{version:1,origins:80,changed:42,won:12,lost:22,tied:8},
        review:{version:1,
          replayDefense:{training:6,origins:1,changed:1,won:1,lost:0,tied:0,rejected:6,better:0,equal:1,worse:5,missed:0,regret:0},
          impact:{replayDefense:{origins:1,changed:1,driverFor:0,driverAgainst:1,goalsFor:0,goalsAgainst:0,
            gain:6.25,loss:0,prevented:1,conceded:0,avoidable:0,created:0,lost:0}},
          ground:{training:150,origins:9,changed:6,won:4,lost:1,tied:1,rejected:57,better:5,equal:32,worse:20,missed:2,regret:.36},
          aerial:{training:70,origins:3,changed:0,won:0,lost:0,tied:0,rejected:21,better:3,equal:16,worse:2,missed:1,regret:.6},
          defense:{training:68,origins:0,changed:0,won:0,lost:0,tied:0,rejected:0,better:0,equal:0,worse:0,missed:0,regret:0}},
        transfers:61,replay,alternatives:{batches:1,pairs:10,correct:7.5,horizons:horizons.map(h=>
          h.ms===2000?{...h,samples:0,touches:0,car:null,carBase:null,ball:null,ballBase:null,touch:null,touchBase:null}:
          {...h,ball:41})}});
      window.fastRevision++;
      byId("refresh").click();
      await until(()=>byId("leagueWorldTotals").textContent.includes("61 driver updates"),"Missing world model refresh");
      check(!transfer.textContent.includes("%")&&!transferNote.textContent.includes("9 of 12"),
        "Missing touch or button samples retained stale measurements");
      check(byId("leagueWorld").closest("details")===byId("leagueTechnical")&&
        byId("leagueWorldPractice").textContent.includes("32,768")&&
        byId("leagueWorldReplayScope").textContent==="4 test batches"&&
        byId("leagueWorldSimScope").textContent==="1 test batch"&&
        cells("leagueWorldReplay",0).startsWith("400 ms|128")&&
        cells("leagueWorldReplay",1).endsWith("|159.3 / 201.1|100 / 95|0.3264 / 0.4")&&
        cells("leagueWorldSim",1).includes("41 / 201.1")&&cells("leagueWorldSim",2).endsWith("|—|—|—")&&
        byId("leagueWorldPairs").textContent.includes("75% across 10 pairs")&&
        !/NaN|undefined|Infinity|[Nn]ull/.test(byId("leagueWorld").textContent),
        "World model mixed forecast sources, invented missing scores, or confused pairs with game wins");
      const ballResults=byId("leagueBallResults");
      check(visible("leagueBallResults")&&!ballResults.open&&byId("leagueBallScope").textContent==="4 test batches · 91 blend updates"&&
        byId("leagueWorldLegend").textContent.includes("Ball positions use the blend")&&
        byId("leagueImpactLegend").textContent.includes("Ball positions use the blend"),
        "Missing blended prediction labels or scope");
      ballResults.querySelector("summary").click();
      check(cells("leagueBallTable",0)==="Free flight|40 / 117.5 / 118 58 samples|100 / 117.5 / 118 58 samples|200 / 117.5 / 118 58 samples"&&
        cells("leagueBallTable",1).startsWith("Surface bounce|0 / 92.4 / 94.5")&&
        cells("leagueBallTable",4).includes("75.3 / 92.4 / 94.5 14 samples")&&
        cells("leagueBallTable",5)==="Unclear contact|—|—|—","Incorrect ball forecasting comparisons");
      layout();
      ballResults.querySelector("summary").click();
      const interactions=byId("leagueInteractions");
      check(visible("leagueInteractions")&&!interactions.open&&byId("leagueInteractionScope").textContent.includes("7,800 training examples"),
        "Player interactions missed the training sample count");
      interactions.querySelector("summary").click();
      check(cells("leagueInteractionTable",1)==="1 s|98|0.32 / 0.35|27|444 / 550|318 / 345|255|30%"&&
        cells("leagueBehaviorTable",2).startsWith("Pass line|0.028 / 0.05 25 / 333"),
        "Interaction scores confused calibration with training samples or first touch with player behavior");
      layout();
      interactions.querySelector("summary").click();
      const tactics=byId("leagueTactics");
      check(visible("leagueTactics")&&!tactics.open&&tactics.textContent.includes("119 model updates")&&
        byId("leagueRankResult").textContent.includes("since update 333"),"Missing outlook or fresh reward boundary");
      tactics.querySelector("summary").click();
      const measured=[...byId("leagueTacticTables").querySelectorAll("tbody tr")];
      check(measured.length===8&&measured[3].textContent.includes("120 / 132")&&measured[3].textContent.endsWith("——")&&
        measured[7].textContent.endsWith("0.0865"),"Incorrect deadline or unsupported goal labels in outlook");
      layout();
      tactics.querySelector("summary").click();
      check(visible("leaguePlanner")&&byId("leagueRankTotals").textContent.includes("500 training starts")&&
        byId("leaguePlayLessons").textContent.includes("200 ms moves")&&
        byId("leaguePlayLessons").textContent.includes("6 driver updates from verified plays")&&
        byId("leagueRankResult").textContent.includes("80% better excluding ties")&&
        byId("leagueRankHistory").textContent.includes("22 worse")&&
        cells("leagueCalibration",1).endsWith("159 / 210|135 / 111|102 / 114|298|155"),
        "Planner mixed old and new results or mislabeled calibration");
      check(visible("leagueSequences")&&
        byId("leagueSequenceScope").textContent==="80 replay starts · 6.4 s trials · up to 4 s per clip"&&
        byId("leagueSequenceStats").textContent==="20 selected (13 attack, 7 defense) · 2.5 s average · 27 uses including repeats · 9 driver updates",
        "Longer plays mixed selected clips with rehearsals or used the wrong duration");
      const adaptive=[...byId("leagueAdaptiveSkills").children];
      check(visible("leagueAdaptive")&&byId("leagueAdaptive").closest("details")===byId("leagueTechnical")&&
        byId("leagueAdaptiveTotals").textContent==="2 batches · 5 driver updates"&&adaptive.length===6&&
        adaptive[0].querySelector("dd").textContent==="37.5% -2.5 pts"&&
        adaptive[0].lastElementChild.textContent==="4 starts · Stalled"&&
        adaptive[1].querySelector("dd").textContent==="50% +1 pt"&&
        adaptive[2].querySelector("dd").textContent==="0% 0 pts"&&
        adaptive[3].querySelector("dd").textContent==="—"&&adaptive[3].lastElementChild.textContent==="1 start"&&
        byId("leagueAdaptiveDefense").textContent===
          "Defense overall · Controlled saves 15 · Emergency saves 7 · Dangerous rebounds 6 · Misses 4",
        "Adaptive training confused next starts, recent success and all-time defensive outcomes");
      check(visible("leagueReview")&&!byId("leagueReview").open&&
        byId("leagueReviewSummary").textContent.includes("3 of 6 driver picks"),"Wrong scope for missed alternatives");
      byId("leagueReview").querySelector("summary").click();
      byId("leagueImpactResults").querySelector("summary").click();
      check(cells("leagueGoalTable",0)==="Replay defense|1|1|0 / 1|0 / 0|6.25|0|6.25|1|0|0|0|0"&&
        cells("leagueImpactTable",0).includes("80 / 100|90 / 130|900 / 950")&&
        cells("leagueResponses",1)==="1 s|100|66%|52|62","Incorrect paired scoring or response tests");
      byId("leagueImpactResults").querySelector("summary").click();
      check(visible("leagueReviewTable")&&cells("leagueReviewTable",0)==="Ground|150|9|6|4 · 1 · 1|2 / 3|57|5 · 32 · 20|0.04"&&
        cells("leagueReviewTable",1)==="Aerial|70|3|0|—|1 / 3|21|3 · 16 · 2|0.2"&&
        cells("leagueReviewTable",2)==="Defense|68|0|0|—|—|0|—|—","Mixed training, picks and rejected moves");
      layout();
      architecture.world.alternatives=null;
      delete architecture.world.planner;
      delete architecture.world.adaptive;
      delete architecture.world.ballForecast;
      delete architecture.world.interactions;
      delete architecture.world.tactics;
      Object.assign(architecture.world.sequences,{attack:0,defense:0,ticks:0,uses:0,trainedTicks:0,updates:0});
      window.fastRevision++;
      byId("refresh").click();
      await until(()=>!byId("leagueWorldPairs").textContent&&byId("leagueWorldSim").textContent.includes("Waiting"),
        "Missing test data inherited earlier world model scores");
      check(!visible("leaguePlanner")&&!visible("leagueAdaptive"),"Legacy report retained ranking or adaptive practice data");
      check(!visible("leagueBallResults")&&!visible("leagueInteractions")&&!byId("leagueWorldLegend").textContent.includes("blend"),
        "Legacy report retained blended ball error");
      check(visible("leagueSequences")&&byId("leagueSequenceStats").textContent==="Waiting for the first qualifying play.",
        "Empty training data retained the previous sequence statistics");
      delete architecture.world;
      byId("leagueTechnical").querySelector("summary").click();
      check(!byId("leaguePlanning").checkVisibility()&&visible("leagueOverview"), "Closing details hid the overview");
      const contest = byId("leagueContest");
      Object.assign(architecture,{ stage:"confirmation",games:15,planned:72 });
      architecture.designs[0].match={games:6,wins:2,draws:2,losses:2,goalsFor:12,goalsAgainst:10,
        byMode:{1:{...record,wins:0,losses:0,draws:2,goalsAgainst:4},2:record,3:record}};
      window.fastRevision++;
      byId("refresh").click();
      await until(() => contest.innerText.includes("Champion check"), "Missing overview confirmation");
      check(byId("leagueWorld").hidden,"Legacy reports exposed old world model data");
      check(contest.innerText.includes("2 wins") && contest.innerText.includes("15 / 72 games") &&
        !byId("leagueTechnical").open, "Confirmation confused match record with total progress or expanded details");
      Object.assign(architecture,{stage:"practice",games:0,planned:0,parallel:false,lastDecision:"Champion retained."});
      window.fastRevision++;
      byId("refresh").click();
      await until(() => contest.innerText.includes("Last champion check"), "Previous match result still marked live");
      check(contest.innerText.includes("2 wins") && !contest.innerText.includes("15 / 72 games"),
        "Finished champion check lost the last result or kept the active progress bar");
      await independentBenchmark(architecture);
      await teamworkChecks(architecture);
      await rewardChecks(architecture);
      await learningProgress(architecture);
      delete window.competitiveLesson.architecture;
    }
    Object.assign(study,{replayPct:75,validation:45});
    window.fastRevision++;
    byId("refresh").click();
    await until(()=>visible("leaguePracticeData")&&library.textContent.includes("75% of training batches"),
      "Mixed practice lost replay or match totals");
    check(library.textContent.includes("32 recent held-out games")&&
      byId("leagueGuide").textContent.includes("before replay study"),"Mixed practice merged old and new windows");
    delete window.competitiveLesson.replayStudy;
    window.fastRevision++;
    byId("refresh").click();
    await until(()=>!visible("leagueReplay")&&visible("leaguePracticeData")&&visible("leagueLearning"),
      "Replay study persisted after returning to match practice");
    await leagueBrain();
    byId("competitiveView").click();
    window.competitiveLesson={...window.competitiveLesson,phase:"paused",paused:true,running:false,exam:null};
    window.fastRevision++;
    byId("refresh").click();
    await until(()=>!byId("competitiveStart").disabled&&byId("competitiveStart").textContent.includes("Resume league")&&
      byId("leagueCheckStatus").textContent.includes("retained")&&
      byId("leagueCheck").textContent.includes("Active time 3m 24s"),"Paused league lost its saved state or active time");
    check(byId("leagueBreakdown").children.length===1&&byId("leagueModes").children[3].getAttribute("aria-pressed")==="true"&&
      !byId("leagueMetrics").textContent.includes("simulated min/s"),"League filter lost or stale throughput reported");
    layout();
    window.endpoint = { port: 44444, token: "aa111111-2222-4333-8444-555555555555" };
    window.fetch = async () => ({ ok:true, json:()=>({ championUpdate:0, controlMode:"champion", host:true,
      blue:"norm", orange:"norm", bots:[], generations:[] }) });
    byId("matchView").click();
    await until(()=>visible("lanControlMode")&&byId("lanControlMode").value==="champion"&&!byId("lanScan").disabled,
      "League LAN view did not open champion controls");
    window.fetch = originalFetch;
    window.endpoint = originalEndpoint;
    check(visible("matchHeading")&&visible("matchPlay")&&!visible("matchArchive")&&!visible("aiControls")&&
      !visible("competitivePanel")&&!byId("updated").textContent&&byId("matchView").textContent.includes("LAN"),
      "League LAN view includes old training");
    layout();
    window.matchLesson = priorMatch;
    delete window.competitiveLesson;
    const candidate = { ...scrimmages, games: 8, wins: 2, draws: 3, losses: 3, kickoffShots: 1,
      createdShots: 2, opponent: "Nexto", generation: 96 };
    Object.assign(window.matchLesson, { stage: 7, generation: 97, mode: 3, attackBaseline: 70,
      training: { ...scrimmages, openTouches: 11, kickoffShots: 2, createdShots: 3,
        creationStarts: 6, sustainedAttacks: 3, defendersBeaten: 0, buildupShots: 2,
        finishingStarts: 4, finishingTouches: 3, finishingShots: 2, finishingGoals: 0 },
      history: [69, 70, 71, 72].map(generation => ({ ...scrimmages, stage: 7, generation, mode: 3 })),
      benchmarks: [{ ...candidate, mode: 2, generation: 64 }, ...[1, 2, 3].map(mode => ({ ...candidate, mode }))],
      pairedReferences: [2, 3, 1].map(mode => ({ ...candidate, mode, generation: 65, testedAt: 96, goalsFor: mode })) });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => form.textContent.includes("Finishing chances"), "Missing finishing chances");
    check(["Attack practice starts · 6 of 12", "Sustained attacks3", "Defenders beaten0",
      "Shots after two setup touches2"].every(s => form.textContent.includes(s)),
      "Missing attack outcomes or incorrect practice-start denominator");
    check(form.textContent.includes("Touched the ball75%3 of 4") && form.textContent.includes("Shot on target50%2 of 4") &&
      form.textContent.includes("Scored0%0 of 4") && !form.textContent.includes("Those games account for") &&
      form.textContent.includes("Shots from buildup3") && byId("matchTrend").querySelectorAll(".bars i").length === 2,
      "Chance conversion mixed entire scrimmages with opening chances or carried over the old baseline");
    const opposed = byId("matchTests");
    check(opposed.textContent.includes("G96 · 6 / 9 / 9 W/D/L · 27 – 15 goals") &&
      opposed.textContent.includes("Frozen G65 · 6 / 9 / 9 W/D/L · 6 – 15 goals") &&
      opposed.textContent.includes("Shots from buildup · 2 of 5") && byId("matchStage").textContent.includes("8 tests per mode") &&
      [1, 2, 3].every(mode => Array.from(opposed.children).some(card => card.textContent.includes(mode+"v"+mode+" · G96") &&
        card.textContent.includes("Frozen G65 on the same Nexto starts") && card.textContent.includes(mode+" – 5 goals."))) &&
      !byId("olderBenchmarks").textContent.includes("same Nexto starts"), "Mixed-mode approval linked the wrong Nexto results");
    layout();
    check(!visible("matchLearning"), "A paired approval test was shown as a regular check");
    const screen = { mode: 1, games: 4, wins: 0, draws: 1, losses: 3, goalsFor: 1, goalsAgainst: 7, shots: 2 };
    const previous = { first: 32, last: 64, modes: [screen, { ...screen, mode: 3 }] };
    Object.assign(window.matchLesson, {
      demonstrations: { startedAt: 70, games: 5, accepted: 11, used: 25, buffered: 11, capacity: 4096, batch: 6,
        kinds: { pressure: 4, control: 1, shot: 2, pass: 3, boost: 1, save: 0 } },
      nextoTrend: { previous }
    });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => visible("matchCoachFold"), "Missing Nexto learning disclosure");
    byId("matchCoachFold").querySelector("summary").click();
    await until(() => visible("matchLearning"), "No learning panel for verified examples");
    const observed = byId("matchDemonstrations"), screens = byId("matchScreens");
    check(observed.textContent.includes("Fresh examples11") && observed.textContent.includes("Samples used25Includes repeats") &&
      observed.textContent.includes("Latest update6") && observed.textContent.includes("Boost pickups1") &&
      observed.textContent.includes("Saves0") && screens.textContent.includes("after G70") &&
      screens.textContent.includes("Earlier results · G32 – G64"), "Practice volume or previous Nexto tests mislabeled");
    Object.assign(window.matchLesson.nextoTrend, { current: { first: 96, last: 96, modes: [{ ...screen, mode: 2 }] } });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => !!byId("matchPriorScreens"), "Earlier Nexto results missing");
    check(screens.textContent.includes("Since collection began · G96") &&
      screens.querySelector("tbody").textContent.includes("2v240 / 1 / 31 – 72") &&
      byId("matchPriorScreens").textContent.includes("Total80 / 2 / 62 – 144") &&
      !screens.textContent.includes("after G70"), "Wrong score, mode or denominator in full-speed trend");
    layout();
    Object.assign(window.matchLesson, { motionBaseline: 90,
      rehearsal: { attempts: 33, touches: 18, pressureWins: 5, shots: 2, retained: 3, saves: 0 } });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => observed.textContent.includes("Attempts33"), "Missing rehearsal counts");
    check(observed.textContent.includes("With a touch18") && observed.textContent.includes("With a shot2") &&
      screens.textContent.includes("Since movement update"), "Rehearsals confused with evaluation");
    layout();
    check(!choices.textContent.includes("First touches"), "Legacy snapshot invented first-touch results");
    window.matchLesson.touchBaseline = 94;
    window.matchLesson.history = [91, 94, 95, 96].map(generation => ({ ...scrimmages, stage: 7, generation, mode: 3 }));
    window.matchLesson.totals.contactExamples = 178;
    Object.assign(window.matchLesson.training, { plannedDecisions: 100, plansConsidered: 400, executionDecisions: 230,
      touchTrials: 114, touchPlans: 13, touchPredictions: 8, touchShots: 2, touchKeeps: 4, followUps: 3,
      delayedGiveaways: 1, giveaways: 3 });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => choices.textContent.includes("First touches"), "Missing first-touch results");
    check(["114 virtual approaches", "13 plans", "Real touches evaluated8", "Verified shots2", "Kept control4",
      "3 controlled follow-ups", "1 of 3 giveaways", "178 touch examples", "including rehearsals"].every(s =>
        choices.textContent.includes(s)), "Forecasts mixed with real outcomes or cumulative learning");
    check(observed.textContent.includes("Since G90") && screens.textContent.includes("Since first-touch update") &&
      screens.textContent.includes("Before first-touch update") && byId("matchTrend").querySelectorAll(".bars i").length === 2,
      "First-touch baseline lost or changed the rehearsal period");
    layout();
    check(!visible("matchPressure"), "Legacy match invented pressure practice");
    Object.assign(window.matchLesson, { pressureBaseline: 95,
      pressurePractice: { pairs: 31, attackTouches: 15, attackShots: 7, attackGoals: 3,
        defenseTouches: 13, defenseSaves: 5, conceded: 6 },
      optimizer: { executionSamples: 12, examples: 200, executionRms: .01, clippedFraction: .13,
        pressureDecisions: 20, pressureShare: .375, pressureNative: true } });
    window.matchLesson.history = [93, 95, 96, 97].map(generation => ({ ...scrimmages, stage: 7, generation, mode: 3 }));
    window.fastRevision++;
    byId("refresh").click();
    await until(() => visible("matchPressure"), "Missing pressure practice");
    const pressure = byId("matchPressure");
    check(["Pressure practice", "Since G95 · 31 pairs", "AttackWith a touch15With a shot7Scored3",
      "DefenseWith a touch13With a save5Conceded6", "Of 200 decisions, 20 came from practice against full-speed Nexto",
      "37.5% of the weight"].every(s => pressure.textContent.includes(s)), "Wrong sides, window counts or policy weighting");
    check(observed.textContent.includes("Since G90") && screens.textContent.includes("Since pressure update") &&
      screens.textContent.includes("Before pressure update") && byId("matchTrend").querySelectorAll(".bars i").length === 2,
      "Pressure baseline lost or changed rehearsal period");
    layout();
    window.matchLesson.optimizer.pressureNative = false;
    window.fastRevision++;
    byId("refresh").click();
    await until(() => pressure.textContent.includes("against delayed Nexto"), "Delayed policy share marked full-speed");
    delete window.matchLesson.optimizer;
    delete window.matchLesson.pressureBaseline;
    delete window.matchLesson.pressurePractice;
    delete window.matchLesson.touchBaseline;
    delete window.matchLesson.totals.contactExamples;
    window.matchLesson.training = { ...scrimmages };
    delete window.matchLesson.rehearsal;
    delete window.matchLesson.motionBaseline;
    delete window.matchLesson.demonstrations;
    delete window.matchLesson.nextoTrend;
    window.fastRevision++;
    byId("refresh").click();
    await until(() => !visible("matchLearning"), "Stale Nexto learning metrics survived refresh");
    check(!choices.textContent.includes("First touches"), "Stale first touches survived refresh");
    check(!visible("matchPressure") && !pressure.textContent, "Stale pressure practice survived refresh");
    const result = { games: 6, wins: 1, draws: 3, losses: 2, goalsFor: 1, goalsAgainst: 2, shots: 4,
      saves: 1, touches: 11, ownGoalTouches: 0 };
    const trial = { generation: 96, seconds: 12, candidate: result, reference: { ...result, touches: 15 } };
    window.matchLesson.freedom = { foundationGeneration: 71, updates: 26, totals: { ...result, decisions: 2250 },
      benchmark: { ...trial, buttons: { decisions: 1800, jumpChanges: 3, boostChanges: 2, handbrakeChanges: 1 } },
      nexto: { ...trial, seconds: 8, modes: [1, 2, 3] },
      exchange: { variedGames: 3, replayGames: 1, retryGames: 1, lanGames: 1, standardGames: 1, NextoGames: 1,
        standardExamples: 5, NextoExamples: 11, lessonUses: 45, returnedTactics: 3 } };
    window.fastRevision++;
    byId("refresh").click();
    await until(() => visible("matchResults"), "No learner comparison");
    const scores = byId("matchScores");
    check(scores.querySelectorAll("table").length === 2 && scores.textContent.includes("Through G96") &&
      scores.textContent.includes("Against protected G71") && scores.textContent.includes("6 starts each") &&
      byId("matchDriverHint").textContent.includes("16 examples") && !shown("matchFreedom"),
      "Missing paired results or incorrect learner summary");
    byId("matchDriverFold").querySelector("summary").click();
    const freedom = byId("matchFreedom");
    check(shown("matchFreedom") && freedom.textContent.includes("Jump3") && freedom.textContent.includes("Boost2") &&
      freedom.textContent.includes("45 example uses") && freedom.textContent.includes("3 verified tactical labels"),
      "Missing learner details");
    layout();
    const autonomous = { updates: 24, initialExamples: 6144, initialTarget: 6144, ready: true,
      selected: false, totals: { ...result, decisions: 1300 }, coachingUpdates: 256,
      selection: { generation: 96, starts: 8, screen: -1 } };
    const fullGame = { goalsFor: 3, goalsAgainst: 2, overtimeTicks: 15, kickoffs: 6, decisions: 4670, capped: false };
    const regulation = { generation: 94, games: 1, mode: 1, side: 0, rival: "protected", seconds: 300,
      interval: 16, assisted: fullGame, autonomous: { ...fullGame, overtimeTicks: 0 } };
    const opening = { games: 6, wins: 3, neutral: 2, losses: 1, first: 4, unanswered: 1 };
    const kickoffs = { generation: 95, reference: opening, candidate: { ...opening, first: 2 },
      direct: { ...opening, wins: 0, losses: 4, first: 0, unanswered: 5 } };
    Object.assign(window.matchLesson.freedom, { autonomous, regulation, kickoffs, benchmark: { ...trial, direct: result } });
    window.fastRevision++;
    byId("refresh").click();
    await until(() => scores.querySelectorAll("tbody tr").length === 5, "Missing third driver on matching starts");
    check(byId("matchPulse").textContent.includes("Autonomous updates24") &&
      byId("matchPulse").textContent.includes("Next learnerAssisted") &&
      byId("matchDriverHint").textContent.includes("232 updates") && freedom.textContent.includes("Assisted ahead") &&
      scores.textContent.includes("Autonomous"), "Wrong autonomous driver or training stage");
    layout();
    check(shown("matchRegulation") && byId("matchRegulation").textContent.includes("OT 0:01") &&
      freedom.textContent.includes("Five-minute practice"), "Missing regulation or overtime results");
    const openings = freedom.querySelector('table[aria-label="Kickoffs against simulated Nexto"]');
    check(openings?.textContent.includes("Advantage330") && openings.textContent.includes("Unanswered115") &&
      openings.textContent.includes("First touch420") && freedom.textContent.includes("G95") &&
      freedom.textContent.includes("150 ms") && scores.textContent.includes("Open play against Nexto"),
      "Kickoff outcomes mixed with open play or first touches");
    const previousPhase = window.matchLesson.phase;
    window.matchLesson.phase = "learning";
    const regulationLive = { mode: 3, side: 0, rival: "Nexto", goalsFor: 2, goalsAgainst: 1,
      remaining: 131.6, overtime: false };
    const nextoFull = { wins: 0, draws: 0, losses: 1, goalsFor: 1, goalsAgainst: 3, games: 1 };
    const games = { games: 5, wins: 2, draws: 1, losses: 2, goalsFor: 8, goalsAgainst: 7,
      decisions: 60000, fullDecisions: 51000, opponents: { self: 2, protected: 1, standard: 1, Nexto: 1 },
      liveGames: [regulationLive], nexto: nextoFull, last: { ...fullGame, mode: 1, side: 1, rival: "standard" } };
    const press = { presses: 4, matched: 2, releases: 4, released: 3, extra: 1 };
    autonomous.buttons = { generation: 96, jump: press, boost: press, slide: press };
    autonomous.promotion = { generation: 85, rounds: 0, promotions: 0,
      trial: { generation: 96, autonomous: true, nexto: true, completed: 4, total: 24,
        current: { mode: 2, rival: "Nexto", driver: "challenger", remaining: 72 } } };
    window.matchLesson.freedom.autonomous.retention = {
      savedOffered: 5, savedStarted: 3, savedCompleted: 2, savedInterrupted: 1,
      sequences: 4, capacity: 64, labels: 32, accepted: 7, bySource: { autonomous: 1, assisted: 1, teacher: 2 },
      byKind: { save: 3, pass: 1 }, strength: .5, streak: 2, assessedAt: 96, launches: 5,
      offered: 560, chosen: 250, runUps: 220, openPlay: 5, academy: 25, interrupted: 6, decisions: 1200,
    };
    window.matchLesson.freedom.matchPlay = { version: 1, started: 92, target: 85, assisted: games,
      priorities: { version: 1, started: 94, decisions: 12000, goalsFor: 4, goalsAgainst: 3,
        saves: 6, assists: 1, ourPossessions: 38, theirPossessions: 27, denials: 12, shots: 7 },
      autonomous: { ...games, fullDecisions: 54000, liveGames: [regulationLive,
        { ...regulationLive, mode: 2, side: 1, goalsAgainst: 2, rival: "self", remaining: 0, overtime: true }] },
      review: { pending: 2, found: 3, tried: 4, improved: 1, lastKind: "giveaway",
        paired: 3, corrected: 2, replayStarts: 7, lanStarts: 6, stalled: 3 } };
    window.fastRevision++;
    byId("refresh").click();
    await until(() => shown("matchFull"), "Full matches did not replace the old schedule");
    const board = byId("matchFull");
    check(!shown("matchRegulation") && !freedom.textContent.includes("Every 16 generations") &&
      byId("matchResultsTitle").textContent === "Short tests" && board.querySelectorAll(".scoreline").length === 3 &&
      ["90% in full games", "85% in full games", "3v3 vs Nexto", "2:12", "OT", "lost possession",
        "0 W / 0 D / 1 L"].every(s => board.textContent.includes(s)) && freedom.textContent.includes("Full matches since G92"),
      "Training mix, opponent results or review detail missing");
    check(!board.textContent.includes("Autonomous priorities") && ["Autonomous priorities since G94",
      "12,000 decisions in full matches, including games in progress", "Conceded 3 · Saves 6",
      "Denials 12 · Possessions 38 vs 27", "Goals 4 · Assists 1 · Shots 7"].every(s => freedom.textContent.includes(s)),
      "Autonomous full-match results missing or mixed into the live scoreboard");
    check(board.textContent.includes("Autonomous improved 1 of 4 retries") &&
      board.textContent.includes("Instructor solved 2 of 3 failed retries") &&
      byId("matchDriverHint").textContent.includes("4 saved sequences · Coaching weight 50%") &&
      ["5 verified kickoffs", "Autonomous 1 · Assisted 1 · Instructor 2", "250 of 560 decisions", "25 on Academy plans", "950 on direct controls",
        "2 of 4 consecutive checks", "3 stalled kickoffs", "Instructor alternatives23"].every(s => freedom.textContent.includes(s)) &&
      byId("matchUsage").textContent.includes("7 replay positions and 6 LAN positions"),
      "Instructor alternatives, actual retries or replay practice mixed up");
    layout();
    check(["LAN champion · Assisted G85", "4 of 24 full games complete",
      "Independent button timing · G96", "5 offered · 3 started · 2 finished"].every(v=>freedom.textContent.includes(v)),
      "Missing frozen LAN comparison or button diagnostics");
    check(!shown("performanceTrends"), "Older snapshot invented trend history");
    const play = window.matchLesson.freedom.matchPlay;
    const tracked = Array.from({length:10}, (_,i)=>[110+i,2,"Nexto",i<5?1:3,2,5,4,0,8,0,9,3,1,2,1,4]);
    const past = (g,end,allowed)=>[g,end,Array.from({length:20},()=>[0,allowed])];
    for (const branch of [play.autonomous,play.assisted]) {
      branch.trends = {started:109, games:tracked, windows:[past(109,41,4)]};
      branch.opponents = {...branch.opponents,Nexto:51};
    }
    window.matchLesson.baselines = {autonomous:[past(60,20,6),past(89,40,5)]};
    autonomous.promotion.trial.completed = 3;
    autonomous.promotion.trial.results = [1,3,99].map((n,i)=>({
      driver:i===1?"challenger":"incumbent",mode:1,rival:"protected",side:0,
      stats:{wins:1,draws:0,losses:0,goalsFor:n,goalsAgainst:0,shots:n,saves:0,openTouches:n}
    }));
    window.fastRevision++;
    byId("refresh").click();
    await until(()=>shown("performanceTrends"), "Missing performance trends");
    const changeTrend = (id,value)=>{
      byId(id).value=value;
      byId(id).dispatchEvent(new Event("change"));
    };
    const headline=()=>byId("trendReadout").textContent;
    check(headline().includes("-2") && headline().includes("+4 vs G60") &&
      byId("trendBase").options.length===2,"Overlapping score windows or lost checkpoint history");
    check(byId("trendExam").textContent.includes("Goals1–03–0") &&
      !byId("trendExam").textContent.includes("99") && byId("trendExam").textContent.includes("waiting for its pair"),
      "Unpaired games leaked into comparison");
    byId("trendByOpponent").open=true;
    layout();
    changeTrend("trendWindow","5");
    changeTrend("trendMode","2");
    check(headline().includes("+2 vs G114") && byId("trendGraph").querySelector("svg"),
      "Selected mode included earlier unlabeled scores");
    const graph=byId("trendGraph").querySelector("svg");
    graph.dispatchEvent(new KeyboardEvent("keydown",{key:"ArrowLeft"}));
    check(byId("trendCursor").textContent.includes("G118"),"Cannot inspect generations by keyboard");
    changeTrend("trendMetric","conversion");
    check(headline().includes("25%"),"Shot conversion used goals instead of tracked shots");
    changeTrend("trendMetric","possession");
    check(headline().includes("75%"),"Inaccurate possession share");
    changeTrend("trendDriver","assisted");
    check(byId("trendMetric").value==="net","Missing assisted possession presented as measured");
    changeTrend("trendRival","self");
    check(!byId("trendGraph").querySelector("svg")&&headline().includes("0 of 5"),
      "Empty opponent selection left stale scores");
    layout();
    delete autonomous.buttons;
    delete autonomous.promotion;
    delete window.matchLesson.freedom.matchPlay.priorities;
    delete window.matchLesson.freedom.matchPlay.review;
    delete window.matchLesson.freedom.autonomous.retention;
    window.matchLesson.phase = "paused";
    window.fastRevision++;
    byId("refresh").click();
    await until(() => !board.querySelector(".scoreline") && board.textContent.includes("Last 1v1 vs Standard"),
      "Stale game clocks shown while paused");
    check(byId("trendRival").value==="self" && byId("trendByOpponent").open &&
      !byId("trendExam").querySelector("table"),"Refresh disturbed filters or kept stale comparison results");
    check(!freedom.textContent.includes("Autonomous priorities"), "Stale priorities shown without measurements");
    check(!board.textContent.includes("Instructor") && !freedom.textContent.includes("Saved moves") &&
      !byId("matchUsage").textContent.includes("LAN positions"), "Stale coaching details");
    window.matchLesson.phase = previousPhase;
    delete window.matchLesson.freedom.matchPlay;
    delete window.matchLesson.freedom.kickoffs;
    delete window.matchLesson.freedom.regulation;
    delete window.matchLesson.freedom.autonomous;
    delete window.matchLesson.freedom.benchmark.direct;
    delete window.matchLesson.freedom.nexto;
    window.fastRevision++;
    byId("refresh").click();
    await until(() => scores.querySelectorAll("table").length === 1, "Stale Nexto score");
    check(!shown("performanceTrends") && !shown("matchFull") && !board.childElementCount && !freedom.textContent.includes("Kickoffs against simulated Nexto"),
      "Stale full matches or kickoffs after refresh");
    check(shown("matchFreedom") && shown("matchForm") && !shown("matchRegulation") && !byId("matchTeams").open,
      "Auto-refresh changed the user's disclosures");
    delete window.matchLesson.freedom;
    window.fastRevision++;
    byId("refresh").click();
    await until(() => !visible("matchResults") && !scores.children.length && !visible("matchDriverFold"),
      "Stale independent controls survived refresh");
    await playControls();
    await spectatorTeams();
  }
  async function leagueBrain() {
    const fetch = window.fetch, endpoint = window.endpoint;
    window.endpoint = { port: 44444, token: "aa111111-2222-4333-8444-555555555555" };
    const frame = {
      tick: 1, clock: 240, score: [0, 0], inputs: Array(882).fill(0), h1: Array(96).fill(0), h2: Array(96).fill(0),
      action: [.2, .4, 0, 0, 0, 1, 0, 1], policy: [.2, .3, 0, 0, 0, .8, .1, .9], value: .123, reward: -.04,
      ball: [500, 0, 100, 0, 0, 0], cars: [[0, 0, -200, 17, 1.5, 0], [1, 20, 300, 17, -1.5, 0]],
      path: [[500, 0, 100]], read: [20, 1800, .5, 1, 0, 0, 0],
    };
    const training = { version:1, generation: 123, mode: 1, driver: "autonomous", side: 0,
      source: "training", rival: "Nexto", frames: [frame] };
    let reads = 0, games = [];
    const chunks = [];
    window.fetch = async url => {
      const {pathname,searchParams}=new URL(url);
      const isTraining=pathname==="/brain/training";
      if(isTraining&&searchParams.has("games")){
        const listing=games.map(({manifest})=>manifest);
        return {ok:true,json:()=>({games:structuredClone(listing)})};
      }
      if(isTraining&&searchParams.has("game")){
        const id=Number(searchParams.get("game")),start=Number(searchParams.get("start"));
        const recording=games.find(g=>g.manifest.id===id&&g.manifest.done);
        const sample=recording?.chunk(start)??null;
        chunks.push({id,start,valid:!!sample});
        return {ok:true,json:()=>({sample:structuredClone(sample)})};
      }
      const sample = isTraining ? training :
        { ...training, source: "lan", rival: "LAN", frames: [{ ...frame, reward: null }] };
      reads++;
      if(sample.match){
        if(url.endsWith("?after="+sample.updated))return {ok:true,status:204};
        const packet=structuredClone({sample});
        return {ok:true,json:()=>packet};
      }
      return { ok: true, json: () => ({ sample: { ...sample, updated: Date.now() } }) };
    };
    byId("brainView").click();
    await until(() => reads && byId("brainStatus").textContent.includes("Waiting for league"), "League feed not requested");
    await pause(100);
    check(!visible("brainScene") && !/Nexto|champion/i.test(byId("brainHelp").textContent),
      "Archived non-league trace appeared during league training");
    training.leagueUpdate = 0;
    byId("refresh").click();
    await until(() => visible("brainScene") && byId("brainGeneration").textContent === "League update 0",
      "League baseline was shown as a legacy generation");
    check(byId("brainRival").textContent.includes("vs Nexto") && byId("brainHelp").textContent.includes("Nexto") &&
      byId("brainValue").textContent === "+0.123" &&
      byId("brainReward").textContent === "-0.0400" && byId("brainRewardLabel").textContent === "Team reward" &&
      byId("brainRewardNote").textContent.includes("immediate") && !byId("brainHelp").textContent.includes("learner"),
      "Wrong league driver, opponent or reward timing");
    layout();
    const inspect = i => {
      const grid = byId("brainInputs"), rect = grid.getBoundingClientRect();
      grid.onpointermove({clientX:rect.left+(i%42+.5)*rect.width/42, clientY:rect.top+(Math.floor(i/42)+.5)*rect.height/21});
      return byId("brainInspect").textContent;
    };
    check(inspect(113).includes("Previous skill indicator"),"Legacy Brain layout unexpectedly changed");
    training.leagueUpdate = 68;
    delete training.rival;
    training.precision = true;
    training.contactCredit = true;
    training.generation = 191;
    byId("refresh").click();
    await until(() => byId("brainGeneration").textContent === "League update 68", "Brain missed the newer GPU trace");
    check(!/Nexto|champion|undefined/i.test(byId("brainHelp").textContent + byId("brainRival").textContent),
      "A legacy clip without a rival was assigned an opponent");
    check(byId("brainRewardLabel").textContent==="Team + individual reward"&&
      byId("brainRewardNote").textContent.includes("useful touch")&&byId("brainRewardNote").textContent.includes("boost on entry")&&
      !byId("brainHelp").textContent.includes("immediate team reward"),"Brain omitted individual touch or boost credit");
    for(const [i,text] of [[113,"Ball velocity change X"],[118,"Ball spin change Z"],[119,"Ball bearing"],
      [124,"Relative ball velocity"],[125,"Teammate 1"],[174,"Rival 3"],[175,"2s trend"],[192,"Rival pressure"],
      [193,"Mid-step decision"],[196,"Car velocity change"],[197,"Match state"]])
      check(inspect(i).includes(text),"Wrong precision input label at "+i);
    training.leagueUpdate = 69;
    training.rival = "Champion";
    training.generation = 192;
    training.frames = [
      {...frame,reward:.05256,credits:[0,.04,.01256,0]},
      {...frame,tick:2,reward:4.52,credits:[4.5,0,0,.02]},
      {...frame,tick:3,reward:-.18,credits:[-.18,0,0,0]},
      {...frame,tick:4,reward:0,credits:[0,0,0,0]},
      {...frame,tick:5,reward:.283,credits:[0,0,0,0,0,.003,0,0,0,-.024,0,0,0,0,.3,0,.004]},
      {...frame,tick:6,reward:.25133,credits:[...Array(17).fill(0),.15,0,.10,0,0,0,.00133,0]},
      {...frame,tick:7,reward:.11,credits:[...Array(17).fill(0),0,.05,0,0,0,.06,0,0]},
      {...frame,tick:8,reward:.12,credits:[...Array(17).fill(0),0,0,0,.08,0,0,0,.04]},
      {...frame,tick:9,reward:.32,credits:[...Array(17).fill(0),0,0,0,0,.32,0,0,0]},
      {...frame,tick:10,reward:-.0015,credits:[...Array(8).fill(0),-.0005,...Array(16).fill(0),-.001]},
    ];
    byId("refresh").click();
    await until(()=>byId("brainGeneration").textContent==="League update 69","Missing reward breakdown trace");
    check(byId("brainRival").textContent.includes("vs Champion") &&
      byId("brainHelp").textContent.includes("league champion"), "Missing champion practice identity");
    const breakdown = index => {
      const scrub=byId("brainScrub");
      scrub.value=index;
      scrub.dispatchEvent(new Event("input"));
      return byId("brainRewardNote").textContent;
    };
    const earned=breakdown(0);
    check(visible("brainRewardNote")&&byId("brainReward").textContent==="+0.05256"&&
      earned.startsWith("Touch +0.04000 · Boost +0.01256.")&&earned.includes("before the decision")&&
      earned.includes("reward reflects its result")&&!earned.includes("Team")&&!earned.includes("Speed"),
      "Decision breakdown hid useful touch credit or included a zero component");
    check(breakdown(1).startsWith("Team +4.50000 · Speed +0.02000.")&&
      breakdown(2).startsWith("Team -0.18000.")&&breakdown(3).startsWith("No reward on this decision."),
      "Decision breakdown lost a sign or retained a previous reward");
    check(breakdown(4).startsWith("Boost pickup +0.00300 · Rotation -0.02400 · Save +0.30000 · Skill multiplier +0.00400."),
      "New per-decision reward names or signs were misaligned");
    check(breakdown(4).includes("earlier actions")&&
      breakdown(5).startsWith("Shot on target +0.15000 · Defender beaten +0.10000 · Attacking pressure +0.00133.")&&
      breakdown(6).startsWith("Forced save +0.05000 · Offensive rebound +0.06000.")&&
      breakdown(7).startsWith("Completed pass +0.08000 · Chance creation +0.04000.")&&
      breakdown(8).startsWith("Assist +0.32000.")&&breakdown(8).includes("earlier actions"),
      "Offense components or delayed credit were misaligned");
    check(breakdown(9).startsWith("Wrong side -0.00050 · Idle in net -0.00100.")&&
      byId("brainReward").textContent==="-0.00150","Positioning penalties lost their labels or signs");
    layout();
    const savedLeague=window.competitiveLesson;
    const stage=(stage,running=true,parallel=false)=>{
      window.competitiveLesson={...savedLeague,running,paused:!running,phase:running?"learning":"paused",
        replayStudy:{replayPct:100},architecture:{stage,parallel}};
      window.fastRevision++;
      byId("refresh").click();
    };
    stage("practice");
    await until(()=>byId("brainStatus").textContent==="Paused · Saved league clip",
      "Paused league sample was presented as current self-play");
    check(byId("brainHelp").textContent.includes("previous league")&&
      byId("brainGeneration").textContent==="League update 69","Old clip lost its identity");
    Object.assign(training,{architecture:"motion",hiddenWidth:128,rival:"self",leagueUpdate:70,
      contactCredit:false,frames:[0,5,10,15].map(tick=>({...frame,tick}))});
    change("brainSpeed","1");
    byId("brainPause").click();
    await until(()=>byId("brainGeneration").textContent==="Practice update 70","Missing design clip");
    check(byId("brainRival").textContent.includes("self-play")&&byId("brainDriver").textContent==="Norm · Motion"&&
      byId("brainHelp").textContent.includes("24 training replays")&&
      byId("brainRewardLabel").textContent==="Decision reward"&&
      byId("brainRewardNote").textContent.includes("simulated play"),"Incorrect design or reward identity");
    const prior=reads;
    training.leagueUpdate=71;
    byId("refresh").click();
    await until(()=>reads>prior,"New self-play clip was not polled");
    await until(()=>byId("brainTime").textContent==="1.0 / 1.0s","Self-play skipped the final frame");
    check(byId("brainGeneration").textContent==="Practice update 70","Newer self-play interrupted the current clip");
    await until(()=>byId("brainGeneration").textContent==="Practice update 71","Newer self-play never started");
    breakdown(1);
    stage("confirmation");
    await until(()=>byId("brainHelp").textContent.includes("pause during full-game tests"),
      "Brain promised new self-play during confirmation");
    stage("confirmation",true,true);
    await until(()=>byId("brainHelp").textContent.includes("24 training replays"),
      "Brain hid live practice during a parallel review");
    stage("practice",false);
    await until(()=>byId("brainStatus").textContent==="Paused · Saved self-play"&&
      byId("brainHelp").textContent.includes("Resume the network comparison"),"Paused trainer marked practice as live");
    layout();
    stage("assessment",true,true);
    window.competitiveLesson.architecture.large=true;
    window.fastRevision++;
    byId("refresh").click();
    await until(()=>byId("brainHelp").textContent.includes("earlier training"),
      "Previous design clip looked like fresh large self-play");
    Object.assign(training,{architecture:"large",hiddenWidth:512,leagueUpdate:72});
    byId("brainPause").click();
    await until(()=>byId("brainDriver").textContent==="Norm · Large","Missing large policy clip");
    check(byId("brainHelp").textContent.includes("15 seconds")&&
      byId("brainWidth1").textContent==="96 / 512"&&byId("brainWidth2").textContent==="96 / 512"&&
      byId("brainHelp").textContent.includes("five-minute matches"),"Large self-play inherited old cadence or width");
    const activity = new Uint8Array(18262);
    activity.fill(255,0,4);
    activity[288]=64;
    training.frames=[{...frame,network:btoa(String.fromCharCode(...activity))}];
    training.leagueUpdate=73;
    change("brainSpeed","live");
    byId("refresh").click();
    await until(()=>visible("brainNetwork"),"Missing full network");
    check(visible("brainHistory")&&byId("brainWidth1").textContent==="512"&&!visible("brainLayer1")&&
      byId("brainFlow").querySelectorAll("article").length===6&&
      byId("brainNetwork").querySelectorAll("canvas").length===19&&
      byId("brainAttention").textContent.includes("Ball · 100%"),"Incomplete activity maps");
    const memory=byId("brainHistory"),bounds=memory.getBoundingClientRect();
    memory.onpointermove({ clientX:bounds.left+1,clientY:bounds.top+1 });
    memory.click();
    check(byId("brainInspect").textContent.includes("Pinned")&&
          byId("brainNetworkRead").textContent.includes("2.13s ago"),"Motion history inspection failed");
    byId("brainFirst").click();
    check(byId("brainNetwork").getBoundingClientRect().top<byId("brainField").getBoundingClientRect().top,
      "Network-first order ignored");
    const expand=byId("brainPools").querySelector("button");
    expand.click();
    check(expand.getAttribute("aria-expanded")==="true","Could not expand attention channels");
    layout();
    expand.click();
    const planning = new Uint8Array(756);
    planning[0]=255;
    training.frames=[{...training.frames[0],planning:btoa(String.fromCharCode(...planning))}];
    training.leagueUpdate++;
    training.updated=Date.now()+1;
    byId("refresh").click();
    await until(()=>visible("brainPlan")&&visible("brainPlanAux"),"Missing plan and auxiliary outputs");
    check(byId("brainParameterCount").textContent==="4,784,038"&&
          byId("brainPlanFlow").querySelectorAll("canvas").length===6,"Incomplete planning network");
    const planMap=byId("brainPlanFlow").querySelector("canvas"),box=planMap.getBoundingClientRect();
    planMap.onpointermove({clientX:box.left+1,clientY:box.top+1});
    check(byId("brainPlanRead").textContent.includes("100 ms")&&byId("brainPlanRead").textContent.includes("100.0%"),
          "Mislabeled planning network");
    layout();
    const when=byId("brainScrub").value, graph=byId("brainGraph");
    byId("brainConnections").click();
    check(visible("brainLinked")&&!visible("brainNetwork")&&
      graph.querySelectorAll(".neuron").length>40&&graph.querySelectorAll("line").length>100&&
      graph.textContent.includes("Hidden 4")&&graph.textContent.includes("Plan")&&
      graph.textContent.includes("Powerslide"),"Missing connected network");
    const neuron=graph.querySelector(".neuron");
    neuron.dispatchEvent(new MouseEvent("click",{bubbles:true}));
    check(neuron.getAttribute("aria-pressed")==="true"&&byId("brainLinkInspect").textContent.includes("Pinned")&&
          graph.querySelector("[inactive]")&&graph.querySelector('line[stroke="#eff7ff"]'),"Connections did not highlight");
    layout();
    byId("brainLinkReset").click();
    byId("brainMaps").click();
    check(!visible("brainLinked")&&visible("brainNetwork")&&when===byId("brainScrub").value&&
          !graph.querySelector("[inactive]"),"Display toggle changed the playback or left a stale highlight");
    const context = new Uint8Array(1296);
    context.fill(255,8,12);
    context[16]=64;
    context[784]=64;
    const v2 = training.frames[0];
    const proposal={choice:1,updates:999,learned:{ready:true,updates:58,groups:771},
      network:btoa(String.fromCharCode(...new Uint8Array(3453).fill(64))),
      tacticalActivity:[192,384,124].map(n=>btoa(String.fromCharCode(...new Uint8Array(n).fill(64)))),
      interactions:{version:1,updates:57,network:btoa(String.fromCharCode(...new Uint8Array(2304).fill(32))),
        players:[[.5,.15,.21,.03,.04,.3],[.4,.1,0,.1,.33,.5]],
        futures:[.2,.3,.5].map((p,i)=>({p,path:[[100,200,90],[310,250,110],[800,900,100*i]]}))},
      options:Array.from({length:8},(_,i)=>{
        const path=[[0,0,0],[i*200,0,0],[0,0,0]];
        return {kind:i?"learned":"driver",action:v2.action,score:i,ball:path,car:path,touch:[1,0,0,0],
          blend:i===1?[.3,.5,.2]:i===2?[.65,.2,.15]:undefined,
          impact:{touch:[.1,.7,0,.2],ms:371,velocity:[0,1000,0]},
          tactics:i?{updates:420,horizons:[1,2,3,4].map(h=>({ms:h*1000,car:[0,100,230],ball:[0,200,400*h],
            carError:15,ballError:200,first:[.3,.3,0,.4],second:[.6,.3,0,.1],possession:[.7,.2,.1],
            goal:[.8-i*.01,i*.01,.2],opponents:[[.1,.3,.6]]}))}:undefined,
          forecast:{gain:0,sigma:.1,others:[{ally:false,start:[0,0,0],path,error:[20,30,40]}],
            ballError:[20,30,40],carError:[5,6,7]}};
      })};
    training.frames=[{...v2,memory:btoa(String.fromCharCode(...context)),shadow:proposal}];
    training.leagueUpdate++;
    training.updated=Date.now()+1;
    byId("refresh").click();
    await until(()=>visible("brainContext"),"Missing play memory");
    check(visible("brainWorldUnit")&&byId("brainWorldFlow").querySelectorAll("canvas").length===16&&
      visible("brainBlendScope")&&byId("brainBlendScope").textContent.includes("451-parameter")&&
      byId("brainBallMix").textContent==="Ball forecast at 1 s · With controls 30% · Without controls 50% · Physics 20%"&&
      byId("brainContactChance").textContent.includes("90%")&&byId("brainContactExit").textContent.includes("371 ms")&&
      byId("brainResponse").textContent.includes("200 uu"),"Missing live first hit, response or advisory activity");
    const worldCell=byId("brainWorldFlow").querySelector("canvas"),area=worldCell.getBoundingClientRect();
    worldCell.onpointermove({clientX:area.left+1,clientY:area.top+1});
    check(byId("brainWorldRead").textContent.includes("+1.016"),"World activation offset mismatch");
    const branch=byId("brainFutures").children[2],circuit=byId("brainInteractionFlow").querySelectorAll("canvas");
    check(visible("brainInteractions")&&visible("brainInteractionUnit")&&branch.textContent==="R150%"&&
      circuit.length===8&&byId("brainInteractionScope").textContent.includes("2,304"),"Missing live interaction view");
    const odds=circuit[7],oddsBounds=odds.getBoundingClientRect();
    odds.onpointermove({clientX:oddsBounds.left+1,clientY:oddsBounds.top+1});
    check(byId("brainWorldRead").textContent.includes("No touch · Probability")&&
      byId("brainWorldRead").textContent.includes("+0.337"),"Interaction activation offset mismatch");
    const outcome=byId("brainTactics"),outlookMaps=byId("brainTacticFlow").querySelectorAll("canvas");
    check(visible("brainTactics")&&outlookMaps.length===3&&visible("brainTacticUnit")&&
      byId("brainTacticSummary").textContent==="Score 1% · Concede 20%","Missing forecast for planner pick");
    const outputs=outlookMaps[2],outputBounds=outputs.getBoundingClientRect();
    outputs.onpointermove({clientX:outputBounds.left+1,clientY:outputBounds.top+1});
    check(byId("brainWorldRead").textContent.includes("1 s · Car X")&&
      byId("brainWorldRead").textContent.includes("+1.016"),"Outlook activation offset mismatch");
    outcome.querySelector("summary").click();
    byId("brainAhead").children[2].click();
    byId("brainLongPath").click();
    check(byId("brainPathTimes").textContent.includes("1 → 2 → 3 s")&&byId("brainTacticError").textContent.includes("1,200 / 200")&&
      byId("brainOutlook").textContent.includes("Pulling away 60%"),"Incorrect tactical deadline or rival response");
    layout();
    byId("brainLongPath").click();
    branch.click();
    check(byId("brainBranch").textContent.includes("90 → 110 → 200")&&branch.getAttribute("aria-pressed")==="true",
      "Conditional path missing from first-touch comparison");
    byId("brainInteractions").querySelector("summary").click();
    check([...byId("brainBehavior").querySelectorAll("tbody tr")[1].cells].map(c=>c.textContent).join("|")===
      "R1|40%|10%|0%|10%|33%","Incorrect rival behavior forecasts");
    layout();
    byId("brainChoices").children[2].click();
    check(!visible("brainInteractions")&&byId("brainTacticSummary").textContent.includes("Score 2%")&&
      byId("brainBallMix").textContent.includes("With controls 65%")&&
      byId("brainResponse").textContent.includes("400 uu")&&byId("brainWorldPick").textContent.includes("2 of 8"),
      "Preview changed the original model pick or lost rival response");
    byId("brainChoices").children[0].click();
    check(!visible("brainBallMix")&&!visible("brainTactics"),"Legacy play inherited another option’s forecasts");
    check(byId("brainParameterCount").textContent==="4,854,374" &&
      byId("brainContextAttention").textContent.includes("25 s · 100%") &&
      byId("brainContextFlow").querySelectorAll("canvas").length===4 &&
      byId("brainPools").querySelectorAll("article").length===4, "Incomplete memory attention maps");
    const memoryMaps=byId("brainContextFlow").querySelectorAll("canvas");
    for (const [index,title] of [[0,"2 s · X"],[3,"Memory adjustment"]]) {
      const map=memoryMaps[index],box=map.getBoundingClientRect();
      map.onpointermove({clientX:box.left+1,clientY:box.top+1});
      check(byId("brainNetworkRead").textContent.includes(title) &&
        byId("brainNetworkRead").textContent.includes("+1.016"),"Misaligned memory activity on "+title);
    }
    layout();
    byId("brainConnections").click();
    check(graph.textContent.includes("World model")&&graph.textContent.includes("Redirect")&&
      graph.textContent.includes("Memory 25 s") && graph.textContent.includes("Memory Match") &&
      graph.textContent.includes("Attention")&&graph.textContent.includes("Player interactions")&&
      graph.textContent.includes("Collision")&&graph.textContent.includes("Touch odds")&&
      graph.textContent.includes("Four-second outlook")&&byId("brainLinkScope").textContent.includes("933,037")&&
      byId("brainLinkScope").textContent.includes("4,854,374"),
      "Missing play memory in the connected network");
    check(graph.getBBox().y+graph.getBBox().height<=graph.viewBox.baseVal.height,
      "Interaction rows clipped by the connected network");
    byId("brainOrdered").click();
    check(byId("brainBlockStages").textContent.includes("Outlook"),"Full map missing the tactical signals");
    byId("brainMaps").click();
    training.frames=[v2];
    training.leagueUpdate++;
    training.updated=Date.now()+1;
    byId("refresh").click();
    await until(()=>!visible("brainContext"),"Prior driver inherited play memory");
    check(!visible("brainWorldUnit")&&!visible("brainInteractionUnit")&&!visible("brainShadow")&&!visible("brainContextChannels")&&!visible("brainContextAttention")&&
      byId("brainParameterCount").textContent==="4,784,038","Legacy driver retained v3 memory");
    byId("brainFirst").click();
    const priorAuto=auto.checked, game=Date.now();
    auto.checked=true;
    const segment=async(id,start,before,score,done=false,extra={},length=5)=>{
      const requests=reads;
      training.leagueUpdate++;
      training.updated=Date.now()+1;
      training.match={id,start,score,done};
      training.frames=Array.from({length},(_,tick)=>({...v2,tick,score:before,...extra,
        leagueUpdate:training.leagueUpdate-(tick<length-96?1:0)}));
      byId("refresh").click();
      await until(()=>reads>requests,"Next simulated segment not requested");
      await pause(50);
      return "Practice update "+training.leagueUpdate;
    };
    const nowPlaying=()=>byId("brainGeneration").textContent;
    const first=await segment(game,63,[0,0],[1,0],false,{},225);
    await until(()=>byId("brainTime").textContent.endsWith(" / 15.0s"),"Missing 15-second self-play clip");
    check(byId("brainHelp").textContent.includes("Live pace · 1× game speed")&&
      nowPlaying()==="Practice update "+(training.leagueUpdate-1)&&
      !byId("brainRewardNote").textContent.includes("replay"),"Clip inherited old labels or showed a later update");
    breakdown(220);
    if(checkSpectator){
      byId("brainDepth").click();
      await until(()=>visible("brainView3d")&&!visible("brainField")&&byId("brainFocus").options.length>0,
        "3D camera failed to initialize");
      check(byId("brainCameraNote").textContent.includes("Heading only"),"Legacy clip invented roll");
      // Keep the entire car and ball in frame on vertical aerials and
      // when the camera holds its heading through a close pass.
      for(const [ahead,dz] of [[0,1860],[0,-1775],[-350,80],[200,750],[2000,0]]){
        for(const zoom of [.36,1,6]){
          const {range,lift,tilt}=window.NormSpectator.ballFraming(ahead,dz,zoom);
          for(const [x,z,radius] of [[range,-lift,75],[range+ahead,dz-lift,91.25]]){
            const angle=Math.abs(Math.atan2(z,x)-tilt)+Math.asin(radius/Math.hypot(x,z));
            check(angle<=31*Math.PI/180,"Ball cam clipped the play at height "+dz);
          }
        }
      }
      for(const camera of ["chase","broadcast","orbit","ball"])change("brainCamera",camera);
      byId("brainNear").click();
      byId("brainResetCamera").click();
      check(visible("brainView3d")&&byId("brainCameraScrub").value==="220"&&
        byId("brainPause").textContent==="Resume","Switching cameras moved playback");
      byId("brainFlat").click();
      check(visible("brainField")&&!visible("brainView3d"),"Overhead map was lost");
    }
    check(nowPlaying()===first&&byId("brainNetworkTime").textContent.startsWith("Main decision 283 "),
      "Scrubbing lost the offset or showed the wrong learner update");
    await segment(game+1,0,[0,0],[0,0]);
    // Different fields can finish collecting in a different order from when
    // they started. The freshest complete clip wins even with an older ID.
    const demo=await segment(game-1,5,[1,0],[1,1],false,{cars:[[0,0,0,0,0,1],frame.cars[1]]});
    check(nowPlaying()===first&&byId("brainPause").textContent==="Resume","New clip interrupted a paused segment");
    byId("brainPause").click();
    await until(()=>byId("brainScrub").value==="224","A fresh clip interrupted playback");
    check(nowPlaying()===first&&byId("brainUs").textContent==="1","The final goal went missing");
    await until(()=>nowPlaying()===demo,"Did not autoplay the freshest available clip");
    const started=performance.now();
    check(byId("brainSituation").textContent==="Demolished"&&byId("brainUs").textContent==="1"&&
      byId("brainNetworkTime").textContent.startsWith("Main decision "+(5+Number(byId("brainScrub").value))+" "),
      "Demo or decision offset missing");
    await until(()=>byId("brainStatus").textContent==="Replaying clip","Stopped instead of replaying the available clip");
    const duration=performance.now()-started;
    check(duration>=250&&duration<=500,"Expected five decisions at game speed, saw "+duration+" ms");
    const overtime=await segment(game+2,10,[1,1],[1,2],true,{clock:0,overtime:true});
    await until(()=>nowPlaying()===overtime,"Failed to switch to new clip after a repeat");
    check(byId("brainClock").textContent==="OT","Overtime shown as game over");
    await until(()=>byId("brainClock").textContent==="Final","Missing terminal scoreboard");
    await pause(500);
    check(nowPlaying()===overtime&&byId("brainUs").textContent==="1"&&byId("brainThem").textContent==="2"&&
      byId("brainStatus").textContent==="Match complete","The last goal or final score was skipped");
    const nextGame=await segment(game+3,0,[0,0],[0,0]);
    await until(()=>nowPlaying()===nextGame,"No automatic handoff after the match ended");
    check(byId("brainUs").textContent==="0"&&byId("brainThem").textContent==="0","New match inherited the prior score");
    // Build only the requested window of a full five-minute recording with
    // a second of overtime. The first batch starts partway through a rollout.
    function recording(id,update){
      const length=4515,starts=[0];
      for(let i=31;i<length;i+=96)starts.push(i);
      const manifest={id,mode:1,side:0,updated:Date.now(),length,score:[1,2],done:true,starts};
      const scoreAt=i=>i===length?[1,2]:i>=4500?[1,1]:i>=31?[1,0]:[0,0];
      return {manifest,chunk(start){
        const part=starts.indexOf(start);
        if(part<0)return null;
        const end=starts[part+1]??length,leagueUpdate=update+part;
        return {...training,leagueUpdate,generation:123+leagueUpdate,
          updated:manifest.updated-(starts.length-1-part)*1000,
          match:{id,start,score:scoreAt(end),done:end===length},
          frames:Array.from({length:end-start},(_,tick)=>({...v2,tick,leagueUpdate,
            clock:Math.max(0,300-(start+tick)/15),overtime:start+tick>=4500,score:scoreAt(start+tick)}))};
      }};
    }
    check(visible("brainReplayMode")&&byId("brainReplayMode").value==="full",
      "Full matches should be the default for GPU self-play");
    const movie=recording(game+4,700),building=recording(game+5,800);
    Object.assign(building.manifest,{length:31,starts:[0],score:[1,0],done:false});
    games=[movie,building];
    byId("refresh").click();
    const timeline=byId("brainScrub");
    await until(()=>timeline.max==="4514"&&nowPlaying()==="Practice update 700",
      "Available full match did not replace the clip after playback");
    breakdown(28);
    check(byId("brainTime").textContent==="1.9 / 301.0s"&&/full match/i.test(byId("brainHelp").textContent)&&
      byId("brainUs").textContent==="0"&&byId("brainNetworkTime").textContent.startsWith("Main decision 28 "),
      "Full-game controls showed a chunk length, a future goal or a local decision");
    const replacement=recording(game+6,900);
    games.unshift(replacement);
    byId("refresh").click();
    await pause(600);
    check(timeline.value==="28"&&nowPlaying()==="Practice update 700"&&byId("brainPause").textContent==="Resume",
      "A newer recording interrupted a paused match");
    check(visible("brainLatest")&&byId("brainHelp").textContent.includes("queued"),
      "The newer match was not offered while paused");
    byId("brainPause").click();
    await until(()=>nowPlaying()==="Practice update 701","Autoplay did not cross the first recording boundary");
    check(Number(timeline.value)>=31&&byId("brainUs").textContent==="1"&&
      byId("brainNetworkTime").textContent.startsWith("Main decision "+timeline.value+" "),
      "Crossing a batch lost the goal or reset the match clock");
    breakdown(4508);
    await until(()=>byId("brainClock").textContent==="OT"&&
      byId("brainNetworkTime").textContent.startsWith("Main decision "+(4508).toLocaleString()+" "),"Could not seek to overtime");
    check(byId("brainTime").textContent==="300.5 / 301.0s"&&byId("brainThem").textContent==="1"&&
      byId("brainPause").textContent==="Resume","A cross-chunk seek resumed play or revealed the winner early");
    check(chunks.every(c=>c.valid)&&new Set(chunks.map(c=>c.start)).size<10,
      "Viewer requested an incomplete game, invalid chunk or the entire recording");
    byId("brainPause").click();
    await until(()=>byId("brainClock").textContent==="Final","Full match skipped the overtime result");
    check(timeline.value==="4514"&&byId("brainUs").textContent==="1"&&byId("brainThem").textContent==="2",
      "Final decision or winning score did not survive a full match");
    await until(()=>nowPlaying()==="Practice update 900","Next completed game did not autoplay after the final");
    check(byId("brainUs").textContent==="0"&&byId("brainThem").textContent==="0",
      "Next recording inherited the previous winner");
    // Older recordings can remain cached for an hour and a different
    // viewer can keep them leased. Never loop backwards through them.
    const old=recording(game+9,500);
    old.manifest.updated=movie.manifest.updated-3600000;
    games.unshift(old);
    breakdown(4514);
    await until(()=>byId("brainClock").textContent==="Final","Could not inspect the second final score");
    byId("brainPause").click();
    await until(()=>byId("brainStatus").textContent==="Waiting for a new full match",
      "Replayed an older game instead of waiting for a new completion");
    await pause(1200);
    check(byId("brainHelp").textContent.includes("Recording")&&byId("brainPause").textContent==="Replay"&&
      !visible("brainLatest")&&timeline.value==="4514"&&!chunks.some(c=>c.id===game+9),
      "Idle polling replayed a previous match or lost the final score");
    // An older kickoff may reach the final later. Pick completion time
    // even if the listing arrives unsorted and two matches finish at once.
    const fresh=recording(game+7,950),newest=recording(game+2,975);
    fresh.manifest.updated-=1;
    games.push(fresh,newest);
    await until(()=>nowPlaying()==="Practice update 975","A later completion did not wake the waiting viewer");
    check(!chunks.some(c=>c.id===game+7),"A stale queued match won over the newest final");
    byId("brainPause").click();
    games.push(recording(game+10,980));
    byId("refresh").click();
    await until(()=>visible("brainLatest"),"Cannot jump to a newer recording");
    byId("brainLatest").click();
    await until(()=>nowPlaying()==="Practice update 980"&&byId("brainPause").textContent==="Pause",
      "Jumping to the newest complete recording left playback paused");
    games=[];
    layout();
    auto.checked=priorAuto;
    delete training.match;
    training.frames=[frame];
    Object.assign(training,{architecture:"motion",hiddenWidth:128,leagueUpdate:71});
    change("brainSpeed","2");
    window.competitiveLesson=savedLeague;
    window.fastRevision++;
    byId("refresh").click();
    await until(()=>byId("brainTraining").textContent==="League training","Saved league did not restore");
    byId("brainLan").click();
    await until(() => visible("brainScene") && byId("brainRival").textContent.includes("on LAN"), "League blocked LAN traces");
    check(!visible("brainNetwork")&&!visible("brainHistory"),"Old network stayed visible on a different driver");
    check(byId("brainDriver").textContent==="Norm · Motion"&&visible("brainWidthNote")&&
      byId("brainWidth1").textContent==="96 / 128"&&byId("brainWidth2").textContent==="96 / 128",
      "Brain mislabeled a wider network as a 96-unit driver");
    layout();
    check(!visible("brainRewardBox") && !byId("brainRewardNote").textContent && !byId("brainGeneration").textContent.includes("League") &&
      !/learner|champion/i.test(byId("brainHelp").textContent), "LAN inherited league or legacy learner details");
    delete training.leagueUpdate;
    byId("brainTraining").click();
    await until(() => byId("brainStatus").textContent.includes("Waiting for league"), "LAN trace survived source switch");
    check(!visible("brainScene"), "Stale training data reused after LAN");
    window.fetch = fetch;
    window.endpoint = endpoint;
  }
  async function spectatorTeams() {
    const teams = byId("matchTeams"), scan = byId("lanScan"), save = byId("lanSave");
    const blue = byId("lanBlueBot"), orange = byId("lanOrangeBot");
    const nexto = "b-1111111111111111", other = "b-2222222222222222", solo = "b-3333333333333333";
    const replies = { blue: "norm", orange: "norm", host: false, normAvailable: true, active: null,
      bots: [{ id: nexto, name: "Nexto", sizes: [1, 2, 3] }, { id: other, name: "Doubles bot", sizes: [2] },
        { id: solo, name: "Solo bot", sizes: [1] }], generations: [{ generation: 123, sizes: [2] }] };
    const calls = [];
    window.fetch = async (url, options) => {
      const route = new URL(url).pathname;
      calls.push(route);
      if (route.startsWith("/lan/save/")) [, , , replies.blue, replies.orange, replies.controlMode] = route.split("/");
      return { ok: true, json: () => structuredClone(replies) };
    };
    check(!teams.open && !visible("lan") && visible("matchPlayStart"), "Spectator controls displaced play");
    teams.querySelector("summary").click();
    await until(() => visible("lan") && !blue.disabled, "Missing embedded team picker");
    check(byId("lanTitle").textContent === "Next LAN match" && visible("lanFillGuide") && !visible("lanWatchGuide") &&
      byId("lanFillGuide").textContent.includes("Each team's selected bot fills its open slots"),
      "LAN team settings still describe spectator play only");
    check(calls.join() === "/lan/list" && !visible("studyTabs") && !visible("watch") && !visible("lanBlueModel") &&
      byId("lanOrangeModel").options.length === 1 && blue.value === "norm" && orange.value === "norm" &&
      byId("lanBlueInfo").textContent.includes("latest saved Phase 2") && byId("lanHost").textContent.includes("Play Rocket League"),
      "Legacy models, controls or setup leaked into Phase 2");
    byId("lanNexto").click();
    byId("lanSwap").click();
    check(blue.value === nexto && orange.value === "norm" && !save.disabled, "Nexto preset or swap failed");
    change("lanOrangeBot", other);
    change("lanBlueBot", solo);
    check(save.disabled && byId("lanMessage").textContent.includes("no match size"), "Incompatible teams permitted");
    change("lanBlueBot", nexto);
    replies.host = true;
    replies.active = { size: 2, blue: "Norm · Gen 92", orange: "Nexto" };
    scan.click();
    await until(() => !scan.disabled, "Could not refresh the Phase 2 lineup");
    check(blue.value === nexto && orange.value === other && byId("lanActive").textContent.includes("Norm · Gen 92") &&
      !save.disabled && !calls.some(route => route.startsWith("/lan/save/")), "Refresh changed the active lineup or lost edits");
    save.click();
    await until(() => !scan.disabled, "Could not save two external bots");
    check(calls.at(-1) === "/lan/save/" + nexto + "/" + other && save.disabled &&
      byId("lanSaved").textContent.includes("Blue Nexto / Orange Doubles bot"), "Saved the wrong spectator teams");
    replies.active = { size: 2, blue: "Nexto", orange: "Doubles bot" };
    replies.normAvailable = false;
    replies.generations = [];
    window.matchLesson = { ...window.matchLesson, play: { phase: "playing", generation: 0 } };
    window.fastRevision++;
    byId("refresh").click();
    await until(() => byId("matchPlayState").textContent === "Bots playing" && !scan.disabled &&
      byId("lanActive").textContent.includes("Doubles bot"), "External-only roster showed a Norm generation");
    byId("lanReset").click();
    check(blue.value === "norm" && orange.value === "norm" && byId("lanBlueInfo").textContent.includes("Waiting for a Phase 2 model") &&
      !byId("aiStop").disabled && !byId("matchPlayStop").disabled, "Missing readiness warning or independent controls");
    const driver = byId("lanControlMode");
    Object.assign(replies, { normAvailable: true, championUpdate: 0 });
    scan.click();
    await until(() => !scan.disabled && driver.value === "champion", "Did not default to the league champion");
    check(!driver.disabled && driver.selectedOptions[0].textContent === "Latest league champion #0",
      "Baseline champion did not appear in the picker");
    check(driver.querySelector('[value="league"]').disabled, "An absent learner could be selected");
    replies.leagueUpdate = 103;
    scan.click();
    await until(() => !scan.disabled, "Could not refresh the learner");
    check(driver.value === "champion", "Publishing a learner displaced the default champion");
    change("lanControlMode", "league");
    save.click();
    await until(() => !scan.disabled, "Could not save the current league learner");
    check(calls.at(-1) === "/lan/save/norm/norm/league" && driver.value === "league" &&
      byId("lanSaved").textContent.includes("Latest league learner #103"), "League learner was confused with legacy");
    replies.leagueUpdate = 120;
    window.matchLesson = { ...window.matchLesson, play: { phase: "playing", generation: 203, controlMode: "league", controlUpdates: 103 } };
    window.fastRevision++;
    byId("refresh").click();
    scan.click();
    await until(() => !scan.disabled && byId("matchPlayState").textContent === "Playing · League learner #103" &&
      driver.selectedOptions[0].textContent === "Latest league learner #120", "Next save displaced the playing learner");
    change("lanControlMode", "learner");
    save.click();
    await until(() => !scan.disabled, "Could not save the legacy driver");
    check(calls.at(-1) === "/lan/save/norm/norm/learner" && driver.value === "learner" &&
      byId("lanSaved").textContent.includes("Legacy match learner"), "Explicit legacy driver was replaced");
    replies.championUpdate = 21;
    scan.click();
    await until(() => !scan.disabled, "Could not refresh the champion");
    check(driver.value === "learner", "Promotion changed the selected legacy driver");
    byId("lanReset").click();
    check(driver.value === "champion" && driver.selectedOptions[0].textContent.endsWith("#21") && !save.disabled,
      "Reset did not pick the newest champion");
    save.click();
    await until(() => !scan.disabled, "Could not save the champion");
    check(calls.at(-1) === "/lan/save/norm/norm/champion" && byId("lanSaved").textContent.includes("champion #21"),
      "Wrong driver saved after reset");
    window.matchLesson = { ...window.matchLesson, play: { phase: "playing", generation: 100, controlMode: "champion", controlUpdates: 0 } };
    window.fastRevision++;
    byId("refresh").click();
    await until(() => byId("matchPlayState").textContent === "Playing · League champion #0",
      "Live play confused the loaded champion with the next champion or a legacy generation");
    layout();
    teams.querySelector("summary").click();
    await until(() => !visible("lan"), "LAN picker never closed");
  }
  async function playControls() {
    const start = byId("matchPlayStart"), stop = byId("matchPlayStop"), state = byId("matchPlayState");
    const error = byId("matchPlayError"), calls = [];
    check(!auto.checked && visible("matchPlay") && !visible("studyTabs") && !visible("lan") &&
      !start.disabled && stop.disabled && start.textContent === "Play Rocket League" &&
      byId("matchPlayGuide").textContent.includes("Host a LAN Soccar match on this PC with bots off") &&
      byId("matchPlayGuide").textContent.includes("fill all open slots up to 3v3") &&
      byId("matchPlayGuide").textContent.includes("both teams empty for 30 seconds"),
      "LAN play restored old tabs, omitted hosting steps or started automatically");
    window.endpoint = { port: 45670, token: "aa111111-2222-4333-8444-555555555555" };
    window.fetch = async (url, options) => {
      calls.push({ url, options });
      if (calls.length > 2) return { ok: false, json: () => ({ error: "private text" }) };
      window.matchLesson = { ...window.matchLesson, play: calls.length === 1 ? { phase: "waiting", generation: 92 } : undefined };
      window.fastRevision++;
      return { ok: true, json: () => ({ state: calls.length === 1 ? "starting" : "stopping" }) };
    };
    start.click();
    start.click();
    check(start.disabled && stop.disabled && !byId("aiStop").disabled && state.textContent.includes("Starting"),
      "Play command blocked independent training controls or allowed duplicates");
    await until(() => !stop.disabled && state.textContent.includes("Waiting for Rocket League"), "Missing play confirmation");
    check(!start.disabled, "Could not reopen Rocket League while the watcher was waiting");
    for (const [phase, label] of [["connected", "Connected to RLBot"], ["playing", "Playing"]]) {
      window.matchLesson = { ...window.matchLesson, play: { phase, generation: 92 } };
      window.fastRevision++;
      byId("refresh").click();
      await until(() => state.textContent === label + " · G92", "LAN state or generation confused with training");
      check(start.disabled && byId("matchTotals").textContent.includes("Generation97") && !byId("aiStop").disabled,
        "LAN play changed active match training");
    }
    layout();
    stop.click();
    await until(() => !start.disabled && state.textContent.includes("Watcher off"), "LAN watcher did not stop");
    check(calls.length === 2 && !byId("aiStop").disabled && !auto.checked, "LAN actions changed training or preferences");
    for (const [i, { url, options }] of calls.entries()) {
      check(url === "http://127.0.0.1:45670/play/" + (i ? "stop" : "start") && options.method === "POST" &&
        options.headers["X-Norm-Token"] === window.endpoint.token && !options.body &&
        options.redirect === "error" && options.credentials === "omit", "Unsafe LAN play command");
    }
    start.click();
    await until(() => error.textContent.includes("Steam"), "No LAN startup help");
    check(!error.textContent.includes("private") && !start.disabled && stop.disabled, "Unsafe LAN play failure");
  }
  async function trainingControls() {
    const start = byId("aiStart"), stop = byId("aiStop"), state = byId("aiTrainingState"), error = byId("aiTrainingError");
    check(!auto.checked && !window.controlLoads, "Training controls should only connect on demand");
    check(start.disabled && !stop.disabled && state.textContent === "Both trainers running", "Wrong running state");
    check(byId("aiTrainingScope").textContent.includes("replay learning and local study") &&
      byId("aiTrainingButtons").getAttribute("aria-describedby") === "aiTrainingScope", "Control scope is unclear");
    const calls = [];
    window.fetch = async (url, options) => {
      calls.push({ url, options });
      if (calls.length > 2) return { ok: false, json: () => ({ error: "private text" }) };
      return { ok: true, json: () => ({ state: calls.length === 1 ? "stopping" : "starting" }) };
    };
    // No controller running. A missing or malformed descriptor cannot trigger a POST.
    stop.click();
    await until(() => error.textContent.includes("Start Norm Practice"), "Missing offline control instructions");
    window.endpoint = { port: "1234/other", token: "11111111-2222-4333-8444-555555555555" };
    stop.click();
    await until(() => error.textContent.includes("Start Norm Practice"), "Did not reject invalid local port");
    check(!calls.length && !window.NORM_TRAINING && !stop.disabled, "Offline action leaked credentials or stayed busy");
    window.endpoint.port = 43210;
    window.fastRevision = 20;
    window.trainingSnapshot = { paused: true, stopping: true };
    stop.click();
    stop.click();
    check(stop.disabled && start.disabled, "Allowed concurrent commands");
    await until(() => byId("aiWatching").textContent.includes("stopping"), "Did not refresh after Stop");
    check(byId("enabled").textContent === "Study paused" && !visible("aiContinuous"), "Paused study still marked active");
    check(state.textContent.includes("checkpoint") && start.disabled && stop.disabled, "Stop did not wait for checkpoint");
    window.fastRevision++;
    window.trainingSnapshot = { paused: true, stopping: false, continuous: false, watching: false };
    await until(() => !start.disabled, "Stop was not confirmed with auto-refresh disabled");
    check(stop.disabled && state.textContent === "Training stopped", "Wrong stopped state");
    check(byId("aiNeuralStatus").textContent.startsWith("Paused") && !visible("aiContinuous"),
      "Stop did not show the neural and simulation trainers paused together");
    check(byId("aiNeuralApproved").textContent.includes("Approved · Gen 6") &&
      !byId("aiNeuralTotals").textContent.includes("per second"), "Paused trainer lost its saved metrics or showed live throughput");
    // Watcher restarted with a fresh port and token while this dashboard stayed open.
    const old = window.endpoint;
    window.endpoint = { port: 43211, token: "aa111111-2222-4333-8444-555555555555" };
    window.fastRevision++;
    window.trainingSnapshot = { paused: false, stopping: false, continuous: true, watching: true };
    start.click();
    check(state.textContent.includes("Starting"), "No Start feedback");
    await until(() => !stop.disabled, "Could not resume training after watcher restart");
    check(!error.textContent && start.disabled && state.textContent === "Both trainers running", "Start was not confirmed");
    check(byId("aiNeuralStatus").textContent.startsWith("Learning") && !visible("aiNeuralHelp"),
      "Neural status did not resume with simulation");
    check(byId("enabled").textContent === "Study enabled" && visible("aiContinuous"), "Paused flag stayed stale");
    check(calls.length === 2 && window.controlLoads === 4 && !auto.checked, "Extra requests or changed opt-out");
    for (const [i, descriptor] of [old, window.endpoint].entries()) {
      const { url, options } = calls[i];
      check(url === "http://127.0.0.1:" + descriptor.port + (i ? "/start" : "/stop"), "Wrong control URL");
      check(options.method === "POST" && options.headers["X-Norm-Token"] === descriptor.token && !options.body &&
        options.redirect === "error" && options.credentials === "omit", "Unsafe control request");
    }
    stop.click();
    await until(() => error.textContent.includes("practice logs"), "Missing action failure");
    check(!error.textContent.includes("private text") && !stop.disabled && !window.NORM_TRAINING, "Unsafe error handling");
    const polls = window.polls;
    await pause(2500);
    check(polls === window.polls && window.controlLoads === 5, "Controls kept polling after confirmation");
  }
  try {
    if (location.hash === "#practice") {
      const visit = async (id) => {
        document.querySelector('a[href="#' + id + '"]').click();
        await until(() => visible(id), "Did not switch to " + id);
      };
      check(visible("practice") && auto.checked === firstVisit, "Wrong direct Practice AI refresh setting");
      check(!visible("aiVersionBody"), "Claimed versions before the first report");
      check(!visible("aiNeuralDetails") && byId("aiNeuralStatus").textContent.includes("Awaiting"), "Invented trainer data");
      check(byId("aiTrainingState").textContent === "Rule-based trainer running" &&
        byId("aiNeuralHelp").textContent.includes("Start Norm Practice") && visible("aiNeuralHelp"),
        "An unconfirmed neural trainer appeared active or lacked setup guidance");
      check(byId("aiGenResult").querySelector(".quiet"), "Empty history invented results");
      check(byId("refreshLabel").textContent.includes("every second"), "Wrong Practice AI frequency");
      const saved = byId("updated").textContent, node = byId("replays").firstChild;
      const changes = () => byId("aiUse").querySelector("dd.mint").textContent;
      await pause(900);
      check(!window.polls, "Practice polled before one second");
      await pause(300);
      check((window.polls || 0) === (firstVisit ? 1 : 0), "Unexpected direct Practice AI refresh");
      check(window.fixtureRevision === 1 && byId("replays").firstChild === node, "Reloaded full study for a poll");
      if (firstVisit) {
        check(changes() === "2" && byId("updated").textContent !== saved, "Missing live timestamp or count");
        check(byId("aiNeuralStatus").textContent === "Warming up · GPU" &&
          byId("aiNeuralTotals").querySelectorAll("dd")[2].textContent === "—", "Missing warmup or invented input score");
        check(byId("aiNeuralTiming").hidden, "Legacy neural report invented timings");
        check(byId("aiNeuralLibrary").hidden, "Legacy report invented library training");
        check(byId("aiGPUPractice").hidden && byId("aiGPUTeam").hidden, "Legacy neural report invented GPU practice");
        check(byId("aiBuilds").textContent.includes("Unknown"), "Older driver guessed a version");
        check(byId("aiSpawnList").childElementCount === 1, "Unconfirmed components claimed as updates");
        check(byId("aiSpawnList").textContent.includes("dashboard"), "Confirmed legacy update missing");
        check(byId("aiModelList").textContent.includes("Unconfirmed"), "No legacy model warning");
        check(byId("aiBatch").textContent.includes("Benchmarking · 2v2, 3v3 up to 6 workers"), "Wrong remaining benchmark modes");
        check(byId("aiBatch").textContent.includes("432 of 576 test plays across modes"), "Wrong parallel test progress");
        check(byId("aiReplayDrills").textContent.includes("612 replay drills this generation"), "Wrong replay count");
        check(!byId("aiReplayDrills").textContent.includes("576"), "Benchmark plays counted as training drills");
        check(byId("aiGenCoverage").textContent.includes("1 generation · 288 plays"), "Wrong pooled play count");
        check(byId("aiGenDates").textContent.includes("Full generation took 1m 15s"), "Missing cycle duration");
        check(!byId("aiGenPlot") && !byId("aiGenScores").querySelector("dd span"), "Invented baseline trend");
        check(byId("aiGenSummary").textContent.includes("leads by 19.1"), "Wrong goal rate for the baseline");
        check(byId("aiGenDecisions").textContent.includes("3v3 · No changes"), "Benchmark implied promotion");
        const training = byId("aiFlow").firstChild;
        await pause(1000);
        check(window.polls === 2 && byId("aiFlow").firstChild === training, "Unchanged practice rendered twice");
        window.fastRevision = 1;
        await pause(1000);
        check(changes() === "2", "Stale poll replaced newer training");
        window.fastRevision = 4;
        window.brokenPractice = true;
        await pause(1000);
        check(changes() === "2" && byId("checked").textContent.includes("unavailable"), "Bad poll wiped training");
        window.brokenPractice = false;
        await pause(1000);
        check(changes() === "4", "Practice failed to recover after a bad poll");
        check(byId("aiNeuralStatus").textContent === "Testing · GPU" &&
          byId("aiNeuralTotals").querySelectorAll("dd")[3].textContent === "9 / 27", "Partial test claimed a result");
        check(byId("aiNeuralModes").querySelectorAll("tbody tr").length === 1, "Invented unfinished tests");
        check(byId("aiBatch").textContent.includes("Training complete") && !byId("aiBatch").querySelector(".workers"),
          "Finished training claimed a mode or workers were still active");
        check(byId("aiSpawnTitle").textContent.includes("unconfirmed"), "Unknown build marked current");
        check(!byId("aiSpawnList").childElementCount, "Unexpected changes with no evidence");
        check(byId("aiGenPlot").querySelectorAll("polyline").length === 2, "Missing generation trend lines");
        check(byId("aiGenCoverage").textContent.includes("10 generations"), "Unexpected default window");
        change("aiGenWindow", "25");
        check(byId("aiGenPlot").querySelector("figcaption").firstChild.textContent === "Gen 8", "Wrong 25-gen span");
        change("aiGenWindow", "0");
        check(byId("aiGenCoverage").textContent.includes("32 generations"), "All generations omitted results");
      } else {
        window.fastRevision = 4;
        byId("refresh").click();
        await until(() => changes() === "4", "Manual refresh missed latest practice data");
        check(window.fixtureRevision === 2, "Manual refresh skipped full study");
        window.fastRevision = 2;
        byId("refresh").click();
        await until(() => window.polls === 2, "Manual refresh failed");
        check(changes() === "4", "Older full study rolled back the new practice data");
      }
      const polls = window.polls;
      await visit("overview");
      check(byId("refreshLabel").textContent.includes("30 seconds"), "Missing overview interval");
      check(!auto.checked, "Implicit Practice AI refresh affected Overview");
      await pause(1200);
      check(window.polls === polls, "Practice timer continued in Overview");
      await visit("practice");
      check(auto.checked === firstVisit, "Wrong refresh setting after entering Practice AI");
      if (firstVisit) {
        await pause(1200);
        check(window.polls === polls + 1, "No default refresh on tab entry");
        auto.click();
        await visit("readiness");
        await visit("practice");
        check(!auto.checked, "Returning to Practice AI overrode an explicit opt-out");
        await pause(1200);
        check(window.polls === polls + 1, "Refresh continued despite opt-out");
        window.fastRevision = 17;
        byId("refresh").click();
        await until(() => byId("aiPracticeFocus").querySelector(".track"), "Missing decision breakdown");
        const bar = byId("aiPracticeFocus").querySelector(".track");
        check([...bar.children].map(segment => Math.round(100 * segment.offsetWidth / bar.offsetWidth)).join() === "81,15,4",
          "Mix bar shows targets instead of observed learner decisions");
        byId("aiQuality").open = true;
        check(byId("aiQualityGrid").textContent.includes("Mechanics and retries"), "Missing desktop skill results");
      } else await trainingControls();
      layout();
      // Chrome's outer window size can differ from the desktop viewport.
      if (!firstVisit) await academyDashboard();
    } else if (location.hash === "#readiness") {
      check(innerWidth === 360, "Incorrect mobile viewport");
      check(auto.checked, "The auto-refresh preference was lost after reopening the file");
      check(visible("readiness") && scores(), "A direct readiness link did not render scores");
      byId("motionScores-0").open = true;
      layout();
      document.querySelector('a[href="#practice"]').click();
      await until(() => visible("practice") && !visible("studyNav"), "No mobile AI training view");
      byId("aiActions-2").open = true;
      byId("aiSimMethod").open = true;
      check(byId("aiBatch").textContent.includes("Training · 1v1, 2v2, 3v3 up to 3 workers"), "Missing parallel training progress");
      check(byId("aiBatch").textContent.includes("50%"), "Missing batch progress");
      check(visible("aiContinuous"), "Missing continuous training indicator");
      check(visible("aiStart") && visible("aiStop") && byId("aiStart").offsetTop === byId("aiStop").offsetTop,
        "Mobile controls are missing or split across rows");
      check(byId("aiReplayDrills").textContent.includes("120 of 150 completed drills from replays"), "Wrong drill share");
      check(byId("aiReplayDrills").textContent.includes("15 from replays labeled pro"), "Missing pro subset");
      check(byId("aiReplayDrills").textContent.includes("950 replay positions cached"), "Missing cached positions");
      check(byId("aiTest").children[0].textContent.includes("New tactics accepted"), "Lost legacy 1v1 test");
      check(!byId("aiTest").querySelector(".timing"), "Invented timing comparison for legacy tests");
      check(byId("aiTest").children[1].textContent.includes("Awaiting test"), "False 2v2 promotion");
      check(!visible("aiSelfPlay"), "Missing live data showed active copies");
      change("aiGenWindow", "5");
      change("aiGenMode", "2");
      byId("aiGenMode").focus({ preventScroll: true });
      byId("aiGenMethod").open = true;
      layout();
      window.fastRevision = 6;
      await until(() => visible("aiSelfPlay"), "Missing mobile self-play indicator");
      byId("aiNeuralDetails").open = true;
      check(visible("aiNeuralTiming") && byId("aiNeuralTiming").textContent.includes("8 simulation workers"),
        "Missing mobile worker breakdown");
      check(visible("aiGPUPractice") && byId("aiGPUPractice").textContent.includes((262144).toLocaleString() + " paths per batch"),
        "Missing mobile GPU batch size");
      check(visible("aiGPUTeam") && byId("aiGPUTeam").textContent.includes((4096).toLocaleString() + " plays per batch"),
        "Missing mobile team practice");
      check(byId("aiNeuralApproved").textContent.includes("Approved · Gen 6") &&
        byId("aiNeuralLive").textContent.includes("unconfirmed") && byId("aiNeuralHandoff").textContent.includes("next driver spawn"),
        "Older driver claimed approved controller or missed spawn guidance");
      check(byId("aiNeuralSkills").querySelectorAll("tbody tr").length === 6, "Missing skill results");
      check(visible("aiNeuralAssessed") && byId("aiNeuralAssessedTitle").textContent.includes("Gen 6"),
        "Missing completed skill assessment");
      const skillRow = () => [...byId("aiNeuralSkillScores").querySelector("tbody tr").cells].map(cell => cell.textContent).join("|");
      check(skillRow() === "Ground|6 / 21|9 / 21|+3", "Wrong pooled success counts");
      change("aiNeuralSkillMode", "2");
      check(skillRow() === "Ground|2 / 7|3 / 7|+1", "Wrong skill counts for doubles");
      byId("aiDrills").open = true;
      const grid = byId("aiDrillRows");
      const drillRow = () => [...grid.querySelector("tbody tr").cells].map(cell => cell.textContent).join("|");
      check(visible("aiDrills") && grid.querySelectorAll("caption").length === 8 &&
        grid.querySelectorAll("tbody tr").length === 76 && grid.textContent.includes("Quadruple touches") &&
        grid.textContent.includes("Demo avoidance") && grid.textContent.includes("Half flips"), "Missing advanced drill groups");
      check(drillRow() === "Ball control|50%|10|36%" && byId("aiDrillSummary").textContent.includes((10750).toLocaleString() + " attempts"),
        "Missing pooled practice success, attempts or difficulty");
      check(grid.textContent.includes("<0.1%"), "Rare quadruple touch rounded down to zero");
      change("aiDrillMode", "2");
      check(drillRow() === "Ball control|—|0|36%", "No attempts showed failure or hid shared difficulty");
      change("aiDrillMode", "3");
      check(drillRow() === "Ball control|40%|5|36%" && byId("aiDrillSummary").textContent.includes("3v3 · 380 attempts"),
        "Wrong 3v3 attempts or difficulty");
      change("aiDrillGroup", "Movement and possession");
      check(!visible("aiFreestyleNote") && grid.querySelectorAll("tbody tr").length === 9, "Drill category filter ignored");
      check(byId("aiNeuralSkills").querySelector("tbody tr td:last-child").textContent === "—",
        "No attempts must not imply zero success");
      check(!visible("aiContinuous") && !byId("aiReplayDrills"), "Stale replay training indicators");
      check(byId("aiTrainingState").textContent.includes("Replay learning only") && byId("aiStart").disabled &&
        !byId("aiStop").disabled, "Replay-only worker should stop first");
      check(byId("aiTeams").textContent.includes("4 active cars"), "Wrong mobile active car count");
      check(document.activeElement === byId("aiGenMode") && byId("aiGenMethod").open, "Lost benchmark focus or details");
      check(byId("aiGenWindow").value === "5" && byId("aiGenMode").value === "2", "Lost generation filters");
      check(byId("aiGenCoverage").textContent.includes("5 generations · 96 plays"), "Wrong 2v2 drill count");
      check(byId("aiGenResult").textContent.includes("better in 8 plays, worse in 15 and tied in 73"), "Wrong matched outcomes");
      const shifts = byId("aiGenScores").querySelectorAll("dd span");
      check(shifts[0].textContent.includes("+4.2") && shifts[1].textContent.includes("-4.2"), "Wrong signed changes");
      check(byId("aiGenSummary").textContent.includes("Gen 34 · Next AI trails by 16.7"), "Wrong signed gap");
      check(byId("aiGenDecisions").textContent.includes("2v2 · Timing"), "Lost timing-only promotion");
      layout();
      window.fastRevision = 10;
      await until(() => byId("aiTeams").textContent.includes("6 active cars"), "Live team sizes did not refresh");
      check(byId("aiNeuralDetails").open && byId("aiNeuralStatus").textContent.includes("Paused"),
        "Lost mobile trainer details or pause state");
      check(visible("aiPracticeFocus") && byId("aiPracticeFocus").textContent.includes("Last reported focus · Match play") &&
        !byId("aiPracticeFocus").querySelector(".track") && byId("aiDrillSummary").textContent.includes("Paused"),
        "Paused trainer presented live fields, invented a decision mix or lost the last focus");
      check(byId("aiDrills").open && byId("aiDrillMode").value === "3" &&
        byId("aiDrillGroup").value === "Movement and possession" && drillRow() === "Ball control|80%|5|36%",
        "Practice refresh lost the mode or retained stale drill results");
      check(byId("aiNeuralTiming").textContent.includes("Setup, checks and saving took the most time") &&
        byId("aiNeuralTiming").textContent.includes("Gen 10 took 580 ms"), "Stale mobile timing sample");
      check(byId("aiGPUPractice").textContent.includes("Inactive") && byId("aiGPUPractice").textContent.includes("48 batches"),
        "Paused GPU practice claimed live activity or lost its totals");
      check(byId("aiGPUTeam").textContent.includes("Inactive") && byId("aiGPUTeam").textContent.includes("247 examples used"),
        "Paused GPU team practice lost its totals or showed active training");
      check(byId("aiNeuralTotals").textContent.includes("Skill trials · Gen 9") &&
        byId("aiNeuralTotals").textContent.includes("16 / 480") && byId("aiNeuralTest").textContent.includes("16 of 480 skill trials"),
        "Skill assessment progress missing on mobile");
      check(visible("aiNeuralPrevious") && byId("aiNeuralPrevious").textContent.includes("Gen 8 did not pass"),
        "Last decision disappeared during the next assessment");
      check(visible("aiNeuralDirect") && byId("aiNeuralDirect").textContent.includes("Head-to-head · Gen 8"),
        "Last direct result disappeared while a new test was starting");
      const forecasts = [...byId("aiNeuralMovement").querySelectorAll("tbody tr")].map(row =>
        [...row.cells].map(cell => cell.textContent).join("|"));
      check(visible("aiNeuralMovement") && forecasts.join("/") === "Teammates|20|80%|65%/Opponents|40|55%|60%",
        "Movement accuracy mixed up teammates, opponents or constant-velocity baseline");
      check(byId("aiNeuralRevision").textContent.includes("Training rules v2 · Starting with Gen 9") &&
        byId("aiNeuralRevision").textContent.includes("Gen 8 used earlier rules."), "Previous skill scores credited to new rules");
      check(byId("aiNeuralRevision").textContent.includes("8 of 10 missed practice attempts. 80 training examples used"),
        "Corrections should distinguish missed attempts from repeated training examples");
      check(byId("aiNeuralAssessedTitle").textContent.includes("Gen 8") && byId("aiNeuralSkillMode").value === "2" &&
        skillRow() === "Ground|2 / 7|3 / 7|+1", "New assessment reset the last skill mode");
      check(byId("aiNeuralLive").textContent.includes("Driving · Gen 6"), "Pausing training hid the live neural model");
      check(visible("aiContinuous") && byId("aiBatch").textContent.includes("Waiting for next training report"),
        "Continuous mode appeared stopped between generations");
      check(byId("aiSelfGoals").textContent.includes("8 self-play goals total"), "Self-play goals did not refresh");
      check(byId("aiGenPlot").querySelector("figcaption").firstChild.textContent === "Gen 34", "Window did not roll");
      layout();
      window.fastRevision = 11;
      await until(() => byId("aiTeams").textContent === "Self-play history", "Mobile team counts stayed active");
      check(byId("aiNeuralLive").textContent.includes("No active neural model") &&
        byId("aiNeuralHandoff").textContent.includes("next kickoff"), "Bridge without an active model missed handoff guidance");
      check(!visible("aiNeuralPrevious"), "Stale preceding assessment");
      check(!visible("aiPracticeFocus") && !byId("aiPracticeFocus").children.length,
        "Older reports should clear the previous field allocation");
      check(!visible("aiNeuralDirect") && !byId("aiNeuralDirect").children.length, "Stale direct games in a legacy report");
      check(!visible("aiNeuralMovement") && !byId("aiNeuralMovement").children.length, "Stale movement forecast in a legacy report");
      check(byId("aiStatus").textContent === "Latest simulation loaded", "Mobile model receipt missing");
      byId("aiBuildDetails").open = true;
      check(byId("aiBuildRows").querySelectorAll("tbody tr").length === 7, "Missing mobile version details");
      check(byId("aiActions-2").open && byId("aiSimMethod").open, "Mobile practice refresh closed details");
      layout();
      window.fastRevision = 12;
      await until(() => visible("aiExhibition"), "Missing exhibition roster");
      const roster = byId("aiExhibition");
      check(byId("aiNeuralApproved").textContent.includes("Gen 6") &&
        byId("aiNeuralLive").textContent.includes("LAN exhibition · Gen 12") &&
        byId("aiNeuralHandoff").textContent.includes("does not grant approval"), "Exhibition looked approved");
      const lineup = [...roster.children].map(side => [side.firstChild.textContent,
        ...[...side.querySelectorAll(".row")].map(car => car.firstChild.textContent + "/" + car.lastChild.textContent)]);
      check(lineup[0].join("|") === "Blue|Norm/Neural · Gen 12|Norm 3/Neural · Gen 12|Norm 5/Rule-based" &&
        lineup[1].join("|") === "Orange|Norm 2/Neural · Gen 12|Norm 4/Rule-based|Norm 6/Rule-based",
        "Exhibition car assignments mixed up");
      layout();
      window.fastRevision = 13;
      await until(() => byId("aiNeuralHandoff").textContent.includes("Waiting for neural inputs"), "No handoff during replay");
      check(visible("aiExhibition") && roster.querySelectorAll(".row").length === 6, "Replay cleared assignments");
      check(!byId("aiQuality").hidden && byId("aiQualityGrid").textContent.includes("Waiting for the first matched test.") &&
        !byId("aiQualityGrid").querySelector("table"), "Pending tests should not display invented results");
      window.fastRevision = 14;
      await until(() => !visible("aiExhibition") && !roster.children.length, "Stale exhibition after normal play resumed");
      check(!byId("aiQuality").hidden && byId("aiQualityGrid").textContent.includes("Nexto practice is off") &&
        byId("aiQualityGrid").textContent.includes("Nexto practice errors · All modes2"), "Missing sparring status");
      check([...byId("aiNeuralApproved").children].map(el => el.textContent).join("|") ===
        "1v1 approved · Gen 8|2v2 approved · Gen 13|3v3 · Rule-based", "Per-mode readiness was not kept separate");
      check(byId("aiNeuralLive").textContent.includes("Driving 2v2 · Gen 13") &&
        byId("aiNeuralHandoff").textContent.includes("latest approved"), "Wrong live mode or approved generation");
      check(byId("aiNeuralTotals").textContent.includes("Passed 2v2") &&
        byId("aiNeuralDirect").textContent.includes("Head-to-head · Gen 13") &&
        byId("aiNeuralDirect").querySelectorAll("tbody tr").length === 3 &&
        byId("aiNeuralModes").querySelectorAll("tbody tr").length === 6, "Mode result and head-to-head games were mixed");
      byId("aiApprovals").open = true;
      const decisions = [...byId("aiApprovalRows").children].map(card => card.textContent);
      check(visible("aiApprovalRows") && byId("aiApprovalSummary").textContent.includes("Gen 13") &&
        decisions[0].includes("1v1 · Held") && decisions[0].includes("Retested · Ground") && decisions[0].includes("Ground declined") &&
        decisions[1].includes("2v2 · Approved") && decisions[1].includes("20 better") && decisions[1].includes("160 extra matches") &&
        decisions[1].includes("Match points · 121.5 → 137 (+15.5)") &&
        decisions[1].includes("Allowed declines · Wall") && decisions[2].includes("Head-to-head loss"), "Missing mode decisions");
      check(byId("aiNeuralDirect").textContent.includes("Initial matches") &&
        byId("aiNeuralMatchNote").textContent.includes("only initial matches"), "Extra matches mixed with initial totals");
      layout();
      window.fastRevision = 15;
      await until(() => byId("aiNeuralLive").textContent.includes("All rule-based"), "Missing rule-only lineup");
      check(byId("aiNeuralTotals").textContent.includes("GPU · 12 matches in progress · 2:07 played"), "Missing live assessment progress");
      check(!byId("aiQuality").hidden && byId("aiQualityGrid").textContent.includes("Boost routes solved unaided—"),
        "Empty boost drills should leave the success rate unscored");
      check(byId("aiNeuralTotals").textContent.includes("Confirmation matches · Gen 14") &&
        byId("aiNeuralTotals").textContent.includes("57 / 160") && !byId("aiNeuralTotals").textContent.includes("Passed") &&
        byId("aiApprovalSummary").textContent.includes("Gen 13") && visible("aiApprovalRows"), "Lost latest decisions during confirmation");
      check(!byId("aiNeuralHandoff").textContent.includes("Waiting for neural") &&
        byId("aiNeuralHandoff").textContent.includes("0 neural · 6 rule-based") &&
        roster.querySelectorAll(".row .sub").length === 6, "A rule-only match expected neural inputs");
      layout();
      window.fastRevision = 16;
      await until(() => byId("aiNeuralHandoff").textContent.includes("6 of 6 cars assigned to neural Norm"), "Missing neural-only lineup");
      check(byId("aiNeuralTotals").textContent.includes("Skill retests · Gen 14") &&
        byId("aiNeuralTotals").textContent.includes("13 / 64") && byId("aiNeuralTest").textContent.includes("13 of 64 skill retests") &&
        !byId("aiNeuralTest").textContent.includes("1,151"), "Retests stuck on the last initial trial");
      check(roster.querySelectorAll(".row .violet").length === 6, "Neural-only lineup missing cars");
      check(!visible("aiModelUpdates") && !visible("aiGenerations") && !visible("aiUse") && !visible("aiEvidence") &&
        !visible("aiFlow") && byId("aiTrainingState").textContent === "Neural trainer running" &&
        byId("aiNeuralApproved").textContent.includes("3v3 · No approval"), "Legacy trainer still shown");
      const quality = byId("aiQualityGrid");
      byId("aiQuality").open = true;
      check(byId("aiPracticeFocus").textContent.includes("Training focus · Mixed practice") &&
        !byId("aiDrillSummary").textContent.includes("Paused") && !byId("aiQualityGuide").textContent.includes("past practice"),
        "Mixed training inherited a drill pause");
      check(quality.textContent.includes("17 / 39") && quality.textContent.includes("3 verified solutions needed no boost"),
        "Match lesson counts missing");
      check(visible("aiQuality") && byId("aiQualitySummary").textContent.includes("12 / 18 new presses matched") &&
        quality.textContent.includes("45 / 90") && quality.textContent.includes("30 / 90"), "Quality summary totals incorrect");
      check(!quality.textContent.includes("Building an attack") && !quality.textContent.includes("After reception") &&
        !quality.textContent.includes("Using skills in open play") && !quality.textContent.includes("Same drills with") &&
        !quality.textContent.includes("High aerials") && !quality.textContent.includes("High aerial setup") &&
        !quality.textContent.includes("Nexto") && !quality.textContent.includes("High saves") &&
        !quality.textContent.includes("Ground races and boost") && !quality.textContent.includes("Team positioning"),
        "Legacy report invented attacking drills");
      change("aiQualityMode", "2");
      check(!quality.textContent.includes("Corrections from simulated plays"), "Global lesson counts shown for a single mode");
      const buttonRows = [...quality.querySelectorAll("table")].slice(0, 2)
        .map(table => [...table.querySelectorAll("td")].map(cell => cell.textContent).join("|"));
      check(buttonRows.join("/") === "4 / 6|2|3/14 / 18|4|8", "Held buttons or onset counts incorrect");
      check(quality.textContent.includes("15 / 30") && quality.textContent.includes("10 / 30") &&
        quality.textContent.includes("7 / 18") && quality.textContent.includes("Recent models") &&
        quality.textContent.includes("Choice changed5") && quality.textContent.includes("Setup examples kept4"),
        "Mode quality, replay or demonstration counts missing");
      byId("aiDrills").open = true;
      change("aiDrillGroup", "Freestyle");
      change("aiDrillMode", "3");
      check(byId("aiDrillRows").textContent.includes("75%") &&
        byId("aiDrillRows").textContent.includes("Stage 2 of 3 · transfer wheel contact") &&
        byId("aiDrillRows").textContent.includes("6 / 8 · balance on one side"), "Missing mode-specific stages");
      layout();
      window.fastRevision = 17;
      await until(() => byId("aiNeuralLive").textContent.includes("LAN preview 3v3 · Gen 15"), "Missing LAN preview");
      const focus = byId("aiPracticeFocus").textContent;
      check(visible("aiPracticeFocus") && focus.includes("Training focus · Match play") &&
        focus.includes("Simulation fieldsFull matches 6Short situations 6Isolated drills 0") &&
        focus.includes("241 started from replays · 13 started without a replay available") &&
        focus.includes("Isolated drill counters are paused") && byId("aiQualityGuide").textContent.includes("past practice") &&
        byId("aiDrillSummary").textContent.includes("Paused · 3v3") && byId("aiDrillRows").textContent.includes("6 / 8"),
        "Gameplay focus lost filtered drill totals, the pause notice or replay coverage");
      check(focus.includes("Gameplay 81% · 810 decisions · target 80%") &&
        focus.includes("Mechanics 15% · 150 decisions · target 15%") &&
        focus.includes("Loss retries 4% · 40 decisions · target 5%") && focus.includes("no losses to retry"),
        "Decision mix used the field count, targets or all-time trainer steps as actual shares");
      check(!visible("aiApprovals") && !byId("aiApprovalRows").children.length, "Stale decisions in a legacy report");
      check(byId("aiQuality").open && byId("aiQualityMode").value === "2" &&
        byId("aiQualitySummary").textContent.includes("2v2 · 24 / 60 solved without cues"), "Lost quality mode on refresh");
      const updated = quality.textContent;
      check(!updated.includes("High aerials") && !updated.includes("Corrections from simulated plays") &&
        !updated.includes("Mechanics and retries"),
        "All-mode aerial totals leaked into a single mode on refresh");
      check(updated.includes("Jump5 / 612") && updated.includes("Jump4 / 623") && updated.includes("Button down"),
        "Timing window overwrote exact or held counts");
      check(updated.includes("7 / 18") && updated.includes("Received5 / 9") &&
        updated.includes("Kept control1 / 4") && updated.includes("Mixed styles"), "Pass follow-up denominators incorrect");
      check(updated.includes("After reception2v2Receptions3Cushioned touch1Carried upfield1Passed again1Shot on target2Scored1"),
        "Extended reception results mixed in legacy drills");
      const qualityCard = title => [...quality.querySelectorAll("article")].find(box =>
        box.querySelector("h3").textContent === title)?.textContent ?? "";
      const attacks = () => qualityCard("Building an attack");
      const focused = mode => qualityCard("Focused attacks · " + mode);
      const teamwork = () => qualityCard("Teamwork in attack");
      const transfer = mode => qualityCard("Using skills in open play · " + mode);
      const paired = mode => qualityCard("Same drills with and without cues · " + mode);
      const sparring = mode => qualityCard("Practice against Nexto · " + mode);
      const gameplay = () => qualityCard("Competitive gameplay");
      check(gameplay().includes("Opponent level (1–5)2v2 · 1") && gameplay().includes("Qualifying approaches30") &&
        gameplay().includes("LevelStartsEarnedConceded1201222022") && !gameplay().includes("3v3") &&
        !gameplay().includes("Fresh starts") && !gameplay().includes("Open play · Gen"),
        "Doubles must show its own training without 3v3 test results");
      check(sparring("2v2").includes("Completed4Wins / draws / losses1 / 1 / 2Goals for / against5 / 12") &&
        sparring("2v2").includes("Advanced / tried8 / 20Goals for / against2 / 4Held / retried4 / 7") &&
        !updated.includes("High saves") && !updated.includes("Ground races and boost") && !updated.includes("Team positioning"),
        "Match results mixed with short situations or all-mode drills");
      check(transfer("2v2").includes("Aerials2 / 825%Side walls2 / 540%") &&
        transfer("2v2").includes("Useful plays from mixed starts3 / 6") &&
        transfer("2v2").includes("Of 9 instructor comparisons") && transfer("2v2").includes("Retry decisions used as examples8") &&
        transfer("2v2").includes("No cue7 / 12") && transfer("2v2").includes("With cue14 / 21"),
        "Simulation results or unmatched practice attempts were mixed");
      check(paired("2v2").includes("Passing4 / 105 / 103 / 10") && paired("2v2").includes("Total24 / 6030 / 6018 / 60") &&
        paired("2v2").includes("Prior shows gen 12") && paired("2v2").includes("only with a cue on 12 starts"),
        "Paired comparison uses the wrong mode, generation or denominator");
      check(attacks().includes("Drills2v2Difficulty45%Starts25Sustained carry15Completed pass8Advanced16") &&
        attacks().includes("Shot on target10Scored4Goals per start16%"), "Incorrect 2v2 attack counts or conversion rate");
      check(focused("2v2").includes("Completed attacks20Replay / generated setups4 / 16") &&
        focused("2v2").includes("Gained control6 / 2030%Advanced7 / 2035%Pass received3 / 2015%") &&
        focused("2v2").includes("Created a shot on target8 / 2040%Created a goal3 / 2015%") &&
        !updated.includes("examples of successful play"), "Focused attacks mixed modes, gameplay examples or isolated drills");
      check(teamwork().includes("Tracked starts18Gained control14Safe pass available11 / 14Created by teammate9 / 11") &&
        teamwork().includes("Tried a pass13Pass completed6 / 13") && !teamwork().includes("Third car") &&
        teamwork().includes("First completed pass2v2Short2Long1Back pass3Wall pass0"), "Team play included older attacks or mixed denominators");
      check(updated.includes("Practice plan · 2v2") && updated.includes("Solved with new inputs4 / 10") &&
        updated.includes("Solved again in review5 / 7") && updated.includes("RecoveryReview65%") &&
        updated.includes("Ceiling Musty doublesPractice1%"), "Practice plan omitted review or focus details");
      layout();
      change("aiQualityMode", "1");
      check(gameplay().includes("Opponent level (1–5)1v1 · 2") && gameplay().includes("Qualifying approaches15") &&
        !gameplay().includes("2v2") && !gameplay().includes("3v3"), "Duel includes another team's training");
      check(sparring("1v1").includes("Completed0Wins / draws / losses—Goals for / against—") &&
        sparring("1v1").includes("Held / retried—"), "Empty Nexto practice invented outcomes");
      check(transfer("1v1").includes("Side walls——") && !quality.textContent.includes("Same drills with") &&
        byId("aiQualitySummary").textContent.includes("5 / 6 presses within ±125 ms"),
        "Duel with no wall entries or paired checks invented a result");
      check(!quality.textContent.includes("Mixed styles") && !quality.textContent.includes("7 / 18") &&
        !quality.textContent.includes("Practice plan · 2v2"),
        "Another mode’s opponents or passing drills leaked into 1v1");
      check(!attacks().includes("Completed pass") && attacks().includes("Goals per start—") && !teamwork(),
        "Duel with no starts invented a pass or a conversion rate");
      check(focused("1v1").includes("Created a goal1 / 1010%") && !focused("1v1").includes("Pass received"),
        "Duel attacks included team passes or another mode's goals");
      change("aiQualityMode", "3");
      check(gameplay().includes("Fresh starts · 4 games per version") &&
        gameplay().includes("Touches10 / 1 / 31 / 63161 / 1 / 22 / 531"),
        "Fresh starts should compare the frozen generation and the candidate");
      check(byId("aiQualitySummary").textContent.includes("3v3 vs Nexto · Gen 6 · 1W 1D 2L") &&
        gameplay().includes("Testing Gen 8.") && gameplay().includes("Closest to the ball34%66%") && gameplay().includes("High touches512") &&
        gameplay().includes("High balls won / chances4 / 89 / 20") &&
        gameplay().includes("Useful wins / high balls won2 / 48 / 9") &&
        gameplay().includes("Moving landings / total—24 / 34") && gameplay().includes("Average boost2456") &&
        gameplay().includes("Recent fixed testsGenerationW / D / LFor / againstShots20 / 1 / 31 / 62"),
        "Nexto comparison needs matched denominators and recent test versions");
      check(gameplay().includes("45-second 3v3 games against full-strength Nexto") && gameplay().includes("LAN kickoff rules") &&
        gameplay().includes("3v3 · 4 gamesBaselineCandidateGeneration16") &&
        gameplay().includes("Wins / draws / losses0 / 1 / 31 / 1 / 2Goals for / against1 / 63 / 4") &&
        gameplay().includes("Estimated shots25Open-play touches3140") && gameplay().includes("Under 1 boost42%25%") &&
        gameplay().includes("Mean speed (units/s)" + (1150).toLocaleString() + (1290).toLocaleString()) &&
        gameplay().includes("Small / large pickups15 / 328 / 5") && !gameplay().includes("Verified routes"),
        "The matched 3v3 comparison lost diagnostic scope or mixed test results with training");
      check(focused("3v3").includes("Created a shot on target6 / 3020%"), "Lost the 3v3 shot rate");
      check(paired("3v3").includes("Total30 / 6036 / 6018 / 60"), "3v3 results retained another mode");
      check(teamwork().includes("Safe pass available—Created by teammate—Tried a pass4Pass completed2 / 4") &&
        teamwork().includes("Third car stayed goal-side5"), "One-timers or 3v3 cover lost without settled possession");
      change("aiQualityMode", "0");
      const aerials = qualityCard("High aerials · All modes");
      const corrections = qualityCard("Corrections from simulated plays · All modes");
      const positioning = qualityCard("Team positioning · All modes");
      const network = qualityCard("Network checks · Gen 16");
      const mechanics = () => qualityCard("Mechanics and retries · All modes");
      check(gameplay().includes("Learning") && gameplay().includes("Frozen baseline · Gen 1") &&
        gameplay().includes("Training · Gen 8All modes · 960 decisions") && gameplay().includes("1v1 · 2 / 2v2 · 1 / 3v3 · 5") &&
        gameplay().includes("Verified routes / attempts5 / 10Verified with a large pad3Training uses68"),
        "Missing gameplay training counts or opponent levels");
      check(gameplay().includes("34 boost pad timers") && gameplay().includes("480 examples for predicting who touches") &&
        gameplay().includes("Qualifying approaches153045Kept control or passed102030Advanced in control4812") &&
        gameplay().includes("Shots on target369Goals246Useful landings123") &&
        gameplay().includes("Current levelStartsEarnedConceded1v1 · 210222v2 · 120123v3 · 53052"),
        "Opportunities, progression and verified outcomes must remain specific to each mode");
      const combined = focused("All modes");
      check(combined.includes("since attack tracking began, through Gen 17. Approval tests are separate.") &&
        combined.includes("Completed attacks60Replay / generated setups23 / 37") &&
        combined.includes("Pass received (teams)10 / 5020%Created a shot on target18 / 6030%Created a goal6 / 6010%") &&
        combined.includes("Across full matches and short situations, Norm accepted 64 examples of successful play") &&
        combined.includes("297 decisions from them, including repeats"), "Wrong attack totals, pass denominator or training scope");
      check(mechanics().includes("Recovery757 / 1070%Aerial502 / 825%Wall25——") &&
        mechanics().includes("Retries without conceding3 / 5 · 60%") &&
        mechanics().includes("Correction checks12Verified corrections4Training decisions sampled95") &&
        mechanics().includes("include repeats"), "Mechanics, goal prevention, corrections and sampled decisions mixed");
      check(network.includes("Simulator controls match95 / 96") && network.includes("LAN controls match96 / 96") &&
        network.includes("No parameter change in memory."), "Network consistency checks missing");
      check(positioning.includes("First-man decisions checked130Earlier challenges suggested9") &&
        positioning.includes("Goals against reviewed21Last-defender retries12Verified corrections5") &&
        positioning.includes("Started before the final touch3Frames from corrections69Training uses123"),
        "Team positioning should separate advice, verified corrections and repeated training uses");
      const pace = qualityCard("Ground races and boost · All modes");
      check(pace.includes("Boost routes solved unaided6 / 15 · 40%") &&
        pace.includes("Ground races reviewed24Lost races retried9") &&
        pace.includes("Trainer correctionsVerifiedFramesUsesEarlier touches572153Boost routes4600") &&
        pace.includes("Earlier touches using boost3Routes using a large pad2"),
        "Ground race and boost corrections were mixed with student wins or training uses");
      check(sparring("All modes").includes("5-minute matches1v12v23v3Completed045") &&
        sparring("All modes").includes("Advanced / tried4 / 108 / 2012 / 30") &&
        qualityCard("High saves · All modes").includes("Saved on the first try4 / 20 · 20%Verified corrections7") &&
        qualityCard("High saves · All modes").includes("Decisions from corrections81Training uses210"),
        "Nexto mode breakdown lost results or corrected attempts inflated high save counts");
      check(aerials.includes("8006 / 875%") && aerials.includes((1000).toLocaleString() + "2 / 540%") &&
        aerials.includes((1300).toLocaleString() + "0 / 60%") && aerials.includes((1600).toLocaleString() + "——"),
        "High aerials should count useful first touches against verified starts and leave empty heights unscored");
      check(corrections.includes("High aerial setups19 / 63852") && corrections.includes("9 verified earlier aerials") &&
        corrections.includes("including 3 at"), "Instructor setups and earlier aerial heights were mixed or missing");
      check(transfer("All modes").includes("Aerials6 / 2425%Side walls4 / 1040%") &&
        paired("2v2 and 3v3").includes("Total54 / 12066 / 12036 / 120") &&
        byId("aiQualitySummary").textContent.includes("2v2 and 3v3 · 54 / 120 solved without cues"),
        "Combined quality should weight each independent start once");
      check(attacks().includes("Drills1v12v23v3") && attacks().includes("Completed pass—810") &&
        attacks().includes("Goals per start—16%6%"), "Attack mode breakdown incorrect");
      check(teamwork().includes("Attack drills2v23v3") && teamwork().includes("Third car stayed goal-side—5") &&
        teamwork().includes("Short20Long11Back pass30Wall pass01"), "Team attack modes mixed in all-mode view");
      layout();
      window.fastRevision = 18;
      await until(() => byId("aiPracticeFocus").textContent.includes("Gameplay — · 0 decisions"), "Empty mix invented a share");
      check(gameplay().includes("Offline") && gameplay().includes("Generation16") && !gameplay().includes("Fresh starts") &&
        !gameplay().includes("Open play · Gen") && !gameplay().includes("Recent fixed tests") &&
        byId("aiNeuralStatus").textContent.includes("Learning"), "Stale gameplay affected the main trainer or lost its last test");
      check(visible("aiQuality") && mechanics().includes("Recovery0——") && mechanics().includes("Retries without conceding—"),
        "Empty schedule dropped training quality or invented a success rate");
      check(focused("All modes").includes("Completed attacks0") && focused("All modes").includes("Created a goal——"),
        "Empty gameplay reported an attack conversion rate");
      window.fastRevision = 19;
      await until(() => byId("aiPracticeFocus").textContent.includes("Gameplay 85%"), "Unused retries lost from gameplay");
      check(gameplay().includes("Testing") && gameplay().includes("Generation1—") &&
        gameplay().includes("Waiting for the first matched test."), "Pending gameplay retained the previous candidate");
      check(byId("aiPracticeFocus").textContent.includes("Loss retries 0% · 0 decisions · target 5%") &&
        mechanics().includes("Retries without conceding—"), "Unused retry budget counted as retry attempts");
      layout();
      window.fastRevision = 20;
      await until(() => !visible("aiPracticeFocus"), "Old report retained the last decision mix");
      check(!gameplay(), "Removed gameplay persisted in the quality panel");
      check(!mechanics() && !quality.textContent.includes("Focused attacks"), "Old report retained newer gameplay results");
      auto.click();
      document.querySelector('a[href="#overview"]').click();
      await until(() => visible("overview"), "No return to overview");
      layout();
      await academyDashboard();
    } else {
      check(!auto.checked && count() === 13, "The study should open with auto-refresh off");
      await pause(30500);
      check(window.fixtureRevision === 1, "Loaded data before auto-refresh was enabled");
      document.querySelector('#modes button[value="2"]').click();
      change("situation", "onBall");
      change("source", "history");
      byId("replayPage").querySelector("button:last-child").click();
      preserved();
      layout();
      auto.click();
      await pause(29900);
      check(window.fixtureRevision === 1, "Auto-refresh fired before 30 seconds");
      await until(() => count() === 13 && window.fixtureRevision === 2, "No update after 30 seconds");
      preserved();
      auto.click();
      await pause(30500);
      check(window.fixtureRevision === 2, "Auto-refresh did not stop");

      window.badFixture = true;
      byId("refresh").click();
      await until(() => visible("notice") && window.fixtureRevision === 3, "No refresh failure notice");
      check(count() === 13, "Invalid data replaced the last usable study");
      window.badFixture = false;
      byId("refresh").click();
      await until(() => count() === 15 && !visible("notice"), "Manual refresh did not recover");
      preserved();

      document.querySelector('a[href="#readiness"]').click();
      await until(() => visible("readiness") && !visible("overview") && scores(), "Readiness page not shown");
      check(!byId("motionScores").querySelector(".s4"), "Insufficient movement data displayed as ready");
      check(byId("motionScores").querySelectorAll(".meter").length === 4, "Lost 2v2 filter on readiness page");
      check(!byId("tacticScores").querySelector(".s4"), "Tactics cannot pass without observations");
      byId("motionScores-2").querySelector("summary").click();
      layout();
      auto.click();
      await pause(30500);
      check(window.fixtureRevision === 5 && visible("readiness") && scores(), "Refresh lost the readiness page");
      check(byId("motionScores-2").open, "Refresh collapsed the movement explanation");
      check(
        byId("motionScores-2").querySelector(".s4")?.textContent.includes("100%"),
        "Validated movement did not update"
      );
      check(!byId("tacticScores").querySelector(".s4"), "Movement progress inflated tactic scores");
      check(!window.polls, "Practice update leaked to another tab");
      document.querySelector('a[href="#practice"]').click();
      await until(() => visible("practice") && !visible("readiness"), "No AI training view");
      check(byId("aiEvidence").childElementCount === 3, "Missing practice modes");
      check(byId("aiNeuralStatus").textContent === "Learning · CPU", "CPU trainer appeared offline");
      check(byId("aiTrainingState").textContent === "Both trainers running" && !visible("aiNeuralHelp"),
        "Confirmed CPU trainer missing from controls");
      check(byId("aiNeural").textContent.includes("approved updates between plays") &&
        byId("aiGenerations").querySelector("h2").textContent.includes("Rule-based"), "Offline and live evaluations unclear");
      check(byId("aiNeuralTotals").textContent.includes("73%") &&
        byId("aiNeuralTotals").textContent.includes("Did not pass"), "Failed assessment or input agreement missing");
      byId("aiNeuralDetails").open = true;
      check(!visible("aiNeuralAssessed") && !visible("aiNeuralRevision"), "Legacy report invented independent skill checks");
      check(!visible("aiDrills"), "Legacy report invented advanced practice");
      check(byId("aiNeuralTiming").textContent.includes("1 simulation worker") &&
        byId("aiNeuralTiming").textContent.includes("Model update and validation took the most time") &&
        !byId("aiNeuralTiming").textContent.includes("GPU"), "CPU duration reported GPU training");
      check(byId("aiTest").textContent.includes("New tactics accepted"), "Missing simulation test");
      check(byId("aiBatch").textContent.includes("Testing · 2v2") && !byId("aiBatch").querySelector(".workers"),
        "Wrong legacy evaluation progress");
      check(byId("aiReplayDrills").textContent.includes("271 replay drills this generation"), "Wrong test denominator");
      check(byId("aiStatus").textContent === "Awaiting simulation confirmation", "Unconfirmed model marked loaded");
      check(byId("aiSpawnTitle").textContent === "Code up to date", "Identical builds marked pending");
      check(byId("aiSkills").querySelector(".quiet"), "Legacy dashboard claimed shared skills");
      const driverUpdates = () => byId("aiFlow").querySelectorAll("dd")[2].textContent;
      check(driverUpdates() === "—", "Missing receipt inherited the accepted model");
      document.querySelector('#aiModes button[value="2"]').click();
      byId("aiActions-2").open = true;
      byId("aiSimMethod").open = true;
      byId("aiBuildDetails").open = true;
      byId("aiActions-2").querySelector("summary").focus({ preventScroll: true });
      scrollTo(0, 170);
      await pause(1200);
      check(window.polls === 1 && window.fixtureRevision === 5, "Did not use a lightweight one-second poll");
      const neuralModes = byId("aiNeuralModes").querySelectorAll("tbody tr");
      byId("aiDrills").open = true;
      check(byId("aiDrills").textContent.includes("approval") && byId("aiDrillRows").querySelectorAll("table").length === 8,
        "Missing advanced practice context");
      layout();
      change("aiDrillGroup", "Pressure and passing");
      change("aiDrillMode", "1");
      check(byId("aiDrillRows").textContent.includes("Self-passes"), "Solo pass was labeled a team play");
      change("aiDrillGroup", "Freestyle");
      check(byId("aiDrillRows").querySelectorAll("tbody tr").length === 11 &&
        byId("aiDrillRows").textContent.includes("Lix jumps") && visible("aiFreestyleNote"),
        "Freestyle drills or partial skill guidance missing");
      check(visible("aiNeuralAssessed") && byId("aiNeuralStats").textContent.includes("Exploratory training") &&
        byId("aiNeuralSkillScores").querySelectorAll("tbody tr").length === 6, "Combined practice and independent trials");
      check(byId("aiNeuralSkillScores").querySelector("tbody tr:nth-child(3) td:last-child").textContent === "-3",
        "Skill regressions were hidden");
      check(!byId("aiNeuralRevision").textContent.includes("used earlier rules"), "Current assessment marked as older");
      const timing = byId("aiNeuralTiming");
      check(timing.textContent.includes("Gen 6 took 2 s") && timing.textContent.includes("230 ms") &&
        timing.textContent.includes("70 ms") && timing.textContent.includes("RocketSim and decisions took the most time") &&
        timing.textContent.includes("GPU practice runs alongside CPU simulation"),
        "Incorrect elapsed time breakdown");
      check(!timing.textContent.includes("%") && timing.textContent.includes("doesn’t measure GPU utilization") &&
        timing.querySelectorAll(".track i").length === 3, "Update duration implied GPU utilization");
      const gpuTeam = byId("aiGPUTeam");
      check(visible("aiGPUTeam") && gpuTeam.textContent.includes("Active") &&
        gpuTeam.textContent.includes("1.25 s per play") && gpuTeam.textContent.includes("24.3 ms") &&
        gpuTeam.textContent.includes((65536).toLocaleString() + " short plays") &&
        gpuTeam.textContent.includes((983040).toLocaleString() + " simulation steps") &&
        gpuTeam.textContent.includes("247 examples used") && gpuTeam.textContent.includes("2v2 and 3v3"),
        "Missing GPU play counts or duration");
      check(!timing.textContent.includes("24.3 ms") && byId("aiNeuralTotals").textContent.includes(
        "Includes " + (234000).toLocaleString() + " coordinated team decisions") &&
        !byId("aiNeuralTotals").textContent.includes((983040).toLocaleString()),
        "Team practice inflated decisions or timing");
      const gpu = byId("aiGPUPractice");
      check(visible("aiGPUPractice") && gpu.textContent.includes("Active") &&
        gpu.textContent.includes((12582912).toLocaleString() + " paths tested") &&
        gpu.textContent.includes((4712).toLocaleString() + " training targets used") &&
        gpu.textContent.includes("1.45 s ahead") && gpu.textContent.includes("261.7 ms"), "Incorrect GPU practice counts");
      check(!gpu.textContent.includes("%") && gpu.textContent.includes("separate tests") &&
        !timing.textContent.includes("261.7 ms") && byId("aiNeuralTotals").textContent.includes((5432100).toLocaleString()),
        "Supplemental paths inflated full steps, qualification or generation timing");
      check(byId("aiNeuralDetails").open && byId("aiNeuralTotals").textContent.includes("Passed") &&
        neuralModes.length === 6, "Passing test results failed to refresh");
      check(neuralModes[2].textContent.includes("2v2 · Challenger") && neuralModes[2].textContent.includes("10 / 7") &&
        neuralModes[3].textContent.includes("2v2 · Baseline") && neuralModes[3].textContent.includes("8 / 9") &&
        byId("aiNeuralMatchNote").textContent.includes("same opponents separately"), "Misleading baseline comparison");
      check(byId("aiNeuralSources").textContent.includes((1456300).toLocaleString()) &&
        byId("aiNeuralSources").textContent.includes((798300).toLocaleString()), "Missing source counts");
      const library = byId("aiNeuralLibrary");
      check(visible("aiNeuralLibrary") && ["Replay library · Pass 2", "Learning", "45 games used for training",
        "123 files scanned", "55 of " + (266709).toLocaleString() + " imported games covered",
        "Professional 1 (100% weight)", "SSL 25 (95% weight)", "GC and other high-level 19 (65% weight)",
        "10 games held out", "75% agreement on 20 recorded inputs"].every(text => library.textContent.includes(text)),
        "Replay pass combined training and evaluation or lost source weights");
      check(byId("aiTeams").querySelector(".blue").textContent === "Blue 2", "Blue copies missing");
      check(byId("aiTeams").querySelector(".amber").textContent === "Orange 2", "Orange copies missing");
      check(byId("aiSelfGoals").textContent === "7 self-play goals total", "Self-play totals missing");
      check(byId("aiUse").lastChild.textContent.includes("Other matches · goals for / against11 / 9"),
        "Mixed self-play and other scores");
      check(document.activeElement === byId("aiActions-2").querySelector("summary"), "Lost detail focus");
      check(scrollY === 170, "Practice refresh moved the viewport");
      check(byId("aiEvidence").childElementCount === 1 && byId("aiActions-2").open, "AI refresh lost the filter");
      check(byId("aiUse").querySelector("dd.mint").textContent === "6", "AI comparisons did not update");
      check(byId("aiUse").lastChild.lastChild.textContent.startsWith("Live · "), "No live indicator");
      check(byId("aiSimMethod").open, "Refresh closed simulation details");
      check(byId("aiBatch").textContent.includes("Simulator idle"), "Stale batch progress");
      const duel = byId("aiTest").children[0];
      check(duel.textContent.includes("Previous tactics retained"), "Lost 1v1 retention");
      check(duel.querySelector(".timing").textContent.includes("New timing accepted"), "Lost timing acceptance");
      check(duel.querySelector(".timing").textContent.includes("-4 → +9"), "Incorrect timing score");
      check(byId("aiTest").children[2].textContent.includes("Default tactics kept"), "3v3 falsely had a past model");
      const doubles = () => byId("aiTest").children[1];
      check(doubles().textContent.includes("New tactics accepted"), "Lost 2v2 acceptance");
      check(doubles().querySelector(".timing").textContent.includes("Previous timing retained"), "Lost timing result");
      check(doubles().querySelector(".timing").textContent.includes("+9 → -4"), "Stale timing score");
      check(byId("aiStatus").textContent === "Simulation update pending", "Older model marked current");
      check(byId("aiBuildDetails").open, "Refresh collapsed build comparison");
      check(byId("aiSpawnTitle").textContent === "2 updates at next spawn", "Wrong next-spawn count");
      check(byId("aiSpawnList").textContent.includes("Steering") && byId("aiSpawnList").textContent.includes("Decisions"),
        "Missing changed components");
      check(byId("aiBuilds").textContent.includes("5678ef01") && byId("aiBuilds").textContent.includes("abcd1234"),
        "Live and ready builds missing");
      check(byId("aiModelList").firstChild.textContent.includes("Update ready"), "Simulation marked loaded too early");
      check(byId("aiModelList").lastChild.textContent.includes("Loaded"), "Current replay evidence unconfirmed");
      check(driverUpdates() === (32000).toLocaleString(), "Incorrect pending update count");
      check(byId("aiFlow").lastChild.querySelector("dd").textContent === "13", "Missing live simulation changes");
      check(byId("aiFlow").lastChild.textContent.includes("26% of 50"), "Incorrect simulation choice rate");
      check(byId("aiSkills").childElementCount === 2, "Shared skills missing");
      const mechanics = byId("aiSkills").firstChild;
      check(mechanics.querySelector("dd").textContent === (127358).toLocaleString(), "Wrong observation total");
      check(mechanics.textContent.includes("2v2 · 4"), "Missing accepted mechanics adjustments");
      check(byId("aiSkills").lastChild.querySelector("dd.mint").textContent === "106", "Wrong live skill uses");
      check(byId("aiEvidence").textContent.includes("12 / 80"), "Missing transferred forecasts for doubles");
      check(doubles().querySelector("tbody tr:last-child td").textContent === "—", "2v2 marked loaded too early");
      byId("refresh").click();
      await until(() => byId("aiStatus").textContent === "Latest simulation loaded", "Missed model promotion");
      check(byId("aiNeuralTiming").hidden, "Missing timing sample retained stale generation");
      check(library.hidden && !library.textContent, "Missing library sample retained stale replay progress");
      check(!visible("aiDrills") && !byId("aiDrillRows").childElementCount, "Missing drill report retained previous results");
      check(gpu.hidden && gpuTeam.hidden && !byId("aiNeuralTotals").textContent.includes("coordinated team decisions"),
        "Missing GPU report retained stale activity");
      check(byId("aiNeuralStatus").textContent.includes("offline") &&
        !byId("aiNeuralTotals").textContent.includes("per second"), "Offline trainer reported live throughput");
      check(byId("aiNeuralLive").textContent.includes("Driving · Gen 4") &&
        byId("aiNeuralHandoff").textContent.includes("Gen 6 at the next kickoff"), "Pending generation was marked active");
      check(byId("aiSpawnList").childElementCount === 2, "Simulation refresh erased pending code updates");
      check(byId("aiModelList").lastChild.textContent.includes("Update ready"), "Pending replay model missing");
      check(byId("aiUse").lastChild.lastChild.textContent.startsWith("Last report · "), "Stale live indicator");
      check(!byId("aiTeams").querySelector(".tag"), "Stale team counts remained live");
      check(byId("aiSkills").lastChild.querySelector("dd.mint").textContent === "107", "Awareness did not refresh");
      check(driverUpdates() === (39261).toLocaleString(), "Stale loaded model");
      check(doubles().querySelector("tbody tr:last-child td").textContent === "300", "Stale 2v2 drill count");
      byId("refresh").click();
      await until(() => byId("aiVersionStatus").textContent === "Driver offline", "Stale active driver");
      check(byId("aiNeuralLive").textContent.includes("offline") && byId("aiNeuralHandoff").textContent.includes("next driver spawn"),
        "Offline driver should check on spawn");
      check(byId("aiNeuralStatus").textContent.includes("error") && visible("aiNeuralHelp") &&
        byId("aiNeuralHelp").textContent.includes("training.log"), "Trainer issue was hidden");
      check(!byId("aiSpawnList").childElementCount && byId("aiBuilds").textContent.includes("Offline"),
        "Offline car still comparing builds");
      check(!byId("aiModelList").textContent.includes("Loaded"), "Offline car still using models");
      check(byId("aiTeams").textContent === "Self-play history", "Offline driver showed live self-play");
      check(byId("aiSelfGoals").textContent === "8 self-play goals total", "Lost self-play history");
      check(byId("aiUse").lastChild.lastChild.textContent.startsWith("Saved · "), "Missing legacy saved status");
      window.fastRevision = 9;
      await until(() => byId("aiVersionStatus").textContent === "Driver running", "Ordinary driver never returned");
      check(gpuTeam.textContent.includes("0 short plays") && !gpuTeam.textContent.includes("This generation") &&
        !gpuTeam.textContent.includes("examples used"), "Partial report invented GPU team examples or timing");
      check(gpu.textContent.includes("0 paths tested") && !gpu.textContent.includes("Average batch") &&
        !gpu.textContent.includes("targets used"), "Empty or partial GPU counts invented targets or timing");
      check(byId("aiNeuralLive").textContent.includes("Driving · Gen 6") &&
        byId("aiNeuralHandoff").textContent.includes("latest approved"), "Current neural policy not acknowledged");
      check(byId("aiTeams").textContent === "Self-play history", "Ordinary match inherited active copies");
      layout();
    }
    document.body.dataset.result = "pass";
  } catch (error) {
    document.body.dataset.result = error.message;
  }
  if (window.parent !== window) window.parent.postMessage(document.body.dataset.result, "*");
}

test(
  "the study refreshes Practice AI every second and other views every 30 seconds, preserving filters and focus",
  { skip: browser ? false : "Set CHROME_BIN to Chromium or Chrome" },
  async (t) => {
    const dir = await mkdtemp(path.join(tmpdir(), "norm-study-browser-"));
    t.after(() => rm(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 250 }));
    const page = path.join(dir, "Study.html");
    const mobile = path.join(dir, "Mobile.html");
    const source = await readFile(new URL("../../scripts/study-report.html", import.meta.url), "utf8");
    await writeFile(path.join(dir,"study-spectator.js"),spectatorBundle());
    // Desktop Chrome imposes a minimum outer width. Use a child viewport
    // so the mobile layout is tested at precisely 360 CSS pixels.
    await writeFile(
      mobile,
      "<body><script>onmessage=e=>{const frame=document.querySelector('iframe');" +
      "if(e.source!==frame.contentWindow)return;if(e.data.width)frame.width=e.data.width;" +
      "else document.body.dataset.result=e.data}</script>" +
        '<iframe src="Study.html#readiness" width="360" height="800"></iframe></body>'
    );
    const snapshots = [games.slice(0, 2), games].map((history) => modelReport(history, fitStudy));
    await writeFile(path.join(dir, "study-data.js"), "(" + fixture + ")(..." + JSON.stringify(snapshots) + ");");
    await writeFile(path.join(dir, "practice-data.js"),
      "window.polls=(window.polls||0)+1;(" + fixture + ")(null,null,window.fastRevision??window.fixtureRevision+1);");
    await writeFile(path.join(dir, "training-controls.js"),
      "if(document.currentScript.src.includes('?resources=')){window.NORM_TRAINING=window.resourceEndpoint||null;}" +
      "else{window.controlLoads=(window.controlLoads||0)+1;window.NORM_TRAINING=window.endpoint||null;}");
    // Start with no preference and then reopen the same link after an opt-out.
    for (const [width, hash, firstVisit] of [[1200, "#practice", true], [1160, "#practice", false],
      [2560, "#practice", false], [1440, ""], [360, ""]]) {
      await writeFile(
        page,
        source.replace("</body>", () => "<script>(" + verify + ")(" + firstVisit + "," +
          JSON.stringify(watchSkills) + "," + (width===1160) + ")</script></body>")
      );
      const { stdout } = await promisify(execFile)(
        browser,
        [
          "--headless",
          ...(width===1160?["--enable-unsafe-swiftshader","--use-gl=angle","--use-angle=swiftshader"]:["--disable-gpu"]),
          "--disable-extensions",
          "--disable-background-networking",
          "--no-first-run",
          "--hide-scrollbars",
          "--user-data-dir=" + path.join(dir, "profile"),
          "--window-size=" + width + (width===2560?",1440":",800"),
          "--virtual-time-budget=185000",
          "--dump-dom",
          pathToFileURL(width === 360 ? mobile : page).href + hash,
        ],
        { windowsHide: true, timeout: 45000, maxBuffer: 2 << 20 }
      );
      assert.equal(stdout.match(/<body[^>]*data-result="([^"]*)"/)?.[1], "pass", "Study width " + width);
    }
  }
);
