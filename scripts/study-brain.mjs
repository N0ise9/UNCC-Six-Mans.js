// Bounded policy traces. Keep weights, filenames, process and player
// identities out of the dashboard, even if future writers add more fields.
import fs from "node:fs";
import path from "node:path";
import { promisify } from "node:util";
import { gunzip } from "node:zlib";
import { architectures, rankingProgress, shadowAudit, shadowReview } from "./practice-competitive.mjs";

const count = n => Number.isSafeInteger(n) && n >= 0;
const bit = n => n === 0 || n === 1;
const within = (n, limit) => Number.isFinite(n) && Math.abs(n) <= limit;
const range = (n, limit) => within(n, limit) && n >= 0;
const vector = (v, n, valid) => Array.isArray(v) && v.length === n && v.every(valid);
const signedCredit = (v, i) => within(v, i === 0 ? 8.2 : 1);
const unit = n => Number.isInteger(n) && Math.abs(n) <= 100;
const game = n => within(n, 20_000);
const car = row => vector(row, 6, game) && bit(row[0]) && within(row[4], 10) && bit(row[5]);
const controls = row => vector(row, 8, (v, i) => i < 5 ? within(v, 1) : bit(v));
const plays = new Set(["driver", "left", "right", "press", "slow", "jump", "slide", "coast",
  "rise", "dive", "rollLeft", "rollRight", "boost", "turnLeft", "turnRight", "reverse", "dodge", "straight", "learned",
  "shoot", "clear", "strike"]);
const position = p => vector(p, 3, n => Number.isInteger(n) && within(n, 50_000));
const pathPoints = row => vector(row, 3, position);
const distances = row => vector(row, 3, n => range(n, 50_000));

function forecastDetails(data, ownSize, rivalSize) {
  if (!within(data?.gain, 100) || !range(data.sigma, 100) ||
      !distances(data.ballError) || !distances(data.carError) ||
      !Array.isArray(data.others) || data.others.length > ownSize+rivalSize-1) return;
  const { gain, sigma, ballError, carError } = data;
  const others = [];
  let allies = 0;
  for (const car of data.others) {
    if (typeof car?.ally !== "boolean" || !position(car.start) ||
        !pathPoints(car.path) || !distances(car.error)) return;
    if (car.ally) allies++;
    const { ally, start, path, error } = car;
    others.push({ ally, start, path, error });
  }
  if (allies >= ownSize || others.length-allies > rivalSize) return;
  return { gain, sigma, ballError, carError, others };
}

function signedPacket(text, size) {
  if (typeof text !== "string" || text.length !== 4*Math.ceil(size/3)) return false;
  const data = Buffer.from(text, "base64");
  return data.length === size && !data.includes(128) && data.toString("base64") === text;
}

const distribution = (values, size) => vector(values, size, p => range(p, 1)) &&
  Math.abs(values.reduce((a, b) => a+b, 0)-1) <= .0001;

// Keep each proposal independent. Invalid extra predictions must never
// remove a valid short forecast, or shift opponent indices in an uneven game.
function tacticalForecast(data, forecast) {
  if (!forecast || !count(data?.updates) || !data.updates ||
      !Array.isArray(data.horizons) || data.horizons.length !== 4) return;
  const rivals = forecast.others.filter(c => !c.ally).length;
  const horizons = [];
  for (const [i, row] of data.horizons.entries()) {
    if (row?.ms !== (i+1)*1000 || !position(row.ball) || !position(row.car) ||
        !range(row.ballError, 50_000) || !range(row.carError, 50_000) ||
        !distribution(row.first, 4) || !distribution(row.second, 4) ||
        !distribution(row.possession, 3) || !distribution(row.goal, 3) ||
        !vector(row.opponents, rivals, values => distribution(values, 3))) return;
    const { ms, ball, car, ballError, carError, first, second, possession, goal, opponents } = row;
    horizons.push({ ms, ball, car, ballError, carError, first, second, possession, goal, opponents });
  }
  return { updates:data.updates, horizons };
}

// Only the planner's pick has conditional paths. Match the visible cars in
// that exact proposal, including LAN games with uneven teams or demolitions.
function interactionTrace(row, forecast) {
  if (!forecast || row?.version !== 1 || !count(row.updates) || !signedPacket(row.network,2304)) return;
  const seats = 1+forecast.others.length;
  if (!vector(row.players,seats,p => vector(p,6,n => range(n,1))) ||
      !vector(row.futures,seats+1,(f,i) => range(f?.p,1) && pathPoints(f.path) &&
        (!i || f.p === row.players[i-1][5])) ||
      Math.abs(row.futures.reduce((sum,f) => sum+f.p,0)-1) > .0001) return;
  return { version:1, updates:row.updates, network:row.network, players:row.players,
    futures:row.futures.map(({p,path}) => ({p,path})) };
}

// A side-by-side comparison belongs to one decision. Drop the comparison,
// not the policy trace, if any option or its reference action is malformed.
function shadowPlan(row, driver, ownSize, rivalSize) {
  if (row?.version !== 1 || !count(row.updates) || !row.updates ||
      !count(row.choice) || row.choice >= 8 || !Array.isArray(row.options) || row.options.length !== 8) return;
  const learned = rankingProgress(row.learned);
  if (row.learned !== undefined && !learned) return;
  const options = [];
  for (const [i, play] of row.options.entries()) {
    if (!plays.has(play?.kind) || (i === 0) !== (play.kind === "driver") ||
        !within(play.score, 100) || !controls(play.action) ||
        (!i && play.action.some((v, j) => Math.abs(v-driver[j]) > .001)) ||
        !pathPoints(play.ball) || !pathPoints(play.car) ||
        !vector(play.touch, 4, n => range(n, 1)) ||
        Math.abs(play.touch.reduce((a, b) => a+b, 0)-1) > .0001) return;
    const { kind, score, action, ball, car, touch } = play;
    if (!learned && kind === "learned") return;
    const forecast = learned && forecastDetails(play.forecast, ownSize, rivalSize);
    const tactics = tacticalForecast(play.tactics, forecast);
    const blend = learned && vector(play.blend,3,v => range(v,1)) &&
      Math.abs(play.blend.reduce((a,b) => a+b,0)-1) <= .0001;
    const hit = play.impact;
    const impact = learned && count(hit?.ms) && hit.ms <= 1000 &&
      vector(hit.velocity,3,v => Number.isInteger(v) && within(v,6000)) &&
      vector(hit.touch,4,v => range(v,1)) && Math.abs(hit.touch.reduce((a,b)=>a+b,0)-1) <= .0001
      ? { ms:hit.ms, velocity:hit.velocity, touch:hit.touch } : null;
    options.push({ kind, score, action, ball, car, touch, ...(forecast ? { forecast } : {}),
      ...(tactics ? { tactics } : {}),
      ...(impact ? { impact } : {}), ...(blend ? { blend:play.blend } : {}) });
  }
  const result = { version:1, updates:row.updates, choice:row.choice, options, ...(learned ? { learned } : {}) };
  if (learned && signedPacket(row.network,3453)) {
    result.network = row.network;
    const interactions = interactionTrace(row.interactions, options[row.choice].forecast);
    if (interactions) result.interactions = interactions;
    if (options[row.choice].tactics &&
        vector(row.tacticalActivity, 3, (data, i) => signedPacket(data, [192,384,124][i])))
      result.tacticalActivity = row.tacticalActivity;
  }
  return result;
}

// Attention comes first in both packets. Each head sums to one within
// nearest-byte rounding, or zero when there is no history to read.
function validNetwork(text, memory = false) {
  const packetLength = memory ? 1296 : 18262;
  if (typeof text !== "string" || text.length !== 4*Math.ceil(packetLength/3)) return false;
  const bytes = Buffer.from(text, "base64");
  if (bytes.length !== packetLength || bytes.includes(128, memory ? 16 : 288) ||
      bytes.toString("base64") !== text) return false;
  let offset = 0;
  for (const length of memory ? [4] : [6, 34, 32]) {
    for (let head = 0; head < 4; head++) {
      let sum = 0;
      for (let i = 0; i < length; i++) sum += bytes[offset + 4*i + head];
      if (sum === 0 ? length === 6 : Math.abs(sum-255) > length/2) return false;
    }
    offset += 4*length;
  }
  return true;
}

function validPlan(text, lan) {
  if (typeof text !== "string" || (text.length !== 748 && (lan || text.length !== 1008))) return false;
  const data = Buffer.from(text, "base64");
  return data.length === (text.length === 748 ? 560 : 756) && !data.includes(128, 48) &&
    data.toString("base64") === text;
}

function frame(row, side, ownSize, rivalSize, lan) {
  if (!row || !count(row.tick) || !(row.clock === null || range(row.clock, 100_000)) ||
      !vector(row.score, 2, count) || !vector(row.inputs, 882, unit) ||
      !vector(row.h1, 96, unit) || !vector(row.h2, 96, unit) ||
      !controls(row.action) ||
      !vector(row.policy, 8, (v, i) => i < 5 ? within(v, 1) : range(v, 1)) ||
      !within(row.value, 1e6) || !(lan ? row.reward === null : within(row.reward, 1e6)) ||
      !vector(row.ball, 6, game) || !vector(row.cars, ownSize+rivalSize, car) ||
      row.cars[0][0] !== side || row.cars.filter(c => c[0] === side).length !== ownSize ||
      !Array.isArray(row.path) || row.path.length > 15 || !row.path.every(p => vector(p, 3, game)) ||
      !vector(row.read, 7, game)) return null;
  const { tick, clock, score, inputs, h1, h2, action, policy, value, reward, ball, cars, path, read } = row;
  const [boost, speed, eta, rival, danger, kickoff, role] = read;
  if (!range(boost, 100) || !range(speed, 3000) || !range(eta, 3) || !range(rival, 4) ||
      !bit(danger) || !bit(kickoff) || ![0, 1, 2].includes(role)) return null;
  const data = { tick, clock, score, inputs, h1, h2, action, policy, value, reward, ball, cars, path, read };
  // Legacy clips have yaw alone. A malformed pose or box loses only its
  // optional geometry and can never shift another car into that seat.
  if (Array.isArray(row.attitude) && row.attitude.length === cars.length) {
    data.attitude = row.attitude.map((axes, i) => {
      if (cars[i][5] || !vector(axes, 6, v => within(v, 1.005))) return null;
      const [x,y,z,u,v,w] = axes;
      return Math.abs(x*x+y*y+z*z-1) < .006 && Math.abs(u*u+v*v+w*w-1) < .006 &&
        Math.abs(x*u+y*v+z*w) < .006 ? axes : null;
    });
  }
  if (Array.isArray(row.hitboxes) && row.hitboxes.length === cars.length)
    data.hitboxes = row.hitboxes.map(box =>
      vector(box, 6, (v, i) => i < 3 ? v > 0 && range(v, 300) : within(v, 150)) ? box : null);
  return data;
}

const clipLimit = 15 * 15; // 15 seconds at 15 decisions per second.

function project(row, source) {
  const lan = source === "lan";
  if (row?.version !== 1 || row.source !== source || !count(row.generation) ||
      !count(row.updated) || row.updated > 8.64e15 || !bit(row.side) || ![1, 2, 3].includes(row.mode) ||
      !Array.isArray(row.frames) || !row.frames.length || row.frames.length > (lan ? 12 : clipLimit)) return null;
  const { version, driver, generation, updated, rival, side, mode } = row;
  // Only LAN can have uneven teams. Counts are ordered Blue, Orange,
  // while the leading car and forecast paths are relative to Norm's side.
  const teamSizes = lan ? row.teamSizes : undefined;
  if (teamSizes !== undefined && (!vector(teamSizes, 2, n => [1, 2, 3].includes(n)) ||
      Math.max(...teamSizes) !== mode)) return null;
  const ownSize = teamSizes?.[side] ?? mode, rivalSize = teamSizes?.[1-side] ?? mode;
  const league = row.leagueUpdate;
  const design = driver === "autonomous" && architectures.includes(row.architecture) &&
    row.hiddenWidth === (row.architecture === "large" ? 512 : row.architecture === "baseline" ? 96 : 128);
  if (lan) {
    if (league !== undefined || rival !== "LAN" || !["autonomous", "assisted"].includes(driver)) return null;
  } else {
    if (driver !== "autonomous") return null;
    if (row.architecture !== undefined) {
      // All cars in a design trial use this policy. An old "self" clip without
      // a league identity must never be presented as a design comparison.
      if (!design || row.precision !== true || rival !== "self" || !count(league) || league >= generation) return null;
    } else if (league !== undefined) {
      // Older league clips can predate the opponent label or show Nexto.
      if (!count(league) || league > generation || ![undefined, "Nexto", "Champion"].includes(rival)) return null;
    } else if (!["Nexto", "protected", "self", "standard"].includes(rival)) return null;
  }
  const frames = [];
  const full = design && row.architecture === "large" && row.frames[0]?.network !== undefined;
  let match;
  if (!lan && design && row.architecture === "large" && row.match !== undefined) {
    const { id, start, done, score } = row.match ?? {};
    if (!count(id) || !id || id > 8.64e15 || !count(start) || !count(start+row.frames.length) ||
        typeof done !== "boolean" || !vector(score, 2, count)) return null;
    match = { id, start, done, score };
  }
  const dated = match && row.frames[0]?.leagueUpdate !== undefined;
  // Only the full self-play recorder identifies the update on each frame
  // when combining windows. Keep the original caps for all other feeds.
  const windowLimit = lan ? 6 : 96;
  if ((full || match) && !(full && dated) && row.frames.length > windowLimit) return null;
  if (!full && row.frames.length > 180) return null;
  for (const raw of row.frames) {
    const sample = frame(raw, side, ownSize, rivalSize, lan);
    if (!sample || (frames.length && sample.tick <= frames.at(-1).tick)) return null;
    if (match) {
      if (sample.tick !== frames.length) return null;
      // A continuous clip can span several optimizer updates. Old single
      // windows carry only the packet-level update.
      if (dated) {
        if (!count(raw.leagueUpdate) || raw.leagueUpdate > league ||
            raw.leagueUpdate < (frames.at(-1)?.leagueUpdate ?? 0) ||
            (frames.length+1 === row.frames.length && raw.leagueUpdate !== league)) return null;
        sample.leagueUpdate = raw.leagueUpdate;
      } else if (raw.leagueUpdate !== undefined) return null;
      if (typeof raw.overtime === "boolean") sample.overtime = raw.overtime;
      const next = row.frames[sample.tick+1]?.score ?? match.score;
      if (!vector(next,2,count) || next.some((v,i) => v < sample.score[i]) ||
          next[0]-sample.score[0]+(next[1]-sample.score[1]) > 1) return null;
    }
    if (full) {
      if (!validNetwork(raw.network)) return null;
      sample.network = raw.network;
      const shadow = shadowPlan(raw.shadow, sample.action, ownSize, rivalSize);
      if (shadow) sample.shadow = shadow;
      if (raw.planning !== undefined || row.frames[0].planning !== undefined) {
        if (!validPlan(raw.planning, lan) || raw.planning.length !== row.frames[0].planning?.length) return null;
        sample.planning = raw.planning;
      }
      if (raw.memory !== undefined || row.frames[0].memory !== undefined) {
        if (!sample.planning || !validNetwork(raw.memory, true) || row.frames[0].memory === undefined) return null;
        sample.memory = raw.memory;
      }
    }
    if (league !== undefined && raw.boost) {
      const { mid, burn, pickup, end } = raw.boost;
      if (bit(mid) && typeof burn === "boolean" && range(pickup, 100) && range(end, 100))
        sample.boost = { mid, burn, pickup, end };
    }
    // Only the self-play recorder can attest to both halves of the command.
    // Ignore inconsistent optional details without losing a whole match.
    if (!lan && design && row.architecture === "large" && vector(raw.midButtons, 3, bit) &&
        (!sample.boost || raw.midButtons[1] === sample.boost.mid) &&
        raw.midButtons.some((v, i) => v !== sample.action[5+i]))
      sample.midButtons = raw.midButtons;
    if (league !== undefined && row.contactCredit === true) {
      const expanded = Array.isArray(raw.credits) && [17, 25, 26, 27].includes(raw.credits.length) &&
        raw.credits.every(signedCredit);
      const legacy = vector(raw.credits, 4, (v, i) => i === 0 ? within(v, 8) : range(v, .1));
      // Each component is rounded independently before the trainer writes it.
      if ((expanded || legacy) && Math.abs(raw.credits.reduce((sum, v) => sum + v, 0) - sample.reward)
          <= (expanded ? .00012 : .00003))
        sample.credits = raw.credits;
    }
    frames.push(sample);
  }
  const audit = full && !lan && shadowAudit(row.shadowAudit);
  const review = full && !lan && shadowReview(row.shadowReview);
  return { version, source, driver, generation, updated, rival, side, mode, frames,
    ...(teamSizes ? { teamSizes } : {}),
    ...(match ? { match } : {}),
    ...(match && typeof row.competitive === "boolean" ? { competitive: row.competitive } : {}),
    ...(lan && design && ["champion", "league"].includes(row.lanDriver) &&
      count(row.lanUpdate) && row.lanUpdate < generation ? {lanDriver:row.lanDriver, lanUpdate:row.lanUpdate} : {}),
    ...(audit ? { shadowAudit:audit } : {}),
    ...(review ? { shadowReview:review } : {}),
    ...(design ? { architecture:row.architecture, hiddenWidth:row.hiddenWidth } : {}),
    ...(typeof row.precision === "boolean" ? { precision: row.precision } : {}),
    ...(league !== undefined && row.contactCredit === true ? { contactCredit: true } : {}),
    ...(league === undefined ? {} : { leagueUpdate: league }) };
}

// Only manifests are polled. Large recordings stay on disk and the browser
// requests a single rollout at a time, even when seeking into overtime.
const unzip = promisify(gunzip);
const maxChunkBytes = 16 * 1024 * 1024;
const isFolder = file => fs.lstatSync(file, { throwIfNoEntry:false })?.isDirectory();

function manifest(folder, id) {
  const dir = path.join(folder, String(id));
  const file = path.join(dir, "manifest.json");
  try {
    if (!isFolder(dir)) return;
    const stat = fs.lstatSync(file);
    if (!stat.isFile() || !stat.size || stat.size > 16384) return;
    const data = JSON.parse(fs.readFileSync(file, "utf8"));
    const { mode, side, updated, length, score, done, starts } = data;
    if (data.version !== 1 || data.id !== id || ![1,2,3].includes(mode) || !bit(side) ||
        !count(updated) || updated > 8.64e15 || !count(length) || !length || length > 15000 ||
        !vector(score, 2, count) || typeof done !== "boolean" ||
        !Array.isArray(starts) || starts.length > 1024 || starts[0] !== 0) return;
    for (const [i, start] of starts.entries()) {
      const size = (starts[i+1] ?? length) - start;
      if (!count(start) || size < 1 || size > 96) return;
    }
    return { id, mode, side, updated, length, score, done, starts };
  } catch { /* The rolling recorder may have just retired this directory. */ }
}

function recordings(folder) {
  const games = [];
  const dir = fs.opendirSync(folder);
  try {
    // A healthy cache has only a handful of games. Bound enumeration even
    // if something else starts writing files in the recording directory.
    for (let i=0; i<32; i++) {
      const entry = dir.readSync();
      if (!entry) break;
      if (!entry.isDirectory() || !/^[1-9]\d{0,14}$/.test(entry.name)) continue;
      const game = manifest(folder, Number(entry.name));
      if (game) games.push(game);
    }
  } finally {
    dir.closeSync();
  }
  return games.sort((a,b) => b.done-a.done || b.updated-a.updated || b.id-a.id);
}

async function readChunk(file, size) {
  try {
    const bytes = await fs.promises.readFile(file);
    if (bytes.length !== size) return null;
    const raw = await unzip(bytes, { maxOutputLength:maxChunkBytes });
    return project(JSON.parse(raw.toString("utf8")), "training");
  } catch {
    return null;
  }
}

function archiveReader(folder, pulse) {
  const root = path.join(folder, "brain-games");
  // A second reader of the same rollout can share an in-flight decode.
  // Do not accumulate a full match worth of activations in the watcher.
  const chunks = new Map();
  return async query => {
    const missing = query.games ? { games:[] } : { sample:null };
    const lease = id => pulse(path.join(root, String(id), "watch"));
    try {
      if (!isFolder(folder) || !isFolder(root)) return missing;
      if (query.games) {
        const games = recordings(root);
        if (games.some(g => g.done && g.id === query.watch)) lease(query.watch);
        return { games };
      }
      const { game:id, start } = query;
      if (!count(id) || !id || !count(start)) return missing;
      const game = manifest(root, id);
      if (!game?.done) return missing;
      const index = game.starts.indexOf(start);
      if (index < 0) return missing;
      const end = game.starts[index+1] ?? game.length;
      const final = end === game.length;
      const file = path.join(root, String(id), start+".json.gz");
      const stat = fs.lstatSync(file);
      if (!stat.isFile() || !stat.size || stat.size > maxChunkBytes) return missing;
      lease(id);
      const key = [id, start, stat.ino, stat.size, stat.mtimeMs].join("/");
      if (!chunks.has(key)) {
        if (chunks.size >= 2) chunks.delete(chunks.keys().next().value);
        chunks.set(key, readChunk(file, stat.size));
      }
      const sample = await chunks.get(key);
      const match = sample?.match;
      if (match?.id !== id || match.start !== start || match.done !== final ||
          sample.mode !== game.mode || sample.side !== game.side || sample.frames.length !== end-start ||
          !sample.frames[0].network || !count(sample.frames[0].leagueUpdate) ||
          match.score.some((v, i) => final ? v !== game.score[i] : v > game.score[i])) return missing;
      return { sample };
    } catch {
      return missing;
    }
  };
}

export function brainReader(home) {
  const folder = path.join(home, "match");
  const cache = new Map();
  const nextPulse = new Map();

  // Short previews and LAN snapshots opt in separately. Reading a finished
  // game only renews its lease, avoiding a duplicate live preview export.
  function pulse(marker) {
    const now = Date.now();
    if (now < nextPulse.get(marker)) return;
    if (nextPulse.size >= 16) {
      for (const [name, expiry] of nextPulse) if (expiry <= now) nextPulse.delete(name);
    }
    nextPulse.set(marker, now + 3000);
    try {
      if (!isFolder(folder)) return;
      const stat = fs.lstatSync(marker, { throwIfNoEntry: false });
      if (!stat) fs.writeFileSync(marker, "", { flag: "wx", mode: 0o600 });
      else if (stat.isFile() && stat.nlink === 1) fs.utimesSync(marker, now/1000, now/1000);
    } catch { /* Read-only locations can still show the most recent sample. */ }
  }

  const archive = archiveReader(folder, pulse);
  return (source, query) => {
    if (source !== "training" && source !== "lan") return { sample: null };
    if (source === "training" && query) return archive(query);
    pulse(path.join(folder, source === "lan" ? "brain-watch" : "brain-training-watch"));
    const file = path.join(folder, source === "lan" ? "brain-lan.json" : "brain-training.json");
    try {
      const stat = fs.lstatSync(file, { throwIfNoEntry: false });
      // Up to five additional car paths and errors per proposal, still
      // bounded to six LAN frames or one 225-decision self-play clip.
      // Each of the eight proposals can carry four more tactical deadlines.
      if (!stat?.isFile() || !stat.size || stat.size > (source === "lan" ? 500_000 : 18_000_000))
        return { sample: null };
      // Reuse the validated projection across polls, including when paused.
      const stamp = [stat.ino, stat.mtimeMs, stat.size].join("/");
      const previous = cache.get(source);
      if (previous?.stamp === stamp) return { sample: previous.sample };
      const sample = project(JSON.parse(fs.readFileSync(file, "utf8")), source);
      cache.set(source, { stamp, sample });
      return { sample };
    } catch {
      return { sample: null };
    }
  };
}
