import { createHash, randomBytes, timingSafeEqual } from 'node:crypto';
import { createReadStream, statSync } from 'node:fs';
import { createServer } from 'node:http';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { batchQueue } from './batches.mjs';
import { uploadFormat } from './batch-formats.mjs';
import { analyticsOriginFor, sendWebResponse, sqliteAnalytics } from './analytics.mjs';
import { noteCompanionSettings, pendingCompanionSettings, acknowledgeCompanionSettings } from '../cloudflare/companion-settings.mjs';
import { pairedDevices, publishDeviceProfiles, readDeviceProfile, requestDeviceProfiles, noteCompanionVersion, pendingCompanionVersions, acknowledgeCompanionVersions } from '../cloudflare/device-profile.mjs';
import { publishSeriesScope, readSeriesScopes, scopeExpiry } from '../cloudflare/series-scopes.mjs';
import { analyticsData, analyticsRateBucket, clearAnalytics, finishAnalytics, nextAnalyticsJob, openAnalytics, redeemAnalytics } from '../cloudflare/analytics.mjs';
import { finishWalkthrough, nextWalkthroughJob, walkthroughData } from '../cloudflare/walkthrough.mjs';
import { object, playerId, snowflake, uuid, validEntry } from '../../src/services/companionProtocol.ts';

const hash = value => createHash('sha256').update(value).digest();
const secret = () => randomBytes(32).toString('base64url');
const isSecret = v => typeof v === 'string' && /^[a-zA-Z0-9_-]{43}$/.test(v);
const fail = status => { throw Object.assign(new Error('Request rejected'), { status }); };
const day = 86400000;
const maxBody = 48 * 1024;
const appName = 'Norm Companion App';
const downloadName = appName + '.exe';
const downloadPath = '/download/' + encodeURIComponent(downloadName);
const publicFiles = new URL('../cloudflare/public/', import.meta.url);
const assetTypes = { css: 'text/css; charset=utf-8', js: 'text/javascript; charset=utf-8', mjs: 'text/javascript; charset=utf-8', png: 'image/png', webp: 'image/webp', woff2: 'font/woff2', txt: 'text/plain; charset=utf-8' };
async function jsonBody(req, cap = maxBody) {
  if (req.headers['content-type']?.split(';')[0].trim() !== 'application/json') fail(415);
  if (Number(req.headers['content-length']) > cap) fail(413);
  const chunks = [];
  let size = 0;
  for await (const chunk of req) {
    size += chunk.length;
    if (size > cap) fail(413);
    chunks.push(chunk);
  }
  try {
    const body = JSON.parse(Buffer.concat(chunks).toString('utf8'));
    if (object(body)) return body;
  } catch { /* invalid JSON */ }
  fail(400);
}

export function createRelay({ filename, adminKey, downloadFile, publicOrigin }) {
  if (!adminKey || Buffer.byteLength(adminKey) < 32) throw new Error('Set a random NORM_RELAY_KEY of at least 32 bytes.');
  const releasePath = downloadFile instanceof URL ? fileURLToPath(downloadFile) : downloadFile;
  const binaryPath = releasePath && statSync(releasePath, { throwIfNoEntry: false })?.isDirectory()
    ? path.join(releasePath, downloadName) : releasePath;
  const manifestPath = binaryPath && path.join(path.dirname(binaryPath), 'update.json');
  const adminHash = hash(adminKey);
  const analyticsOrigin = analyticsOriginFor(publicOrigin);
  const db = new DatabaseSync(filename);
  db.exec('PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON; PRAGMA secure_delete=ON;');
  db.exec([
    'CREATE TABLE IF NOT EXISTS links (link TEXT PRIMARY KEY, guild TEXT NOT NULL, user TEXT NOT NULL, player TEXT NOT NULL,',
    'code BLOB UNIQUE, expires INTEGER, token BLOB UNIQUE);',
    'CREATE TABLE IF NOT EXISTS revoked (link TEXT PRIMARY KEY, expires INTEGER NOT NULL);',
    'CREATE TABLE IF NOT EXISTS pending (id INTEGER PRIMARY KEY AUTOINCREMENT, link TEXT NOT NULL REFERENCES links(link) ON DELETE CASCADE,',
    'capture TEXT NOT NULL, seq INTEGER NOT NULL, data TEXT NOT NULL, created INTEGER NOT NULL, UNIQUE(link,capture,seq));',
    'CREATE INDEX IF NOT EXISTS pending_age ON pending(created);',
  ].join(' '));
  const prep = sql => db.prepare(sql);
  const batches = batchQueue(db);
  const execTx = fn => {
    db.exec('BEGIN IMMEDIATE');
    try { const result = fn(); db.exec('COMMIT'); return result; }
    catch (error) { db.exec('ROLLBACK'); throw error; }
  };
  const analytics = sqliteAnalytics(db, execTx);
  const insert = prep('INSERT INTO pending(link,capture,seq,data,created) VALUES(?,?,?,?,?) ON CONFLICT DO NOTHING');
  const findToken = prep('SELECT link FROM links WHERE token=?');
  const revoked = prep('SELECT 1 FROM revoked WHERE link=?');
  const revoke = link => {
    prep('INSERT OR REPLACE INTO revoked VALUES(?,?)').run(link, Date.now() + day);
    prep('UPDATE series_scopes SET withdrawn=1 WHERE series IN (SELECT series FROM series_scope_grants WHERE link=?)').run(link);
    prep('DELETE FROM links WHERE link=?').run(link);
  };
  const cleanup = () => {
    batches.cleanup();
    prep('DELETE FROM pending WHERE created < ?').run(Date.now() - 7 * day);
    prep('UPDATE links SET code=NULL WHERE expires < ? AND code IS NOT NULL').run(Date.now());
    prep('DELETE FROM links WHERE token IS NULL AND code IS NULL').run();
    prep('DELETE FROM revoked WHERE expires < ?').run(Date.now());
    const time = Math.floor(Date.now() / 1000);
    prep('DELETE FROM analytics_access WHERE expires<=?').run(time);
    prep('DELETE FROM series_scopes WHERE refreshed<?').run(scopeExpiry(time));
    prep('DELETE FROM analytics_snapshots WHERE expires<=?').run(time);
    prep('DELETE FROM walkthrough_jobs WHERE expires<=?').run(time);
  };
  cleanup();
  const timer = setInterval(cleanup, 60000).unref();
  // Limit requests before reading/parsing data. Fixed-size maps bound unauthenticated memory use.
  const budgets = new Map();
  const limit = (key, allowance) => {
    const bucket = Math.floor(Date.now() / 60000);
    const old = budgets.get(key);
    const used = old?.bucket === bucket ? old.used + 1 : 1;
    if (used > allowance || (!old && budgets.size >= 8192)) fail(429);
    budgets.set(key, { bucket, used });
  };
  const sweep = setInterval(() => {
    const now = Math.floor(Date.now() / 60000);
    for (const [k, v] of budgets) if (v.bucket < now) budgets.delete(k);
  }, 60000).unref();
  const batch = prep('SELECT id,link,capture,seq,data FROM pending ORDER BY id LIMIT 200');
  const json = (res, value, status = 200) => {
    res.writeHead(status, { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' });
    res.end(JSON.stringify(value));
  };
  const server = createServer({ maxHeaderSize: 8192, requestTimeout: 15000, headersTimeout: 10000 }, async (req, res) => {
    try {
      res.setHeader('X-Content-Type-Options', 'nosniff');
      res.setHeader('Referrer-Policy', 'no-referrer');
      const route = req.method + ' ' + req.url;
      if (req.method === 'GET' || req.method === 'HEAD') {
        const pathname = req.url.split('?')[0];
        if (downloadFile && (pathname === '/' || pathname === '/companion/')) {
          res.writeHead(302, { Location: '/companion' }); return res.end();
        }
        const asset = /^\/companion-assets\/([a-z0-9-]+)\.(css|js|mjs|png|webp|woff2|txt)$/.exec(pathname);
        const executable = pathname === downloadPath || pathname === '/download/NormCompanion.exe';
        const manifest = pathname === '/download/update.json';
        const dashboard = pathname === '/analytics';
        if (dashboard || asset || (downloadFile && (pathname === '/companion' || executable || manifest))) {
          const file = executable ? binaryPath : manifest ? manifestPath : new URL(asset ? pathname.slice(1) : dashboard ? 'analytics.html' : 'companion.html', publicFiles);
          const info = statSync(file, { throwIfNoEntry: false });
          if (!info?.isFile()) fail(404);
          const type = executable ? 'application/octet-stream' : manifest ? 'application/json' : asset ? assetTypes[asset[2]] : 'text/html; charset=utf-8';
          const contentPolicy = "default-src 'none'; style-src 'self'; img-src 'self'; font-src 'self'; frame-ancestors 'none'; base-uri 'none'";
          const pagePolicy = dashboard || pathname === '/companion' ? contentPolicy + "; script-src 'self'; form-action 'none'" : contentPolicy;
          res.setHeader('Content-Security-Policy', dashboard ? pagePolicy + "; connect-src 'self'" : pagePolicy);
          if (dashboard) res.setHeader('X-Robots-Tag', 'noindex');
          if (manifest || executable) res.setHeader('Cache-Control', 'no-cache');
          if (executable) res.setHeader('Content-Disposition', `attachment; filename="${downloadName}"`);
          res.writeHead(200, { 'Content-Type': type, 'Content-Length': info.size });
          if (req.method === 'HEAD') return res.end();
          return createReadStream(file).on('error', () => res.destroy()).pipe(res);
        }
      }
      const bearer = (req.headers.authorization || '').match(/^Bearer ([^\s]{1,512})$/)?.[1];
      if (req.url.startsWith('/v1/admin/') || req.url.startsWith('/v2/admin/')) {
        if (!bearer || !timingSafeEqual(hash(bearer), adminHash)) fail(401);
        const b = await jsonBody(req, ['POST /v2/admin/analytics/result','POST /v2/admin/walkthrough/result'].includes(route) ? 1024 * 1024 : maxBody);
        if (route === 'POST /v2/admin/analytics/open') return await sendWebResponse(res, await openAnalytics(analytics, analyticsOrigin(req), b));
        if (route === 'POST /v2/admin/device/profiles') return await sendWebResponse(res, await publishDeviceProfiles(analytics, b));
        if (route === 'POST /v2/admin/device/settings/ack') return await sendWebResponse(res, await acknowledgeCompanionSettings(analytics, b));
        if (route === 'POST /v2/admin/device/versions/ack') return await sendWebResponse(res, await acknowledgeCompanionVersions(analytics, b));
        if (route === 'POST /v2/admin/device/paired') return await sendWebResponse(res, await pairedDevices(analytics, b));
        if (route === 'POST /v2/admin/series/scope') return await sendWebResponse(res, await publishSeriesScope(analytics, b));
        if (route === 'POST /v2/admin/analytics/result') return await sendWebResponse(res, await finishAnalytics(analytics, b));
        if (route === 'POST /v2/admin/walkthrough/result') return await sendWebResponse(res, await finishWalkthrough(analytics, b));
        if (route === 'POST /v2/admin/analytics/clear') return await sendWebResponse(res, await clearAnalytics(analytics, b));
        if (route === 'POST /v2/admin/health') return json(res, {protocol: 2});
        if (route === 'POST /v2/admin/pull') {
          const page = batches.pull(b);
          const job = b.analytics === true ? await nextAnalyticsJob(analytics) : null;
          const walkthrough = b.walkthrough === true ? await nextWalkthroughJob(analytics) : null;
          const profileRequests = b.deviceProfiles === true ? await requestDeviceProfiles(analytics) : [];
          const versions = b.companionVersions === true ? await pendingCompanionVersions(analytics).catch(() => []) : [];
          const snapshots = b.companionSettings === true ? await pendingCompanionSettings(analytics).catch(() => []) : [];
          return json(res, { ...page, ...(job ? { analytics: job } : {}), ...(walkthrough ? {walkthrough} : {}),
            ...(profileRequests.length ? {profileRequests} : {}), ...(versions.length ? {companionVersions: versions} : {}),
            ...(snapshots.length ? {companionSettings: snapshots} : {}) });
        }
        if (route === 'POST /v2/admin/ack') {
          execTx(() => batches.ack(b.items));
          return json(res, {});
        }
        if (route === 'POST /v1/admin/enroll') {
          if (!uuid(b.link) || !snowflake(b.guild) || !snowflake(b.user) || !playerId(b.playerId)) fail(400);
          if (revoked.get(b.link)) fail(403);
          const code = secret();
          const result = prep('INSERT INTO links(link,guild,user,player,code,expires) VALUES(?,?,?,?,?,?) ON CONFLICT(link) DO UPDATE SET code=excluded.code, expires=excluded.expires WHERE guild=excluded.guild AND user=excluded.user AND player=excluded.player')
            .run(b.link, b.guild, b.user, b.playerId, hash(code), Date.now() + 600000);
          if (!result.changes) fail(409);
          return json(res, { code });
        }
        if (route === 'POST /v1/admin/revoke') {
          if (!uuid(b.link)) fail(400);
          execTx(() => revoke(b.link));
          return json(res, {});
        }
        if (route === 'POST /v1/admin/pull') {
          return json(res, { items: batch.all().map(({ data, ...item }) => ({ ...item, record: JSON.parse(data) })) });
        }
        if (route === 'POST /v1/admin/ack') {
          if (!Array.isArray(b.ids) || b.ids.length > 200 || !b.ids.every(id => Number.isSafeInteger(id) && id > 0)) fail(400);
          const del = prep('DELETE FROM pending WHERE id=?');
          execTx(() => b.ids.forEach(id => del.run(id)));
          return json(res, {});
        }
        fail(404);
      }
      if (route === 'POST /v1/pair') {
        limit('pair/global', 240);
        const b = await jsonBody(req);
        if (!isSecret(b.code) || !playerId(b.playerId)) fail(400);
        const token = secret();
        const pairedAt = Date.now();
        const result = prep('UPDATE links SET token=?,code=NULL,paired_since=coalesce(paired_since,?) WHERE code=? AND player=? AND expires>=?')
          .run(hash(token), pairedAt, hash(b.code), b.playerId, pairedAt);
        if (!result.changes) fail(403);
        return json(res, { protocol: 2, token });
      }
      if (route === 'POST /v2/analytics/session' || route === 'GET /v2/analytics/data' || route === 'GET /v2/analytics/walkthrough') {
        const bucket = req.method === 'GET' ? analyticsRateBucket(req.headers['x-analytics-part'], req.headers['x-analytics-request']) : 0;
        limit('analytics/browser/' + req.socket.remoteAddress + '/' + bucket, 240);
        const origin = analyticsOrigin(req);
        const request = new Request(origin + req.url, { headers: req.headers, method: req.method,
          ...(req.method === 'POST' ? { body: req, duplex: 'half' } : {}) });
        if (route === 'GET /v2/analytics/walkthrough') return await sendWebResponse(res, await walkthroughData(request,analytics));
        const response = req.method === 'POST' ? await redeemAnalytics(request, analytics, origin) : await analyticsData(request, analytics);
        return await sendWebResponse(res, response);
      }
      const format = uploadFormat(req.url);
      const batchUpload = req.method === 'PUT' && format !== 0;
      const scopeRequest = req.method === 'GET' && req.url.split('?')[0] === '/v2/series/scopes';
      const profileRequest = req.method === 'GET' && req.url.split('?')[0] === '/v2/device/profile';
      const settingsRequest = route === 'POST /v2/device/settings';
      const v2Device = settingsRequest || route === 'POST /v2/analytics/open' || route === 'POST /v2/receipts' || scopeRequest || profileRequest || batchUpload;
      if (!isSecret(bearer) && v2Device) return json(res, {error: 'invalid_device', protocol: 2}, 401);
      if (!isSecret(bearer)) fail(401);
      const link = findToken.get(hash(bearer))?.link;
      if (!link && v2Device) return json(res, {error: 'invalid_device', protocol: 2}, 401);
      if (!link) fail(401);
      if (profileRequest || route === 'POST /v2/receipts')
        await noteCompanionVersion(analytics, hash(bearer), req.headers['user-agent']).catch(() => {});
      if (settingsRequest) {
        limit('settings/' + link, 30);
        return await sendWebResponse(res, await noteCompanionSettings(analytics, hash(bearer), await jsonBody(req, 1024)));
      }
      if (profileRequest) {
        if (req.url.includes('?')) fail(400);
        limit('profile/' + link, 30);
        return await sendWebResponse(res, await readDeviceProfile(analytics, hash(bearer)));
      }
      if (scopeRequest) {
        limit('series/' + link, 30);
        const {searchParams} = new URL(req.url,'http://localhost');
        if (searchParams.size && (searchParams.size !== 1 || !searchParams.has('at'))) fail(400);
        return json(res, {scopes:await readSeriesScopes(analytics, link, searchParams.get('at'),
          req.headers['x-norm-series-version'] === '8')});
      }
      if (route === 'POST /v2/analytics/open') {
        limit('analytics/open/' + link, 20);
        if (req.headers['content-type']) {
          if (Object.keys(await jsonBody(req, 16 * 1024)).length) fail(400);
        } else if (req.headers['transfer-encoding'] || Number(req.headers['content-length']) > 0) fail(415);
        return await sendWebResponse(res, await openAnalytics(analytics, analyticsOrigin(req), null, hash(bearer)));
      }
      if (route === 'POST /v2/receipts') {
        limit('receipts/' + link, 30);
        const body = await jsonBody(req);
        return json(res, batches.receipts(link, body.ids));
      }
      if (batchUpload) {
        limit('batches/' + link, 10);
        const id = req.url.slice(req.url.lastIndexOf('/') + 1);
        if (req.url.split('/').length !== 4) fail(400);
        const state = await batches.put(req, link, id, () => !!findToken.get(hash(bearer)), format,
          async () => (await readSeriesScopes(analytics, link)).length > 0);
        return json(res, { status: state }, state === 'committed' ? 200 : state === 'pending' ? 202 : 422);
      }
      if (route === 'DELETE /v1/device') {
        // End only this device grant. A verified member can request another pairing code.
        prep('DELETE FROM links WHERE link=?').run(link);
        return json(res, {});
      }
      if (route !== 'POST /v1/records') fail(404);
      limit(link, 180);
      const b = await jsonBody(req);
      if (!Array.isArray(b.records) || !b.records.length || b.records.length > 24 ||
          !b.records.every(e => validEntry(e) && Object.keys(e).length === 3 &&
            !e.record.kind.startsWith('replay') && !e.record.kind.startsWith('series'))) fail(400);
      if (!findToken.get(hash(bearer))) fail(401); // Grant may have changed while reading the body.
      execTx(() => {
        for (const e of b.records) insert.run(link, e.capture, e.seq, JSON.stringify(e.record), Date.now());
        if (prep('SELECT count(*) AS n FROM pending WHERE link=?').get(link).n > 25000 ||
            prep('SELECT count(*) AS n FROM pending').get().n > 500000) fail(429);
      });
      json(res, {});
    } catch (error) {
      if (!res.headersSent && !res.destroyed) {
        if (error.retry) res.setHeader('Retry-After', String(error.retry));
        json(res, { error: 'Request could not be accepted.' }, error.status ?? 500);
      }
    }
  });
  server.maxConnections = 256;
  server.setTimeout(15000, socket => socket.destroy());
  server.once('close', () => { clearInterval(timer); clearInterval(sweep); db.close(); });
  return server;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const app = createRelay({ filename: process.env.NORM_RELAY_DB || 'norm-relay.sqlite',
    adminKey: process.env.NORM_RELAY_KEY, downloadFile: process.env.NORM_COMPANION_FILE,
    publicOrigin: process.env.NORM_RELAY_DOMAIN ? 'https://' + process.env.NORM_RELAY_DOMAIN : undefined });
  app.listen(Number(process.env.PORT || 8095), process.env.NORM_RELAY_BIND || '127.0.0.1');
  for (const event of ['SIGINT', 'SIGTERM']) process.on(event, () => app.close());
}
