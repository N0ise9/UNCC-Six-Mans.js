import { createHash } from 'node:crypto';
import { uuid } from '../../src/services/companionProtocol.ts';
import { queuedFormat, supportedFormats } from './batch-formats.mjs';

const limit = 1048576;
const day = 86400000;
const reject = status => { throw Object.assign(new Error('Invalid batch request.'), { status }); };

export function batchQueue(db) {
  db.exec(`CREATE TABLE IF NOT EXISTS batches (
    link TEXT NOT NULL REFERENCES links(link) ON DELETE CASCADE, id TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'pending', digest TEXT NOT NULL, data BLOB, updated INTEGER NOT NULL, PRIMARY KEY(link,id));
    CREATE INDEX IF NOT EXISTS batch_delivery ON batches(state,updated);
    CREATE TABLE IF NOT EXISTS queue_size (singleton INTEGER PRIMARY KEY CHECK(singleton=1), bytes INTEGER NOT NULL);
    INSERT OR IGNORE INTO queue_size VALUES(1,0);
    CREATE TRIGGER IF NOT EXISTS batch_added AFTER INSERT ON batches BEGIN
      UPDATE queue_size SET bytes=bytes+coalesce(length(NEW.data),0); END;
    CREATE TRIGGER IF NOT EXISTS batch_acked AFTER UPDATE OF data ON batches BEGIN
      UPDATE queue_size SET bytes=bytes-coalesce(length(OLD.data),0)+coalesce(length(NEW.data),0); END;
    CREATE TRIGGER IF NOT EXISTS batch_deleted AFTER DELETE ON batches BEGIN
      UPDATE queue_size SET bytes=bytes-coalesce(length(OLD.data),0); END;`);
  if (!db.prepare("PRAGMA table_info(batches)").all().some(column => column.name === "replay_only")) {
    db.exec("ALTER TABLE batches ADD COLUMN replay_only INTEGER NOT NULL DEFAULT 0 CHECK(replay_only IN (0,1))");
  }
  if (!db.prepare("PRAGMA table_info(batches)").all().some(column => column.name === "replay_summary")) {
    db.exec("ALTER TABLE batches ADD COLUMN replay_summary INTEGER NOT NULL DEFAULT 0 CHECK(replay_summary IN (0,1))");
  }
  if (!db.prepare("PRAGMA table_info(batches)").all().some(column => column.name === "replay_mechanics")) {
    db.exec("ALTER TABLE batches ADD COLUMN replay_mechanics INTEGER NOT NULL DEFAULT 0 CHECK(replay_mechanics IN (0,1))");
  }
  if (!db.prepare("PRAGMA table_info(batches)").all().some(column => column.name === "format_version")) {
    db.exec("ALTER TABLE batches ADD COLUMN format_version INTEGER");
  }
  const insert = db.prepare(`INSERT INTO batches(link,id,digest,data,updated,replay_only,replay_summary,replay_mechanics,format_version)
    SELECT ?,?,?,?,?,?,?,?,? FROM queue_size WHERE singleton=1 AND bytes+?<=?
    ON CONFLICT(link,id) DO NOTHING`);
  const status = db.prepare(`SELECT state,digest,${queuedFormat} AS format FROM batches WHERE link=? AND id=?`);
  const pick = db.prepare(`SELECT link,id,format_version,length(data) AS size FROM batches WHERE state='pending'
    AND ${queuedFormat} IN (1,?,?,?,?,?,?,?,?,?,?) ORDER BY updated,rowid LIMIT 9`);
  const read = db.prepare('SELECT data FROM batches WHERE link=? AND id=?');
  const update = db.prepare("UPDATE batches SET state=?,data=NULL,updated=? WHERE link=? AND id=? AND state='pending'");
  return {
    cleanup() { db.prepare('DELETE FROM batches WHERE updated<?').run(Date.now() - 7 * day); },
    async put(req, link, id, stillAuthorized, format, hasSeriesGrant) {
      if (!uuid(id)) reject(400);
      if (req.headers['content-type']?.split(';')[0] !== 'application/gzip' || req.headers['content-encoding']) reject(415);
      if (Number(req.headers['content-length']) > limit) reject(413);
      let size = 0;
      const blocks = [];
      for await (const block of req) {
        size += block.length;
        if (size > limit) reject(413);
        blocks.push(block);
      }
      if (!stillAuthorized()) reject(401);
      const body = Buffer.concat(blocks);
      if (size < 18 || body[0] !== 31 || body[1] !== 139 || body[2] !== 8 ||
          body.readUInt32LE(size - 4) > 32 * limit) reject(422);
      const digest = createHash('sha256').update(body).digest('hex');
      if (format === 7 || format === 8) {
        const previous = status.get(link, id);
        if (previous && previous.state !== 'pending') {
          if (previous.digest !== digest || previous.format !== format) reject(409);
          return previous.state;
        }
        if (!await hasSeriesGrant()) reject(403);
      }
      if (insert.run(link, id, digest, body, Date.now(), Number(format > 1), Number(format === 3),
          Number(format === 4), format, size, 320 * limit).changes) return 'pending';
      const known = status.get(link, id);
      if (!known) reject(429);
      if (known.digest !== digest || (known.state === 'pending' && known.format !== format)) reject(409);
      return known.state;
    },
    receipts(link, ids) {
      if (!Array.isArray(ids) || ids.length > 48 || !ids.every(uuid)) reject(400);
      const result = {committed: [], pending: [], rejected: []};
      for (const id of ids) {
        const row = status.get(link,id);
        if (row) result[row.state].push(id);
      }
      return result;
    },
    pull(capabilities = {}) {
      const candidates = pick.all(...supportedFormats(capabilities)), items = [];
      let size = 0;
      for (const row of candidates) {
        if (items.length === 8 || size + row.size > 1572864) break;
        size += row.size;
        items.push({id: row.id, link: row.link, body: Buffer.from(read.get(row.link,row.id).data).toString('base64'),
          ...(row.format_version >= 7 ? {format:row.format_version} : {})});
      }
      return {items, more: candidates.length > items.length, legacy: !!db.prepare('SELECT 1 FROM pending LIMIT 1').get()};
    },
    ack(items) {
      if (!Array.isArray(items) || items.length > 8 || !items.every(x =>
        x && uuid(x.link) && uuid(x.id) && ['committed','rejected'].includes(x.status))) reject(400);
      for (const x of items) update.run(x.status,Date.now(),x.link,x.id);
    },
  };
}
