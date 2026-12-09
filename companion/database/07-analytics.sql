BEGIN;
SET LOCAL lock_timeout = '5s';
DO $$ BEGIN
  IF current_database() <> 'NormPlayerStats' THEN RAISE EXCEPTION 'Expected NormPlayerStats'; END IF;
END $$;
-- Retain the representative frame and event sequence IDs so overlapping uploads can be merged exactly.
CREATE TABLE IF NOT EXISTS norm_stats.analytics_minutes (
  member_id uuid NOT NULL REFERENCES norm_stats.members(id) ON DELETE CASCADE,
  capture uuid NOT NULL, minute timestamptz NOT NULL, observations jsonb NOT NULL,
  measured double precision[] NOT NULL, first_at timestamptz, last_at timestamptz,
  PRIMARY KEY(member_id,capture,minute)
);
CREATE TABLE IF NOT EXISTS norm_stats.analytics_archives (
  member_id uuid NOT NULL, id uuid NOT NULL, indexed boolean NOT NULL DEFAULT false,
  PRIMARY KEY(member_id,id),
  FOREIGN KEY(member_id,id) REFERENCES norm_stats.telemetry_batches(member_id,id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS analytics_archives_pending ON norm_stats.analytics_archives(member_id,id) WHERE NOT indexed;
ALTER TABLE norm_stats.analytics_archives ADD COLUMN IF NOT EXISTS retry_after timestamptz;
CREATE OR REPLACE FUNCTION norm_stats.queue_archive_analytics() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  INSERT INTO norm_stats.analytics_archives(member_id,id) VALUES (NEW.member_id,NEW.id);
  RETURN NEW;
END $$;
CREATE OR REPLACE TRIGGER queue_archive_analytics AFTER INSERT ON norm_stats.telemetry_batches
FOR EACH ROW EXECUTE FUNCTION norm_stats.queue_archive_analytics();
INSERT INTO norm_stats.analytics_archives(member_id,id)
SELECT member_id,id FROM norm_stats.telemetry_batches ON CONFLICT DO NOTHING;
CREATE TABLE IF NOT EXISTS norm_stats.analytics_legacy (
  member_id uuid NOT NULL REFERENCES norm_stats.members(id) ON DELETE CASCADE,
  capture uuid NOT NULL, pending_from integer, PRIMARY KEY(member_id,capture)
);
CREATE INDEX IF NOT EXISTS records_analytics_finishes ON norm_stats.records(member_id,capture)
WHERE payload->>'kind'='end' AND payload->>'partial'='false';
CREATE INDEX IF NOT EXISTS analytics_legacy_pending ON norm_stats.analytics_legacy(member_id,capture) WHERE pending_from IS NOT NULL;
CREATE OR REPLACE FUNCTION norm_stats.queue_legacy_analytics() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  INSERT INTO norm_stats.analytics_legacy AS queued(member_id,capture,pending_from)
  VALUES (NEW.member_id,NEW.capture,NEW.seq)
  ON CONFLICT(member_id,capture) DO UPDATE SET pending_from=least(queued.pending_from,excluded.pending_from);
  RETURN NEW;
END $$;
CREATE OR REPLACE TRIGGER queue_legacy_analytics AFTER INSERT ON norm_stats.records
FOR EACH ROW EXECUTE FUNCTION norm_stats.queue_legacy_analytics();
INSERT INTO norm_stats.analytics_legacy(member_id,capture,pending_from)
SELECT member_id,capture,min(seq) FROM norm_stats.records GROUP BY member_id,capture
ON CONFLICT DO NOTHING;
CREATE TABLE IF NOT EXISTS norm_stats.analytics_invalidations (
  guild_id text PRIMARY KEY, revision uuid NOT NULL, close_sessions boolean NOT NULL
);
GRANT SELECT, INSERT, UPDATE, DELETE ON norm_stats.analytics_minutes, norm_stats.analytics_archives,
  norm_stats.analytics_legacy, norm_stats.analytics_invalidations TO norm_stats_writer;
COMMIT;
