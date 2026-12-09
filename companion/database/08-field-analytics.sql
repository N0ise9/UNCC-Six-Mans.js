BEGIN;
SET LOCAL lock_timeout = '5s';
DO $$ BEGIN
  IF current_database() <> 'NormPlayerStats' THEN RAISE EXCEPTION 'Expected NormPlayerStats'; END IF;
END $$;
ALTER TABLE norm_stats.telemetry_batches ADD COLUMN IF NOT EXISTS replay_only boolean NOT NULL DEFAULT false;
CREATE INDEX IF NOT EXISTS telemetry_batches_live ON norm_stats.telemetry_batches(member_id,received_at DESC,id DESC)
WHERE NOT replay_only;
ALTER TABLE norm_stats.analytics_minutes
  ADD COLUMN IF NOT EXISTS field_bins jsonb,
  ADD COLUMN IF NOT EXISTS field_routes jsonb;
CREATE INDEX IF NOT EXISTS analytics_field_routes ON norm_stats.analytics_minutes(member_id,minute DESC,capture)
WHERE field_routes IS NOT NULL;
-- Independent cursors keep an older running host from accidentally marking position backfill as complete.
ALTER TABLE norm_stats.analytics_archives ADD COLUMN IF NOT EXISTS field_indexed boolean NOT NULL DEFAULT false;
CREATE INDEX IF NOT EXISTS analytics_field_archives_pending ON norm_stats.analytics_archives(member_id,id)
WHERE NOT field_indexed;
-- Existing capture cursors start at zero once. New captures are queued at their first packet's sequence.
ALTER TABLE norm_stats.analytics_legacy ADD COLUMN IF NOT EXISTS field_from integer DEFAULT 0;
ALTER TABLE norm_stats.analytics_legacy ALTER COLUMN field_from DROP DEFAULT;
CREATE INDEX IF NOT EXISTS analytics_field_legacy_pending ON norm_stats.analytics_legacy(member_id,capture)
WHERE field_from IS NOT NULL;
CREATE OR REPLACE FUNCTION norm_stats.queue_spatial_record() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  INSERT INTO norm_stats.analytics_legacy AS queued(member_id,capture,field_from)
  VALUES (NEW.member_id, NEW.capture, NEW.seq)
  ON CONFLICT(member_id,capture) DO UPDATE SET field_from=least(queued.field_from,excluded.field_from);
  RETURN NEW;
END $$;
CREATE OR REPLACE TRIGGER queue_spatial_record AFTER INSERT ON norm_stats.records
FOR EACH ROW EXECUTE FUNCTION norm_stats.queue_spatial_record();
COMMIT;
