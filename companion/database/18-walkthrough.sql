BEGIN;
SET LOCAL lock_timeout = '5s';
DO $$ BEGIN
  IF current_database() <> 'NormPlayerStats' THEN RAISE EXCEPTION 'Expected NormPlayerStats'; END IF;
END $$;

-- Reuse indexed movement samples. Existing archives and legacy rows can supply their original heights.
ALTER TABLE norm_stats.analytics_archives ADD COLUMN IF NOT EXISTS walkthrough_indexed boolean NOT NULL DEFAULT false;
CREATE INDEX IF NOT EXISTS analytics_walkthrough_pending ON norm_stats.analytics_archives(member_id,id) WHERE NOT walkthrough_indexed;
DO $$ BEGIN
  IF NOT EXISTS (SELECT FROM information_schema.columns WHERE table_schema='norm_stats'
    AND table_name='analytics_legacy' AND column_name='walkthrough_from') THEN
    ALTER TABLE norm_stats.analytics_legacy ADD COLUMN walkthrough_from integer DEFAULT 0;
    ALTER TABLE norm_stats.analytics_legacy ALTER COLUMN walkthrough_from DROP DEFAULT;
  END IF;
END $$;
CREATE INDEX IF NOT EXISTS analytics_walkthrough_legacy_pending ON norm_stats.analytics_legacy(member_id,capture) WHERE walkthrough_from IS NOT NULL;
CREATE OR REPLACE FUNCTION norm_stats.queue_walkthrough_record() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  INSERT INTO norm_stats.analytics_legacy AS queued(member_id,capture,walkthrough_from)
  VALUES (NEW.member_id,NEW.capture,NEW.seq)
  ON CONFLICT(member_id,capture) DO UPDATE SET walkthrough_from=least(queued.walkthrough_from,excluded.walkthrough_from);
  RETURN NEW;
END $$;
CREATE OR REPLACE TRIGGER queue_walkthrough_record AFTER INSERT ON norm_stats.records
FOR EACH ROW EXECUTE FUNCTION norm_stats.queue_walkthrough_record();
-- A context batch can arrive before the recorder's personal archive. Keep its own
-- time window available to the catalog without inflating every minute on a page read.
ALTER TABLE norm_stats.player_context_evidence ADD COLUMN IF NOT EXISTS recorded_start timestamptz,
  ADD COLUMN IF NOT EXISTS recorded_end timestamptz;
CREATE INDEX IF NOT EXISTS walkthrough_context_bounds_pending
  ON norm_stats.player_context_evidence(member_id,game_key,capture,source,minute) WHERE recorded_start IS NULL;
CREATE OR REPLACE FUNCTION norm_stats.invalidate_context_bounds() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  NEW.recorded_start=NULL;
  NEW.recorded_end=NULL;
  RETURN NEW;
END $$;
CREATE OR REPLACE TRIGGER walkthrough_context_changed BEFORE UPDATE OF gzip ON norm_stats.player_context_evidence
FOR EACH ROW EXECUTE FUNCTION norm_stats.invalidate_context_bounds();

-- Only a guest resolved against a current same-server pairing receives a reference.
-- Compressed observations retain a recording-local reference, never the wire digest.
CREATE TABLE IF NOT EXISTS norm_stats.walkthrough_players (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  recorder uuid NOT NULL REFERENCES norm_stats.members ON DELETE CASCADE,
  capture uuid NOT NULL,
  subject uuid NOT NULL REFERENCES norm_stats.members ON DELETE CASCADE,
  grant_link uuid NOT NULL,
  UNIQUE(recorder,capture,grant_link)
);
CREATE INDEX IF NOT EXISTS walkthrough_subject ON norm_stats.walkthrough_players(subject);
GRANT SELECT,INSERT,DELETE ON norm_stats.walkthrough_players TO norm_stats_writer;
CREATE OR REPLACE FUNCTION norm_stats.forget_walkthrough_players() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  DELETE FROM norm_stats.walkthrough_players WHERE recorder=OLD.id OR subject=OLD.id;
  RETURN NEW;
END $$;
CREATE OR REPLACE TRIGGER walkthrough_grant_changed AFTER UPDATE OF link ON norm_stats.members
FOR EACH ROW WHEN (OLD.link IS DISTINCT FROM NEW.link)
EXECUTE FUNCTION norm_stats.forget_walkthrough_players();
COMMIT;
