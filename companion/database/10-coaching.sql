BEGIN;
SET LOCAL lock_timeout = '5s';
DO $$ BEGIN
  IF current_database() <> 'NormPlayerStats' THEN RAISE EXCEPTION 'Expected NormPlayerStats'; END IF;
END $$;

CREATE TABLE IF NOT EXISTS norm_stats.analytics_coach_minutes (
  member_id uuid NOT NULL REFERENCES norm_stats.members(id) ON DELETE CASCADE,
  capture uuid NOT NULL,
  minute timestamptz NOT NULL,
  observations jsonb NOT NULL,
  PRIMARY KEY(member_id,capture,minute)
);
CREATE INDEX IF NOT EXISTS analytics_coach_recent ON norm_stats.analytics_coach_minutes(member_id,minute DESC,capture);
GRANT SELECT, INSERT, UPDATE, DELETE ON norm_stats.analytics_coach_minutes TO norm_stats_writer;

CREATE TABLE IF NOT EXISTS norm_stats.analytics_coach_captures (
  member_id uuid NOT NULL REFERENCES norm_stats.members(id) ON DELETE CASCADE,
  capture uuid NOT NULL,
  first_at timestamptz NOT NULL,
  last_at timestamptz NOT NULL,
  dirty boolean NOT NULL DEFAULT true,
  report jsonb,
  PRIMARY KEY(member_id,capture)
);
CREATE INDEX IF NOT EXISTS analytics_coach_dirty ON norm_stats.analytics_coach_captures(member_id,capture) WHERE dirty;
GRANT SELECT, INSERT, UPDATE, DELETE ON norm_stats.analytics_coach_captures TO norm_stats_writer;

-- Older hosts may still advance their own cursors while the new host is being installed.
ALTER TABLE norm_stats.analytics_archives ADD COLUMN IF NOT EXISTS coach_indexed boolean NOT NULL DEFAULT false;
CREATE INDEX IF NOT EXISTS analytics_coach_archives_pending ON norm_stats.analytics_archives(member_id,id)
WHERE NOT coach_indexed;
DO $$ BEGIN
  IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_schema='norm_stats'
    AND table_name='analytics_legacy' AND column_name='coach_from') THEN
    ALTER TABLE norm_stats.analytics_legacy ADD COLUMN coach_from integer DEFAULT 0;
    ALTER TABLE norm_stats.analytics_legacy ALTER COLUMN coach_from DROP DEFAULT;
  END IF;
END $$;
CREATE INDEX IF NOT EXISTS analytics_coach_legacy_pending ON norm_stats.analytics_legacy(member_id,capture)
WHERE coach_from IS NOT NULL;
CREATE OR REPLACE FUNCTION norm_stats.queue_coach_record() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  INSERT INTO norm_stats.analytics_legacy AS queued(member_id,capture,coach_from)
  VALUES (NEW.member_id, NEW.capture, NEW.seq)
  ON CONFLICT(member_id,capture) DO UPDATE SET coach_from=least(queued.coach_from,excluded.coach_from);
  RETURN NEW;
END $$;
CREATE OR REPLACE TRIGGER queue_coach_record AFTER INSERT ON norm_stats.records
FOR EACH ROW EXECUTE FUNCTION norm_stats.queue_coach_record();
COMMIT;
