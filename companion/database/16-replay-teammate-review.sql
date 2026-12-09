BEGIN;
SET LOCAL lock_timeout = '5s';
DO $$ BEGIN
  IF current_database() <> 'NormPlayerStats' THEN RAISE EXCEPTION 'Expected NormPlayerStats'; END IF;
END $$;

-- Keep a compact, anonymous scoreboard for each replay minute. Older hosts may still
-- replace a compressed minute after an overlap or retry, so invalidate in the database.
ALTER TABLE norm_stats.player_context_evidence ADD COLUMN IF NOT EXISTS teammate_review jsonb;
CREATE INDEX IF NOT EXISTS replay_teammate_review_pending ON norm_stats.player_context_evidence(member_id)
  WHERE source='replay' AND teammate_review IS NULL;
CREATE OR REPLACE FUNCTION norm_stats.invalidate_teammate_review() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  NEW.teammate_review := NULL;
  RETURN NEW;
END $$;
CREATE OR REPLACE TRIGGER invalidate_teammate_review BEFORE UPDATE OF gzip ON norm_stats.player_context_evidence
  FOR EACH ROW WHEN (NEW.source='replay' AND OLD.gzip IS DISTINCT FROM NEW.gzip)
  EXECUTE FUNCTION norm_stats.invalidate_teammate_review();
COMMIT;
