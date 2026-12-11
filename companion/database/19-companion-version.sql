BEGIN;
SET LOCAL lock_timeout = '5s';
DO $$ BEGIN
  IF current_database() <> 'NormPlayerStats' THEN RAISE EXCEPTION 'Expected NormPlayerStats'; END IF;
END $$;

-- Nullable metadata only: existing members, records, and replay data stay unchanged.
ALTER TABLE norm_stats.members ADD COLUMN IF NOT EXISTS companion_version text,
  ADD COLUMN IF NOT EXISTS companion_version_reported_at timestamptz;
CREATE OR REPLACE FUNCTION norm_stats.clear_repaired_companion_version() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  IF OLD.link IS DISTINCT FROM NEW.link THEN
    NEW.companion_version := NULL;
    NEW.companion_version_reported_at := NULL;
  END IF;
  RETURN NEW;
END;
$$;
DROP TRIGGER IF EXISTS clear_repaired_companion_version ON norm_stats.members;
CREATE TRIGGER clear_repaired_companion_version BEFORE UPDATE OF link ON norm_stats.members
  FOR EACH ROW EXECUTE FUNCTION norm_stats.clear_repaired_companion_version();
COMMIT;
