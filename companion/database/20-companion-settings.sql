BEGIN;
SET LOCAL lock_timeout = '5s';
DO $$ BEGIN
  IF current_database() <> 'NormPlayerStats' THEN RAISE EXCEPTION 'Expected NormPlayerStats'; END IF;
END $$;

ALTER TABLE norm_stats.members ADD COLUMN IF NOT EXISTS companion_settings jsonb,
  ADD COLUMN IF NOT EXISTS companion_settings_reported_at timestamptz,
  ADD COLUMN IF NOT EXISTS companion_settings_launch_at timestamptz;

CREATE OR REPLACE FUNCTION norm_stats.clear_repaired_companion_settings() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  IF OLD.link IS DISTINCT FROM NEW.link THEN
    NEW.companion_settings := NULL;
    NEW.companion_settings_reported_at := NULL;
    NEW.companion_settings_launch_at := NULL;
  END IF;
  RETURN NEW;
END;
$$;
DROP TRIGGER IF EXISTS clear_repaired_companion_settings ON norm_stats.members;
CREATE TRIGGER clear_repaired_companion_settings BEFORE UPDATE OF link ON norm_stats.members
  FOR EACH ROW EXECUTE FUNCTION norm_stats.clear_repaired_companion_settings();
COMMIT;
