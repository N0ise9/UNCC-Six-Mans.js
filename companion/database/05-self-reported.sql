BEGIN;
DO $$
BEGIN
  IF current_database() <> 'NormPlayerStats' THEN RAISE EXCEPTION 'Expected NormPlayerStats'; END IF;
END $$;
-- All memberships created before player-submitted IDs required provider or Bot Admin verification.
ALTER TABLE norm_stats.members ADD COLUMN IF NOT EXISTS self_reported boolean NOT NULL DEFAULT false;
COMMIT;
