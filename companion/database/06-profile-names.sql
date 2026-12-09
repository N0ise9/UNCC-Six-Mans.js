BEGIN;
SET LOCAL lock_timeout = '5s';
DO $$
BEGIN
  IF current_database() <> 'NormPlayerStats' THEN RAISE EXCEPTION 'Expected NormPlayerStats'; END IF;
END $$;
ALTER TABLE norm_stats.members
  ADD COLUMN IF NOT EXISTS discord_username text,
  ADD COLUMN IF NOT EXISTS steam_name text;
CREATE INDEX IF NOT EXISTS members_discord_id ON norm_stats.members(discord_id);
CREATE INDEX IF NOT EXISTS members_player_id ON norm_stats.members(player_id);
COMMIT;
