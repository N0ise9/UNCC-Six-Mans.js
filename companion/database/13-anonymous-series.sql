BEGIN;
SET LOCAL lock_timeout = '5s';
DO $$ BEGIN
  IF current_database() <> 'NormPlayerStats' THEN RAISE EXCEPTION 'Expected NormPlayerStats'; END IF;
END $$;

-- Existing roster snapshots were authorized from the opening of their series.
ALTER TABLE norm_stats.gameplay_roster ADD COLUMN IF NOT EXISTS linked_since timestamptz;
ALTER TABLE norm_stats.gameplay_series ADD COLUMN IF NOT EXISTS withdrawn boolean NOT NULL DEFAULT false;
-- NULL on an existing game means its entire roster was identified by the original protocol.
ALTER TABLE norm_stats.gameplay_games ADD COLUMN IF NOT EXISTS named_slots integer CHECK (named_slots BETWEEN 1 AND 65535);

-- Slots 16..23 and 24..31 represent anonymous cars on the respective teams for this game only.
-- These tables deliberately have no roster key, player identifier or account digest.
CREATE TABLE IF NOT EXISTS norm_stats.gameplay_anonymous_summaries (
  guild_id text NOT NULL, series_id text NOT NULL, game_key text NOT NULL,
  slot smallint NOT NULL CHECK (slot BETWEEN 16 AND 31), scoreboard jsonb NOT NULL,
  PRIMARY KEY (guild_id,series_id,game_key,slot),
  FOREIGN KEY (guild_id,series_id,game_key) REFERENCES norm_stats.gameplay_games ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS norm_stats.gameplay_anonymous_frames (
  guild_id text NOT NULL, series_id text NOT NULL, game_key text NOT NULL,
  slot smallint NOT NULL CHECK (slot BETWEEN 16 AND 31),
  reporter uuid NOT NULL REFERENCES norm_stats.members ON DELETE CASCADE,
  source text NOT NULL CHECK (source='replay'), at timestamptz NOT NULL,
  recorded_at timestamptz NOT NULL, data jsonb NOT NULL, game jsonb NOT NULL,
  PRIMARY KEY (guild_id,series_id,game_key,reporter,source,at,slot),
  FOREIGN KEY (guild_id,series_id,game_key) REFERENCES norm_stats.gameplay_games ON DELETE CASCADE
);
GRANT SELECT,INSERT,UPDATE,DELETE ON norm_stats.gameplay_anonymous_summaries,norm_stats.gameplay_anonymous_frames
  TO norm_stats_writer;

-- One observation per linked player, game and elapsed second. The analytics projection
-- stores that player's measured relationships to nearby cars and the ball.
CREATE TABLE IF NOT EXISTS norm_stats.player_context_frames (
  member_id uuid NOT NULL REFERENCES norm_stats.members ON DELETE CASCADE, game_key uuid NOT NULL,
  second integer NOT NULL CHECK (second BETWEEN 0 AND 86400), source text NOT NULL CHECK (source IN ('live','replay')),
  recorded_at timestamptz NOT NULL, teammate_count smallint NOT NULL CHECK (teammate_count BETWEEN 0 AND 7),
  opponent_count smallint NOT NULL CHECK (opponent_count BETWEEN 0 AND 8),
  teammate_distance double precision, opponent_distance double precision, ball_distance double precision,
  teammate_ball_distance double precision, opponent_ball_distance double precision,
  last_back boolean, furthest_forward boolean, PRIMARY KEY(member_id,game_key,second)
);
CREATE INDEX IF NOT EXISTS player_context_window ON norm_stats.player_context_frames(member_id,recorded_at);
GRANT SELECT,INSERT,UPDATE,DELETE ON norm_stats.player_context_frames TO norm_stats_writer;

-- Removal of a verified person withdraws this grant. A removed identity must never become a wildcard.
CREATE OR REPLACE FUNCTION norm_stats.withdraw_gameplay_roster() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  UPDATE norm_stats.gameplay_series SET withdrawn=true WHERE guild_id=OLD.guild_id AND series_id=OLD.series_id;
  RETURN NULL;
END $$;
CREATE OR REPLACE TRIGGER withdraw_gameplay_roster AFTER DELETE ON norm_stats.gameplay_roster
  FOR EACH ROW EXECUTE FUNCTION norm_stats.withdraw_gameplay_roster();
COMMIT;
