BEGIN;
SET LOCAL lock_timeout = '5s';
DO $$ BEGIN
  IF current_database() <> 'NormPlayerStats' THEN RAISE EXCEPTION 'Expected NormPlayerStats'; END IF;
END $$;
CREATE TABLE IF NOT EXISTS norm_stats.gameplay_series (
  guild_id text NOT NULL, series_id text NOT NULL, match_id text NOT NULL,
  opened_at timestamptz NOT NULL, closed_at timestamptz, team_size smallint NOT NULL CHECK (team_size BETWEEN 1 AND 8),
  expected text[] NOT NULL, confirmed_at timestamptz NOT NULL DEFAULT now(), published_at timestamptz, PRIMARY KEY (guild_id,series_id)
);
CREATE UNIQUE INDEX IF NOT EXISTS gameplay_active_match ON norm_stats.gameplay_series(guild_id,match_id) WHERE closed_at IS NULL;
CREATE INDEX IF NOT EXISTS gameplay_series_recent ON norm_stats.gameplay_series(guild_id,opened_at DESC);
CREATE TABLE IF NOT EXISTS norm_stats.gameplay_roster (
  guild_id text NOT NULL, series_id text NOT NULL, slot smallint NOT NULL CHECK (slot BETWEEN 0 AND 15),
  discord_id text NOT NULL, member_id uuid NOT NULL REFERENCES norm_stats.members ON DELETE CASCADE,
  player_id text NOT NULL, link uuid NOT NULL,
  PRIMARY KEY (guild_id,series_id,slot), UNIQUE (guild_id,series_id,member_id),
  FOREIGN KEY (guild_id,series_id) REFERENCES norm_stats.gameplay_series ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS norm_stats.gameplay_games (
  guild_id text NOT NULL, series_id text NOT NULL, game_key text NOT NULL,
  started_at timestamptz NOT NULL, last_at timestamptz NOT NULL,
  live boolean NOT NULL, replay boolean NOT NULL, complete boolean NOT NULL,
  team_scores jsonb NOT NULL, PRIMARY KEY (guild_id,series_id,game_key),
  FOREIGN KEY (guild_id,series_id) REFERENCES norm_stats.gameplay_series ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS norm_stats.gameplay_player_frames (
  guild_id text NOT NULL, series_id text NOT NULL, game_key text NOT NULL,
  slot smallint NOT NULL, reporter uuid NOT NULL REFERENCES norm_stats.members ON DELETE CASCADE,
  source text NOT NULL CHECK (source IN ('live','replay')), at timestamptz NOT NULL,
  recorded_at timestamptz NOT NULL, data jsonb NOT NULL, game jsonb NOT NULL,
  PRIMARY KEY (guild_id,series_id,game_key,reporter,source,at,slot),
  FOREIGN KEY (guild_id,series_id,slot) REFERENCES norm_stats.gameplay_roster ON DELETE CASCADE,
  FOREIGN KEY (guild_id,series_id,game_key) REFERENCES norm_stats.gameplay_games ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS norm_stats.gameplay_player_summaries (
  guild_id text NOT NULL, series_id text NOT NULL, game_key text NOT NULL,
  slot smallint NOT NULL, scoreboard jsonb NOT NULL,
  PRIMARY KEY (guild_id,series_id,game_key,slot),
  FOREIGN KEY (guild_id,series_id,slot) REFERENCES norm_stats.gameplay_roster ON DELETE CASCADE,
  FOREIGN KEY (guild_id,series_id,game_key) REFERENCES norm_stats.gameplay_games ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS norm_stats.gameplay_receipts (
  reporter uuid NOT NULL REFERENCES norm_stats.members ON DELETE CASCADE, id uuid NOT NULL,
  source_hash bytea NOT NULL, PRIMARY KEY (reporter,id)
);
GRANT SELECT,INSERT,UPDATE,DELETE ON norm_stats.gameplay_series,norm_stats.gameplay_roster,norm_stats.gameplay_games,
  norm_stats.gameplay_player_frames,norm_stats.gameplay_player_summaries,norm_stats.gameplay_receipts TO norm_stats_writer;
COMMIT;
