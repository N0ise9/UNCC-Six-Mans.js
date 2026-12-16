BEGIN;
SET LOCAL lock_timeout = '5s';
DO $$ BEGIN
  IF current_database() <> 'NormPlayerStats' THEN RAISE EXCEPTION 'Expected NormPlayerStats'; END IF;
END $$;

-- Only the manual importer writes here. Deliberately no membership, guild,
-- capture, scoreboard, personal history or replay catalog relationships.
CREATE TABLE IF NOT EXISTS norm_stats.pro_replay_training (
  game_key text PRIMARY KEY CHECK (game_key ~ '^[0-9a-f]{64}$'),
  file_sha256 text NOT NULL UNIQUE CHECK (file_sha256 ~ '^[0-9a-f]{64}$'),
  model_version smallint NOT NULL CHECK (model_version > 0),
  team_size smallint NOT NULL CHECK (team_size BETWEEN 1 AND 4),
  started_at timestamptz NOT NULL,
  duration_ms integer NOT NULL CHECK (duration_ms BETWEEN 30000 AND 21600000),
  observations jsonb NOT NULL CHECK (jsonb_typeof(observations)='array'),
  motion jsonb NOT NULL CHECK (jsonb_typeof(motion)='object'),
  imported_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE INDEX IF NOT EXISTS pro_replay_training_format ON norm_stats.pro_replay_training
  (model_version, team_size, started_at DESC);

REVOKE ALL ON norm_stats.pro_replay_training FROM PUBLIC;
DO $$ BEGIN
  IF to_regrole('norm_stats_writer') IS NOT NULL THEN
    GRANT SELECT,INSERT ON norm_stats.pro_replay_training TO norm_stats_writer;
  ELSIF to_regrole('norm_stats_app') IS NOT NULL AND
        has_table_privilege('norm_stats_app','norm_stats.walkthrough_learning','SELECT') THEN
    GRANT SELECT,INSERT ON norm_stats.pro_replay_training TO norm_stats_app;
  ELSE
    RAISE EXCEPTION 'Expected an existing player stats writer';
  END IF;
END $$;
COMMIT;
