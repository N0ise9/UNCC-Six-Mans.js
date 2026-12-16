BEGIN;
SET LOCAL lock_timeout = '5s';
DO $$ BEGIN
  IF current_database() <> 'NormPlayerStats' THEN RAISE EXCEPTION 'Expected NormPlayerStats'; END IF;
END $$;

-- The previous importer accepted manually selected pro matches only.
-- Keep existing classifications and require new writers to supply a source.
ALTER TABLE norm_stats.pro_replay_training
  ADD COLUMN IF NOT EXISTS training_source text NOT NULL DEFAULT 'pro'
  CHECK (training_source IN ('elite','ssl','pro'));
ALTER TABLE norm_stats.pro_replay_training ALTER COLUMN training_source DROP DEFAULT;

-- A stable random sample across all eligible dates, plus recent examples.
-- Separate scans let a small pro or SSL library coexist with a large mixed one.
CREATE INDEX IF NOT EXISTS training_sample ON norm_stats.pro_replay_training
  (team_size, training_source, game_key) INCLUDE (started_at, duration_ms)
  WHERE model_version IN (1,2);
CREATE INDEX IF NOT EXISTS training_recent ON norm_stats.pro_replay_training
  (team_size, training_source, started_at DESC, game_key) INCLUDE (duration_ms)
  WHERE model_version IN (1,2);

-- A later import with better evidence may promote an uncategorized game.
-- No permission to overwrite samples or delete games.
DO $$ BEGIN
  IF to_regrole('norm_stats_writer') IS NOT NULL THEN
    GRANT UPDATE(training_source) ON norm_stats.pro_replay_training TO norm_stats_writer;
  ELSIF to_regrole('norm_stats_app') IS NOT NULL AND
        has_table_privilege('norm_stats_app','norm_stats.pro_replay_training','INSERT') THEN
    GRANT UPDATE(training_source) ON norm_stats.pro_replay_training TO norm_stats_app;
  ELSE
    RAISE EXCEPTION 'Expected an existing training writer';
  END IF;
END $$;
COMMIT;
