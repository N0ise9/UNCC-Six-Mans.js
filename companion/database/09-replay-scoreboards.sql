BEGIN;
SET LOCAL lock_timeout = '5s';
DO $$ BEGIN
  IF current_database() <> 'NormPlayerStats' THEN RAISE EXCEPTION 'Expected NormPlayerStats'; END IF;
END $$;
CREATE TABLE IF NOT EXISTS norm_stats.replay_summaries (
  member_id uuid NOT NULL REFERENCES norm_stats.members(id) ON DELETE CASCADE,
  capture uuid NOT NULL,
  game_key uuid,
  started_at timestamptz NOT NULL,
  scoreboard jsonb NOT NULL,
  context jsonb NOT NULL DEFAULT '{}',
  PRIMARY KEY (member_id, capture)
);
GRANT SELECT, INSERT, UPDATE, DELETE ON norm_stats.replay_summaries TO norm_stats_writer;
COMMIT;
