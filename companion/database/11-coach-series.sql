BEGIN;
SET LOCAL lock_timeout = '5s';
DO $$ BEGIN
  IF current_database() <> 'NormPlayerStats' THEN RAISE EXCEPTION 'Expected NormPlayerStats'; END IF;
END $$;
CREATE TABLE IF NOT EXISTS norm_stats.coach_series_rosters (
  member_id uuid NOT NULL REFERENCES norm_stats.members(id) ON DELETE CASCADE,
  series_id text NOT NULL,
  opened_at timestamptz NOT NULL,
  closed_at timestamptz,
  PRIMARY KEY (member_id, series_id)
);
CREATE TABLE IF NOT EXISTS norm_stats.coach_series_games (
  member_id uuid NOT NULL,
  series_id text NOT NULL,
  ordinal smallint NOT NULL CHECK (ordinal BETWEEN 1 AND 5),
  capture uuid NOT NULL,
  PRIMARY KEY (member_id, series_id, ordinal),
  UNIQUE (member_id, capture),
  FOREIGN KEY (member_id,series_id) REFERENCES norm_stats.coach_series_rosters ON DELETE CASCADE,
  FOREIGN KEY (member_id,capture) REFERENCES norm_stats.replay_summaries ON DELETE CASCADE
);
GRANT SELECT,INSERT,UPDATE,DELETE ON norm_stats.coach_series_rosters,norm_stats.coach_series_games TO norm_stats_writer;
COMMIT;
