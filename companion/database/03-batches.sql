-- Additive migration for the dedicated NormPlayerStats database. Older captures remain queryable.
BEGIN;
DO $$
BEGIN
  IF current_database() <> 'NormPlayerStats' THEN RAISE EXCEPTION 'Expected NormPlayerStats'; END IF;
END $$;
CREATE TABLE IF NOT EXISTS norm_stats.telemetry_batches (
  member_id uuid NOT NULL REFERENCES norm_stats.members(id) ON DELETE CASCADE,
  id uuid NOT NULL,
  received_at timestamptz NOT NULL DEFAULT now(),
  record_count integer NOT NULL CHECK (record_count BETWEEN 1 AND 50000),
  source_hash bytea NOT NULL CHECK (octet_length(source_hash) = 32),
  gzip bytea NOT NULL,
  PRIMARY KEY (member_id, id)
);
CREATE TABLE IF NOT EXISTS norm_stats.capture_summaries (
  member_id uuid NOT NULL REFERENCES norm_stats.members(id) ON DELETE CASCADE,
  capture uuid NOT NULL,
  game_key uuid,
  seq integer NOT NULL DEFAULT -1,
  sample_at timestamptz,
  scoreboard jsonb,
  finished boolean NOT NULL,
  PRIMARY KEY (member_id, capture)
);
GRANT SELECT, INSERT, UPDATE, DELETE ON norm_stats.telemetry_batches, norm_stats.capture_summaries TO norm_stats_writer;
COMMIT;
