BEGIN;
SET LOCAL lock_timeout = '5s';
DO $$ BEGIN
  IF current_database() <> 'NormPlayerStats' THEN RAISE EXCEPTION 'Expected NormPlayerStats'; END IF;
END $$;

-- Match-local observations belong to the linked recorder. Anonymous indices are meaningful only
-- inside this recording and team. Keep up to sixty sanitized observations in each compressed row.
CREATE TABLE IF NOT EXISTS norm_stats.player_context_evidence (
  member_id uuid NOT NULL REFERENCES norm_stats.members ON DELETE CASCADE,
  game_key uuid NOT NULL, capture uuid NOT NULL, source text NOT NULL CHECK (source IN ('live','replay')),
  minute integer NOT NULL CHECK (minute BETWEEN 0 AND 1440), observations smallint NOT NULL CHECK (observations BETWEEN 1 AND 60),
  gzip bytea NOT NULL CHECK (octet_length(gzip) BETWEEN 18 AND 2097152),
  PRIMARY KEY (member_id,game_key,capture,source,minute)
);
GRANT SELECT,INSERT,UPDATE,DELETE ON norm_stats.player_context_evidence TO norm_stats_writer;
COMMIT;
