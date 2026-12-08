-- Short-lived Discord verification requests. No browser secrets or provider tokens are stored here.
BEGIN;
DO $$
BEGIN
  IF current_database() <> 'NormPlayerStats' THEN RAISE EXCEPTION 'Expected NormPlayerStats'; END IF;
END $$;
CREATE TABLE IF NOT EXISTS norm_stats.verifications (
  guild_id text NOT NULL,
  discord_id text NOT NULL,
  request_id uuid NOT NULL UNIQUE,
  expires_at timestamptz NOT NULL,
  PRIMARY KEY (guild_id, discord_id)
);
CREATE INDEX IF NOT EXISTS verifications_expiry ON norm_stats.verifications(expires_at);
GRANT SELECT, INSERT, UPDATE, DELETE ON norm_stats.verifications TO norm_stats_writer;
COMMIT;
