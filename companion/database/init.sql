CREATE SCHEMA norm_stats;
CREATE TABLE norm_stats.members (
  id uuid PRIMARY KEY,
  guild_id text NOT NULL,
  discord_id text NOT NULL,
  player_id text NOT NULL,
  link uuid UNIQUE,
  UNIQUE (guild_id, discord_id),
  UNIQUE (guild_id, player_id)
);
CREATE TABLE norm_stats.records (
  member_id uuid NOT NULL REFERENCES norm_stats.members(id) ON DELETE CASCADE,
  capture uuid NOT NULL,
  seq integer NOT NULL CHECK (seq >= 0),
  payload jsonb NOT NULL,
  PRIMARY KEY (member_id, capture, seq)
);
CREATE TABLE norm_stats.revocations (link uuid PRIMARY KEY);
-- The host login inherits this role. Database/schema ownership stays with the initializer.
CREATE ROLE norm_stats_writer NOLOGIN;
GRANT CONNECT ON DATABASE "NormPlayerStats" TO norm_stats_writer;
GRANT USAGE ON SCHEMA norm_stats TO norm_stats_writer;
GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA norm_stats TO norm_stats_writer;
