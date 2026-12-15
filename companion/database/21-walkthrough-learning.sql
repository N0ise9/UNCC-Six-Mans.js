BEGIN;
SET LOCAL lock_timeout = '5s';
DO $$ BEGIN
  IF current_database() <> 'NormPlayerStats' THEN RAISE EXCEPTION 'Expected NormPlayerStats'; END IF;
END $$;

-- One replaceable set of measured decisions per server and canonical game.
-- The source records remain authoritative. No names or car tracks are copied.
CREATE TABLE IF NOT EXISTS norm_stats.walkthrough_learning (
  guild_id text NOT NULL,
  game_id text NOT NULL CHECK (game_id ~ '^[a-f0-9]{32}$'),
  revision text NOT NULL,
  participants uuid[] NOT NULL,
  team_size smallint CHECK (team_size BETWEEN 1 AND 4),
  samples jsonb NOT NULL CHECK (jsonb_typeof(samples)='array'),
  PRIMARY KEY (guild_id,game_id)
);
-- Managed installations can grant directly to the application login.
-- Reuse the established writer without creating or elevating any role.
DO $$ BEGIN
  IF to_regrole('norm_stats_writer') IS NOT NULL THEN
    GRANT SELECT,INSERT,UPDATE,DELETE ON norm_stats.walkthrough_learning TO norm_stats_writer;
  ELSIF to_regrole('norm_stats_app') IS NOT NULL AND
        has_table_privilege('norm_stats_app','norm_stats.walkthrough_players','INSERT') THEN
    GRANT SELECT,INSERT,UPDATE,DELETE ON norm_stats.walkthrough_learning TO norm_stats_app;
  ELSE
    RAISE EXCEPTION 'Expected an existing player stats writer';
  END IF;
END $$;

-- A revoked perspective can change the whole team read. Discard the entire
-- derived row immediately and let the host re-evaluate any surviving sources.
CREATE OR REPLACE FUNCTION norm_stats.forget_walkthrough_learning() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  DELETE FROM norm_stats.walkthrough_learning WHERE guild_id=OLD.guild_id AND OLD.id=ANY(participants);
  RETURN OLD;
END $$;
CREATE OR REPLACE TRIGGER walkthrough_learning_revoked AFTER UPDATE OF link ON norm_stats.members
FOR EACH ROW WHEN (OLD.link IS DISTINCT FROM NEW.link)
EXECUTE FUNCTION norm_stats.forget_walkthrough_learning();
CREATE OR REPLACE TRIGGER walkthrough_learning_deleted AFTER DELETE ON norm_stats.members
FOR EACH ROW EXECUTE FUNCTION norm_stats.forget_walkthrough_learning();
COMMIT;
