BEGIN;
SET LOCAL lock_timeout = '5s';
DO $$ BEGIN
  IF current_database() <> 'NormPlayerStats' THEN RAISE EXCEPTION 'Expected NormPlayerStats'; END IF;
END $$;

-- Install triggers and initialize existing data against the same snapshot. Concurrent sync resumes after commit.
LOCK TABLE norm_stats.player_context_frames IN SHARE ROW EXCLUSIVE MODE;
CREATE TABLE IF NOT EXISTS norm_stats.player_context_days (
  member_id uuid NOT NULL REFERENCES norm_stats.members ON DELETE CASCADE,
  game_key uuid NOT NULL, day date NOT NULL, frame_count bigint NOT NULL,
  spacing double precision NOT NULL, spacing_n bigint NOT NULL,
  opponent double precision NOT NULL, opponent_n bigint NOT NULL,
  ball double precision NOT NULL, ball_n bigint NOT NULL,
  teammate_ball double precision NOT NULL, teammate_ball_n bigint NOT NULL,
  opponent_ball double precision NOT NULL, opponent_ball_n bigint NOT NULL,
  rotation_n bigint NOT NULL, back_n bigint NOT NULL, forward_n bigint NOT NULL,
  PRIMARY KEY (member_id,game_key,day)
);

-- Reapplying this migration leaves populated rollups intact. A fresh rollup is rebuilt entirely from measured frames.
INSERT INTO norm_stats.player_context_days
SELECT f.member_id,f.game_key,(f.recorded_at AT TIME ZONE 'UTC')::date AS day,count(*),
  coalesce(sum(f.teammate_distance),0), count(f.teammate_distance),
  coalesce(sum(f.opponent_distance),0), count(f.opponent_distance),
  coalesce(sum(f.ball_distance),0), count(f.ball_distance),
  coalesce(sum(f.teammate_ball_distance),0), count(f.teammate_ball_distance),
  coalesce(sum(f.opponent_ball_distance),0), count(f.opponent_ball_distance),
  count(*) FILTER (WHERE f.last_back IS NOT NULL AND f.furthest_forward IS NOT NULL),
  count(*) FILTER (WHERE f.last_back AND f.furthest_forward IS NOT NULL),
  count(*) FILTER (WHERE f.furthest_forward AND f.last_back IS NOT NULL)
FROM norm_stats.player_context_frames f
WHERE NOT EXISTS (SELECT FROM norm_stats.player_context_days)
GROUP BY f.member_id,f.game_key,day;

CREATE OR REPLACE FUNCTION norm_stats.roll_up_player_context() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE changes text;
BEGIN
  -- Transition tables contain only rows this statement actually changed. In particular, PostgreSQL routes
  -- the inserted and updated parts of ON CONFLICT DO UPDATE to their respective statement triggers.
  IF TG_OP='INSERT' THEN
    changes := 'SELECT 1 AS d, n.* FROM new_frames n';
  ELSIF TG_OP='DELETE' THEN
    changes := 'SELECT -1 AS d, o.* FROM old_frames o';
  ELSE
    changes := 'SELECT 1 AS d, n.* FROM new_frames n UNION ALL SELECT -1 AS d, o.* FROM old_frames o';
  END IF;
  -- Apply additive deltas under the rollup key's row lock, so concurrent uploads cannot lose one another.
  -- Excluding a removed member lets its FK cascade delete both frames and rollups in either order.
  EXECUTE format($sql$
    INSERT INTO norm_stats.player_context_days AS old
    SELECT f.member_id,f.game_key,(f.recorded_at AT TIME ZONE 'UTC')::date AS day,sum(d),
      sum(d*coalesce(f.teammate_distance,0)), coalesce(sum(d) FILTER (WHERE f.teammate_distance IS NOT NULL),0),
      sum(d*coalesce(f.opponent_distance,0)), coalesce(sum(d) FILTER (WHERE f.opponent_distance IS NOT NULL),0),
      sum(d*coalesce(f.ball_distance,0)), coalesce(sum(d) FILTER (WHERE f.ball_distance IS NOT NULL),0),
      sum(d*coalesce(f.teammate_ball_distance,0)), coalesce(sum(d) FILTER (WHERE f.teammate_ball_distance IS NOT NULL),0),
      sum(d*coalesce(f.opponent_ball_distance,0)), coalesce(sum(d) FILTER (WHERE f.opponent_ball_distance IS NOT NULL),0),
      coalesce(sum(d) FILTER (WHERE f.last_back IS NOT NULL AND f.furthest_forward IS NOT NULL),0),
      coalesce(sum(d) FILTER (WHERE f.last_back AND f.furthest_forward IS NOT NULL),0),
      coalesce(sum(d) FILTER (WHERE f.furthest_forward AND f.last_back IS NOT NULL),0)
    FROM (%s) f JOIN norm_stats.members m ON m.id=f.member_id
    GROUP BY f.member_id,f.game_key,day ORDER BY f.member_id,f.game_key,day
    ON CONFLICT (member_id,game_key,day) DO UPDATE SET
      frame_count=old.frame_count+excluded.frame_count,
      spacing=old.spacing+excluded.spacing,
      spacing_n=old.spacing_n+excluded.spacing_n,
      opponent=old.opponent+excluded.opponent,
      opponent_n=old.opponent_n+excluded.opponent_n,
      ball=old.ball+excluded.ball,
      ball_n=old.ball_n+excluded.ball_n,
      teammate_ball=old.teammate_ball+excluded.teammate_ball,
      teammate_ball_n=old.teammate_ball_n+excluded.teammate_ball_n,
      opponent_ball=old.opponent_ball+excluded.opponent_ball,
      opponent_ball_n=old.opponent_ball_n+excluded.opponent_ball_n,
      rotation_n=old.rotation_n+excluded.rotation_n,
      back_n=old.back_n+excluded.back_n,
      forward_n=old.forward_n+excluded.forward_n
  $sql$,changes);
  IF TG_OP<>'INSERT' THEN
    DELETE FROM norm_stats.player_context_days d USING old_frames f
    WHERE d.member_id=f.member_id AND d.game_key=f.game_key AND d.day=(f.recorded_at AT TIME ZONE 'UTC')::date
      AND d.frame_count=0;
  END IF;
  RETURN NULL;
END $$;
CREATE OR REPLACE TRIGGER roll_up_context_inserts AFTER INSERT ON norm_stats.player_context_frames
  REFERENCING NEW TABLE AS new_frames FOR EACH STATEMENT EXECUTE FUNCTION norm_stats.roll_up_player_context();
CREATE OR REPLACE TRIGGER roll_up_context_updates AFTER UPDATE ON norm_stats.player_context_frames
  REFERENCING OLD TABLE AS old_frames NEW TABLE AS new_frames FOR EACH STATEMENT EXECUTE FUNCTION norm_stats.roll_up_player_context();
CREATE OR REPLACE TRIGGER roll_up_context_deletes AFTER DELETE ON norm_stats.player_context_frames
  REFERENCING OLD TABLE AS old_frames FOR EACH STATEMENT EXECUTE FUNCTION norm_stats.roll_up_player_context();
GRANT SELECT,INSERT,UPDATE,DELETE ON norm_stats.player_context_days TO norm_stats_writer;
COMMIT;
