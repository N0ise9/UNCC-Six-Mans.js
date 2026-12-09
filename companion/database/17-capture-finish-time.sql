BEGIN;
SET LOCAL lock_timeout = '5s';
DO $$
BEGIN
  IF current_database() <> 'NormPlayerStats' THEN RAISE EXCEPTION 'Expected NormPlayerStats'; END IF;
  IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_schema='norm_stats'
    AND table_name='capture_summaries' AND column_name='finished_at') THEN
    ALTER TABLE norm_stats.capture_summaries ADD COLUMN finished_at timestamptz;
    -- Older coaching indexes retained end times but not the partial flag. The latest indexed
    -- terminal event bounds a previously confirmed finish when all archives have been indexed.
    -- Without that evidence we only know that the finish was present by this upgrade.
    UPDATE norm_stats.capture_summaries s SET finished_at=coalesce((
      SELECT to_timestamp(max((e.value->>'at')::double precision)/1000) + interval '1 millisecond'
      FROM norm_stats.analytics_coach_minutes a CROSS JOIN LATERAL jsonb_each(a.observations->'events') e
      WHERE a.member_id=s.member_id AND a.capture=s.capture AND e.value->>'kind'='end'
        AND NOT EXISTS (SELECT 1 FROM norm_stats.analytics_archives q WHERE q.member_id=s.member_id AND NOT q.coach_indexed)
    ),greatest(statement_timestamp(),s.sample_at)) WHERE s.finished;
  END IF;
END $$;
COMMIT;
