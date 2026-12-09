-- Keep scoreboards queued until the polling bot supports the new record type.
ALTER TABLE pending ADD COLUMN replay_summary INTEGER NOT NULL DEFAULT 0 CHECK(replay_summary IN (0,1));
