-- Existing queue entries contain live feed records readable by previous bot versions.
ALTER TABLE pending ADD COLUMN replay_only INTEGER NOT NULL DEFAULT 0 CHECK(replay_only IN (0,1));
