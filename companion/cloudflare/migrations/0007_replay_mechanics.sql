-- Older Norm hosts can keep draining positions and scoreboards while mechanics wait.
ALTER TABLE pending ADD COLUMN replay_mechanics INTEGER NOT NULL DEFAULT 0 CHECK(replay_mechanics IN (0,1));
