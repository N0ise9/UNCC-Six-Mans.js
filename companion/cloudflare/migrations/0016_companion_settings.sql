CREATE TABLE companion_settings (
  link TEXT PRIMARY KEY REFERENCES links(link) ON DELETE CASCADE,
  launch_at INTEGER NOT NULL,
  reported_at INTEGER NOT NULL,
  settings TEXT NOT NULL,
  pending INTEGER NOT NULL DEFAULT 1 CHECK(pending IN (0,1))
);
CREATE INDEX companion_settings_pending ON companion_settings(reported_at,link) WHERE pending=1;
