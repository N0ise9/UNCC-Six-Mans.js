CREATE TABLE companion_versions (
  link TEXT PRIMARY KEY REFERENCES links(link) ON DELETE CASCADE,
  version TEXT NOT NULL,
  reported_at INTEGER NOT NULL,
  pending INTEGER NOT NULL DEFAULT 1 CHECK(pending IN (0,1))
);
CREATE INDEX companion_versions_pending ON companion_versions(reported_at,link) WHERE pending=1;
