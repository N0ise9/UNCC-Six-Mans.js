CREATE TABLE device_profiles (
  link TEXT PRIMARY KEY REFERENCES links(link) ON DELETE CASCADE,
  discord_name TEXT,
  platform_name TEXT,
  refreshed INTEGER NOT NULL DEFAULT 0,
  due INTEGER
);
CREATE INDEX device_profiles_due ON device_profiles(due, link) WHERE due IS NOT NULL;
