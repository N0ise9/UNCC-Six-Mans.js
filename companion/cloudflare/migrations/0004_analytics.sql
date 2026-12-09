-- Browser grants and computed dashboards are short-lived. Player histories stay on the Norm host.
CREATE TABLE analytics_access (
    credential TEXT PRIMARY KEY, guild TEXT NOT NULL, viewer TEXT NOT NULL,
    session INTEGER NOT NULL CHECK(session IN (0,1)), expires INTEGER NOT NULL,
    link TEXT REFERENCES links(link) ON DELETE CASCADE,
    UNIQUE(guild,viewer,session)
);
CREATE INDEX analytics_access_expiry ON analytics_access(expires);
CREATE INDEX analytics_access_link ON analytics_access(link) WHERE link IS NOT NULL;

CREATE TABLE analytics_snapshots (
    guild TEXT PRIMARY KEY, request TEXT NOT NULL, state TEXT NOT NULL
        CHECK(state IN ('pending','ready','failed')),
    eligible INTEGER NOT NULL, expires INTEGER NOT NULL, parts INTEGER CHECK(parts BETWEEN 1 AND 128), manifest TEXT
);
CREATE INDEX analytics_jobs ON analytics_snapshots(eligible,guild) WHERE state='pending';
CREATE INDEX analytics_snapshot_expiry ON analytics_snapshots(expires);
CREATE TABLE analytics_pages (
    guild TEXT NOT NULL REFERENCES analytics_snapshots(guild) ON DELETE CASCADE,
    part INTEGER NOT NULL CHECK(part BETWEEN 0 AND 127), digest TEXT NOT NULL, snapshot TEXT NOT NULL,
    PRIMARY KEY(guild,part)
) WITHOUT ROWID;
CREATE TRIGGER analytics_new_request BEFORE UPDATE OF request ON analytics_snapshots
WHEN OLD.request<>NEW.request BEGIN
    DELETE FROM analytics_pages WHERE guild=OLD.guild;
END;

CREATE TRIGGER analytics_link_removed AFTER DELETE ON links BEGIN
    DELETE FROM analytics_snapshots WHERE guild=OLD.guild;
END;
CREATE TRIGGER analytics_token_replaced AFTER UPDATE OF token ON links
WHEN OLD.token IS NOT NULL AND OLD.token IS NOT NEW.token BEGIN
    DELETE FROM analytics_access WHERE link=OLD.link;
END;
