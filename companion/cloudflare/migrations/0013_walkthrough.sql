-- Only requested walkthroughs are cached at the relay. The recordings stay on the host.
CREATE TABLE walkthrough_jobs (
    guild TEXT NOT NULL, item TEXT NOT NULL, request TEXT NOT NULL UNIQUE,
    state TEXT NOT NULL CHECK(state IN ('pending','ready','missing','failed')),
    eligible INTEGER NOT NULL, expires INTEGER NOT NULL, parts INTEGER,
    PRIMARY KEY(guild,item)
);
CREATE INDEX walkthrough_queue ON walkthrough_jobs(state,eligible);
CREATE INDEX walkthrough_expiry ON walkthrough_jobs(expires);
CREATE TABLE walkthrough_parts (
    request TEXT NOT NULL REFERENCES walkthrough_jobs(request) ON DELETE CASCADE,
    part INTEGER NOT NULL, data TEXT NOT NULL, PRIMARY KEY(request,part)
) WITHOUT ROWID;
CREATE TRIGGER walkthrough_link_removed AFTER DELETE ON links BEGIN
    DELETE FROM walkthrough_jobs WHERE guild=OLD.guild;
END;
