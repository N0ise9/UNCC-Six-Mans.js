-- Only short-lived pairing proofs are stored here. Browser and device secrets are stored as hashes.
CREATE TABLE verification (
    id TEXT PRIMARY KEY, guild TEXT NOT NULL, user TEXT NOT NULL, expires INTEGER NOT NULL,
    start TEXT NOT NULL, finish TEXT UNIQUE NOT NULL, browser TEXT, state TEXT UNIQUE, provider TEXT,
    player TEXT, verified INTEGER NOT NULL DEFAULT 0, link TEXT, bridge TEXT UNIQUE, handoff TEXT UNIQUE,
    handoff_expires INTEGER, UNIQUE(guild,user)
);
CREATE INDEX verification_expiry ON verification(expires);
CREATE INDEX verification_link ON verification(link);
