CREATE TABLE epic_claim_handoffs (
    link TEXT PRIMARY KEY REFERENCES links(link) ON DELETE CASCADE,
    handoff TEXT NOT NULL UNIQUE,
    expires INTEGER NOT NULL
);
CREATE INDEX epic_claim_expiry ON epic_claim_handoffs(expires);
