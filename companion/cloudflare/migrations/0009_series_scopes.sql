CREATE TABLE series_scopes (
    series TEXT PRIMARY KEY, guild TEXT NOT NULL, opened_at TEXT NOT NULL, closed_at TEXT,
    teams TEXT NOT NULL, links TEXT NOT NULL, refreshed INTEGER NOT NULL, withdrawn INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX series_scopes_age ON series_scopes(refreshed);
CREATE TABLE series_scope_grants (
    link TEXT NOT NULL, series TEXT NOT NULL REFERENCES series_scopes(series) ON DELETE CASCADE,
    PRIMARY KEY(link,series)
);
CREATE INDEX series_grants_by_series ON series_scope_grants(series);
-- Expiration of an unused pairing code leaves the player's verified guild account intact.
CREATE TRIGGER withdraw_series_device AFTER DELETE ON links WHEN OLD.token IS NOT NULL BEGIN
    UPDATE series_scopes SET withdrawn=1 WHERE series IN
        (SELECT series FROM series_scope_grants WHERE link=OLD.link);
END;
