-- Standalone relay enrollment and redemption use millisecond code expiry.
ALTER TABLE links ADD COLUMN paired_since INTEGER;
WITH cutoff(ms) AS (SELECT CAST(strftime('%s','now') AS INTEGER)*1000
  + CAST(substr(strftime('%f','now'),4) AS INTEGER))
UPDATE links SET paired_since=CASE WHEN expires>0 THEN min(expires,(SELECT ms FROM cutoff)) ELSE (SELECT ms FROM cutoff) END
WHERE token IS NOT NULL;
