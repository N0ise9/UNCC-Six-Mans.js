-- A redeemed device grant starts at its first token. Rotation on the same grant preserves its start.
ALTER TABLE links ADD COLUMN paired_since INTEGER;
CREATE TRIGGER device_paired AFTER UPDATE OF token ON links
  WHEN OLD.token IS NULL AND NEW.token IS NOT NULL
  BEGIN
    UPDATE links SET paired_since=CAST(strftime('%s','now') AS INTEGER)*1000
      + CAST(substr(strftime('%f','now'),4) AS INTEGER) WHERE link=NEW.link;
  END;

-- Prior Worker releases stored seconds. A code can redeem throughout its expiry second.
-- A renewed Epic handoff could outlive links.expires, so use authenticated activity for those rows.
-- Keep conservative upper bounds when only a past UTC upload day or profile refresh is known.
WITH cutoff(ms) AS (SELECT CAST(strftime('%s','now') AS INTEGER)*1000
  + CAST(substr(strftime('%f','now'),4) AS INTEGER))
UPDATE links SET paired_since=min((SELECT ms FROM cutoff),
  CASE WHEN lower(player) NOT LIKE 'epic|%' AND expires>0 THEN expires*1000+999 ELSE (SELECT ms FROM cutoff) END,
  CASE WHEN utc_day>=0 AND accepted>0 THEN (utc_day+1)*86400000 ELSE (SELECT ms FROM cutoff) END,
  coalesce((SELECT refreshed*1000+999 FROM device_profiles p WHERE p.link=links.link AND refreshed>0),(SELECT ms FROM cutoff)))
WHERE token IS NOT NULL;
