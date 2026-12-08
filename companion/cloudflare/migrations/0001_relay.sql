-- Only the relay queue and device authorization state live here. Norm keeps permanent stats in PostgreSQL.
CREATE TABLE links (
    link TEXT PRIMARY KEY, guild TEXT NOT NULL, user TEXT NOT NULL, player TEXT NOT NULL,
    code TEXT UNIQUE, expires INTEGER, token TEXT UNIQUE,
    utc_day INTEGER NOT NULL DEFAULT -1, accepted INTEGER NOT NULL DEFAULT 0,
    bytes_waiting INTEGER NOT NULL DEFAULT 0, receipts TEXT NOT NULL DEFAULT ''
);
CREATE TABLE revoked (link TEXT PRIMARY KEY, created INTEGER NOT NULL);
CREATE INDEX revoked_age ON revoked(created);
CREATE INDEX unpaired_expiry ON links(expires) WHERE token IS NULL;
CREATE TABLE queue_budget (
    id INTEGER PRIMARY KEY CHECK(id=1),
    utc_day INTEGER NOT NULL DEFAULT -1, accepted INTEGER NOT NULL DEFAULT 0, bytes_waiting INTEGER NOT NULL DEFAULT 0,
    pending_count INTEGER NOT NULL DEFAULT 0, work_day INTEGER NOT NULL DEFAULT -1, charged INTEGER NOT NULL DEFAULT 0
);
INSERT INTO queue_budget(id) VALUES(1);
CREATE TABLE pending (
    link TEXT NOT NULL REFERENCES links(link) ON DELETE CASCADE, batch TEXT NOT NULL,
    created INTEGER NOT NULL, digest TEXT NOT NULL, body BLOB NOT NULL CHECK(length(body) BETWEEN 18 AND 1048576),
    UNIQUE(link,batch)
);
-- rowid gives FIFO pulls and expiry without a second index. All clock values come from the relay.
-- Only a successful, new insertion consumes quota. A retry of an already pending ID is read-only.
CREATE TRIGGER received AFTER INSERT ON pending BEGIN
    UPDATE queue_budget SET
      accepted=CASE WHEN utc_day=NEW.created/86400 THEN accepted+1 ELSE 1 END,
      utc_day=NEW.created/86400,
      charged=4+CASE WHEN work_day=NEW.created/86400 THEN charged ELSE 0 END, work_day=NEW.created/86400,
      bytes_waiting=bytes_waiting+length(NEW.body), pending_count=pending_count+1 WHERE id=1;
    UPDATE links SET
      accepted=CASE WHEN utc_day=NEW.created/86400 THEN accepted+1 ELSE 1 END,
      utc_day=NEW.created/86400,
      bytes_waiting=bytes_waiting+length(NEW.body) WHERE link=NEW.link;
END;
CREATE TRIGGER removed AFTER DELETE ON pending BEGIN
    UPDATE queue_budget SET bytes_waiting=bytes_waiting-length(OLD.body),pending_count=pending_count-1,
      charged=5+CASE WHEN work_day=unixepoch()/86400 THEN charged ELSE 0 END,work_day=unixepoch()/86400 WHERE id=1;
    UPDATE links SET bytes_waiting=bytes_waiting-length(OLD.body) WHERE link=OLD.link;
END;
