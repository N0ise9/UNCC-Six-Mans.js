-- A reader who already received page zero can finish the same report during a refresh.
-- Retain only the remaining parts of multipart reports, scoped to the original guild.
CREATE TABLE analytics_previous_pages (
    guild TEXT NOT NULL REFERENCES analytics_snapshots(guild) ON DELETE CASCADE,
    request TEXT NOT NULL, part INTEGER NOT NULL, parts INTEGER NOT NULL,
    expires INTEGER NOT NULL, snapshot TEXT NOT NULL,
    PRIMARY KEY(guild,request,part)
) WITHOUT ROWID;
DROP TRIGGER analytics_new_request;
CREATE TRIGGER analytics_new_request BEFORE UPDATE OF request ON analytics_snapshots
WHEN OLD.request<>NEW.request BEGIN
    DELETE FROM analytics_previous_pages WHERE guild=OLD.guild AND expires<=unixepoch();
    INSERT INTO analytics_previous_pages(guild,request,part,parts,expires,snapshot)
        SELECT guild,OLD.request,part,OLD.parts,unixepoch()+90,snapshot FROM analytics_pages
        WHERE guild=OLD.guild AND part>0 AND OLD.state='ready' AND OLD.expires>unixepoch();
    DELETE FROM analytics_pages WHERE guild=OLD.guild;
END;
