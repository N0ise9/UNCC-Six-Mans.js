-- Per-slot effective dates let a device recognize a delayed replay using the roster as it stood during play.
ALTER TABLE series_scopes ADD COLUMN linked_since TEXT;
