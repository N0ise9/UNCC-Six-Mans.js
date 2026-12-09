-- Existing rows and in-flight writes from the previous Worker retain their legacy format flags.
ALTER TABLE pending ADD COLUMN format_version INTEGER;
