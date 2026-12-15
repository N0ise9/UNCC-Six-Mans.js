

const flags = ["startWithWindows", "browserLinks", "keepRecordings", "replayImport",
  "replayAutosave", "replayAutosaveVerified", "matchContext"] as const;
const rates = new Set([30, 45, 60, 90, 120]);
const namedKeys = new Set(["Use game binding", "Backspace", "Grave / Tilde (` / ~)", "Minus (-)",
  "Equals (=)", "Left Bracket ([)", "Right Bracket (])", "Backslash (\\)", "Semicolon (;)",
  "Apostrophe (')", "Comma (,)", "Period (.)", "Slash (/)"]);

export function validCompanionSettings(value: unknown): boolean {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  const snapshot = value as Record<string, unknown>;
  if (Object.keys(snapshot).length !== flags.length + 2 ||
      !flags.every(key => typeof snapshot[key] === "boolean") ||
      typeof snapshot.captureRate !== "number" || !rates.has(snapshot.captureRate)) return false;
  const key = snapshot.replayKey;
  return typeof key === "string" && (namedKeys.has(key) || /^(?:[A-Z0-9]|F[1-9]|F11|NumPad[0-9])$/.test(key));
}
