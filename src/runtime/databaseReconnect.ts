const retryableCodes = new Set([
  "P1001", "P1002", "P1017", "ECONNREFUSED", "ECONNRESET", "ECONNABORTED", "ETIMEDOUT", "EPIPE",
  "ENETUNREACH", "EHOSTUNREACH", "EAI_AGAIN", "ENOTFOUND", "08000", "08001", "08003", "08006", "57P01",
  "57P02", "57P03", "53300",
]);
const retryableKinds = new Set(["DatabaseNotReachable", "ConnectionClosed", "SocketTimeout"]);
const retryableMessages = new Set([
  "connection terminated unexpectedly", "connection terminated due to connection timeout",
  "timeout exceeded when trying to connect",
]);

export function isDatabaseDisconnect(error: unknown): boolean {
  const pending = [error], seen = new Set<unknown>();
  while (pending.length && seen.size < 12) {
    const value = pending.pop();
    if (!value || typeof value !== "object" || seen.has(value)) continue;
    seen.add(value);
    const fields = value as Record<string, unknown>;
    if (typeof fields.code === "string" && retryableCodes.has(fields.code)) return true;
    if (typeof fields.kind === "string" && retryableKinds.has(fields.kind)) return true;
    if (typeof fields.message === "string" && retryableMessages.has(fields.message.toLowerCase())) return true;
    pending.push(fields.cause, fields.meta, fields.driverAdapterError, fields.originalError);
  }
  return false;
}

/** Back off between fresh connection attempts, never replay an interrupted write. */
export function nextDatabaseRetry(previousMs: number): number {
  return Math.min(60_000, Math.max(2_000, previousMs*2));
}
