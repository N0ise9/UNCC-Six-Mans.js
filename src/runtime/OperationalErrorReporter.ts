import { logTimestamp } from "./logTime";
import { stripVTControlCharacters } from "node:util";

const REMINDER_MS = 5 * 60_000;

const knownCauses: Record<string, string> = {
  "10003": "Discord channel no longer exists",
  "10008": "Discord message no longer exists",
  "10062": "Discord interaction is no longer available",
  "50001": "Bot lacks access to the Discord resource",
  "50013": "Bot lacks a required Discord permission",
  EAI_AGAIN: "DNS lookup temporarily failed",
  ECONNREFUSED: "Connection refused",
  ECONNRESET: "Connection reset",
  EHOSTUNREACH: "Host unreachable",
  ENETUNREACH: "Network unreachable",
  ENOTFOUND: "DNS lookup failed",
  ETIMEDOUT: "Connection timed out",
  UND_ERR_CONNECT_TIMEOUT: "Connection timed out",
  UND_ERR_HEADERS_TIMEOUT: "Timed out waiting for response headers",
  UND_ERR_SOCKET: "Connection closed unexpectedly",
};

function safeText(value: string): string {
  return stripVTControlCharacters(value)
    .replace(/(?:https?|postgres(?:ql)?):\/\/\S+/gi, "[URL]")
    .replace(/\b(Bearer|Bot)\s+[\w.+/=-]{12,}/gi, "$1 [redacted]")
    .replace(/\bsk-[\w-]+|\b[\w-]{20,}\.[\w-]{6}\.[\w-]{20,}/g, "[redacted]")
    .replace(/\b(password|token|api[_ -]?key|secret)\s*[:=]\s*[^\s,;]+/gi, "$1=[redacted]")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, 350);
}

export function isUnknownDiscordMessage(error: unknown): boolean {
  return (
    typeof error === "object" && error !== null && "code" in error && (error.code === 10008 || error.code === "10008")
  );
}

export function describeOperationalError(error: unknown): string {
  let current = error;
  let code: string | undefined;
  let status: number | undefined;
  let message = "";
  let name = "";
  // fetch can wrap a network error in a TypeError or AggregateError.
  for (let depth = 0; depth < 5 && current !== null && typeof current === "object"; depth++) {
    const entry = current as Record<string, unknown>;
    if (!code && (typeof entry.code === "string" || typeof entry.code === "number")) code = String(entry.code);
    const httpStatus = entry.status ?? entry.statusCode;
    if (!status && typeof httpStatus === "number") status = httpStatus;
    if (typeof entry.message === "string" && entry.message.trim()) message = entry.message;
    if (typeof entry.name === "string" && entry.name !== "Error") name = entry.name;
    current = entry.cause ?? (Array.isArray(entry.errors) ? entry.errors[0] : undefined);
  }

  const identifiers = [status && `HTTP ${status}`, code].filter(Boolean).join(" ");
  const detail =
    (code && Object.hasOwn(knownCauses, code) && knownCauses[code]) ||
    message ||
    (typeof error === "string" && error) ||
    name ||
    "Unknown error";
  if (!identifiers && (error instanceof TypeError || error instanceof ReferenceError || error instanceof RangeError)) {
    const location = error.stack?.split("\n").find((line) => line.trimStart().startsWith("at "));
    return safeText(`${error.name}: ${detail} ${location?.trim() ?? ""}`);
  }
  return safeText(identifiers ? `${identifiers}: ${detail}` : detail);
}

type Failure = {
  count: number;
  description: string;
  firstAt: number;
  label: string;
  lastAt: number;
  reportedCauses: Set<string>;
  reportedCount: number;
  windowStartedAt: number;
};

function elapsed(firstAt: number, now: number): string {
  return `${Math.max(0, Math.round((now - firstAt) / 1000))}s`;
}

export class OperationalErrorReporter {
  private readonly failures = new Map<string, Failure>();

  failure(key: string, label: string, error: unknown): void {
    const now = Date.now();
    const description = describeOperationalError(error);
    const previous = this.failures.get(key);
    if (!previous) {
      this.failures.set(key, {
        count: 1,
        description,
        firstAt: now,
        label,
        lastAt: now,
        reportedCauses: new Set([description]),
        reportedCount: 1,
        windowStartedAt: now,
      });
      console.error(`[${logTimestamp(new Date(now))}] ${label} failed: ${description}`);
      return;
    }

    previous.count++;
    previous.lastAt = now;
    previous.description = description;
    if (now - previous.windowStartedAt >= REMINDER_MS) {
      previous.reportedCauses.clear();
      previous.windowStartedAt = now;
    }
    if (previous.reportedCauses.has(description)) return;
    previous.reportedCauses.add(description);
    previous.reportedCount = previous.count;
    console.error(
      `[${logTimestamp(new Date(now))}] ${label} still failing (${previous.count} failures in ` +
        `${elapsed(previous.firstAt, now)}): ${description}`
    );
  }

  recovered(key: string): void {
    const previous = this.failures.get(key);
    if (!previous) return;
    this.failures.delete(key);
    const now = Date.now();
    const attempts = previous.count === 1 ? "attempt" : "attempts";
    console.info(
      `[${logTimestamp(new Date(now))}] ${previous.label} recovered after ` +
        `${previous.count} failed ${attempts} over ${elapsed(previous.firstAt, now)}.`
    );
  }

  clear(key: string): void {
    const previous = this.failures.get(key);
    if (previous && previous.count > previous.reportedCount) {
      console.info(
        `[${logTimestamp()}] ${previous.label} stopped with ${previous.count} failures. ` +
          `last failure at ${logTimestamp(new Date(previous.lastAt))}: ${previous.description}`
      );
    }
    this.failures.delete(key);
  }

  clearAll(): void {
    for (const key of this.failures.keys()) this.clear(key);
  }
}
