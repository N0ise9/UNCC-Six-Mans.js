import { describeOperationalError, OperationalErrorReporter } from "../OperationalErrorReporter";

describe("OperationalErrorReporter", () => {
  beforeEach(() => {
    jest.useFakeTimers({ now: Date.parse("2026-12-08T06:00:00Z") });
    jest.spyOn(console, "error").mockImplementation(() => undefined);
    jest.spyOn(console, "info").mockImplementation(() => undefined);
  });

  it("groups wrapped timeouts despite different addresses and summarizes prolonged failures and recovery", () => {
    const reporter = new OperationalErrorReporter();
    const fail = (address: string) =>
      reporter.failure(
        "queue",
        "Queue edit",
        new TypeError("fetch failed", { cause: { code: "UND_ERR_CONNECT_TIMEOUT", message: address } })
      );
    fail("address A");
    fail("address B");
    expect(console.error).toHaveBeenCalledTimes(1);
    expect(console.error).toHaveBeenCalledWith(expect.stringContaining("06:00:00.000Z] Queue edit failed"));
    jest.advanceTimersByTime(300_000);
    fail("address C");
    expect(console.error).toHaveBeenLastCalledWith(expect.stringContaining("3 failures in 300s"));
    reporter.recovered("queue");
    reporter.recovered("queue");
    expect(console.info).toHaveBeenCalledTimes(1);
    expect(console.info).toHaveBeenCalledWith(expect.stringContaining("Queue edit recovered after 3"));
    fail("address A");
    expect(console.error).toHaveBeenCalledTimes(3);
  });

  it("reports different causes and operations immediately and accounts for pending failures at shutdown", () => {
    const reporter = new OperationalErrorReporter();
    reporter.failure("a", "Guild A", { code: "ENOTFOUND" });
    reporter.failure("b", "Guild B", { code: "ENOTFOUND" });
    reporter.failure("a", "Guild A", { code: 50013, status: 403 });
    reporter.failure("a", "Guild A", { code: 50013, status: 403 });
    reporter.failure("a", "Guild A", { code: "ENOTFOUND" });
    expect(console.error).toHaveBeenCalledTimes(3);
    expect(console.error).toHaveBeenLastCalledWith(expect.stringContaining("HTTP 403 50013"));
    reporter.clearAll();
    expect(console.info).toHaveBeenCalledTimes(1);
    expect(console.info).toHaveBeenCalledWith(expect.stringContaining("Guild A stopped with 4 failures"));
    reporter.recovered("a");
    expect(console.info).toHaveBeenCalledTimes(1);
  });

  it("produces a bounded single line without request URLs, connection strings or SDK payloads", () => {
    const detail = describeOperationalError({
      code: "invalid_value",
      message:
        "Denied https://discord.com/api/webhooks/private/token\npostgres://user:pw@server/db " +
        "Bearer abcdefghijklmnopqrstuvwxyz token=hidden sk-example1234",
      requestBody: { secret: "request contents" },
      status: 400,
    });
    expect(detail).toContain("HTTP 400 invalid_value");
    expect(detail).toContain("Denied");
    expect(detail).not.toMatch(/https|postgres|secret|hidden|sk-example|abcdefghijkl|request contents|\n/);
    expect(describeOperationalError(new AggregateError([{ code: "ECONNRESET" }], "multiple failures"))).toContain(
      "Connection reset"
    );
    expect(describeOperationalError(null)).toBe("Unknown error");
  });
});
