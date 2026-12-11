import { isDatabaseDisconnect, nextDatabaseRetry } from "../databaseReconnect";

describe("database reconnect policy", () => {
  it("recognizes socket, Postgres failover and nested Prisma adapter errors", () => {
    expect(isDatabaseDisconnect({code:"ECONNREFUSED"})).toBe(true);
    expect(isDatabaseDisconnect({code:"57P03"})).toBe(true);
    expect(isDatabaseDisconnect({cause:{meta:{driverAdapterError:{cause:{kind:"ConnectionClosed"}}}}})).toBe(true);
    expect(isDatabaseDisconnect({message:"Connection terminated unexpectedly"})).toBe(true);
  });
  it("does not retry authentication, TLS, statement or ambiguous-transaction codes", () => {
    for (const code of ["P1000", "28P01", "CERT_HAS_EXPIRED", "57014", "40001", "08007"]) {
      expect(isDatabaseDisconnect({code})).toBe(false);
    }
  });
  it("backs off without giving up on successive connection attempts", () => {
    let delay = 0;
    const delays = Array.from({length:10},()=>delay=nextDatabaseRetry(delay));
    expect(delays).toEqual([2000,4000,8000,16000,32000,60000,60000,60000,60000,60000]);
  });
});
