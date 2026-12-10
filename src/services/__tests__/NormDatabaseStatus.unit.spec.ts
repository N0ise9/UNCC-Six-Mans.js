import { Pool } from "pg";
import { checkSingleService, getApiStatusCatalog } from "../ApiStatusService";

jest.mock("pg", () => ({ Pool: jest.fn() }));

const service = { id: "norm-database", name: "Norm Database", pageUrl: "", type: "norm-database" as const };
const pool = jest.mocked(Pool);
const query = jest.fn();
const end = jest.fn();
const url = "postgresql://test:fixture@127.0.0.1:5432/NormPlayerStats";
const originalUrl = process.env.NORM_STATS_DATABASE_URL;

beforeEach(() => {
  jest.resetAllMocks();
  delete process.env.NORM_STATS_DATABASE_URL;
  pool.mockImplementation(() => ({ end, on: jest.fn(), query } as unknown as Pool));
});

afterEach(() => {
  if (originalUrl === undefined) delete process.env.NORM_STATS_DATABASE_URL;
  else process.env.NORM_STATS_DATABASE_URL = originalUrl;
});

it("adds one shared row only when the stats database is configured", () => {
  expect(getApiStatusCatalog().generalServices.some((entry) => entry.service.id === service.id)).toBe(false);
  process.env.NORM_STATS_DATABASE_URL = url;
  const catalog = getApiStatusCatalog();
  expect(catalog.generalServices.filter((entry) => entry.service.id === service.id)).toEqual([
    { categoryName: "NormJS", service },
  ]);
  expect(catalog.displayCategories[0]).toEqual({ name: "NormJS", services: [service] });
});

it("checks the database with a bounded read-only query and closes the connection", async () => {
  process.env.NORM_STATS_DATABASE_URL = url;
  await expect(checkSingleService(service)).resolves.toMatchObject({ id: service.id, status: "operational" });
  expect(pool).toHaveBeenCalledWith(expect.objectContaining({
    connectionString: url,
    connectionTimeoutMillis: 4000,
    max: 1,
    query_timeout: 3000,
    statement_timeout: 2000,
  }));
  expect(query).toHaveBeenCalledTimes(1);
  expect(query).toHaveBeenCalledWith("SELECT 1");
  expect(end).toHaveBeenCalledTimes(1);
});

it("shows an outage without exposing connection details when the query fails", async () => {
  process.env.NORM_STATS_DATABASE_URL = url;
  query.mockRejectedValueOnce(new Error(url));
  const status = await checkSingleService(service);
  expect(status).toMatchObject({
    description: "Norm could not query its stats database.",
    status: "major_outage",
  });
  expect(JSON.stringify(status)).not.toContain("fixture");
  expect(end).toHaveBeenCalledTimes(1);
});

it("does not contact an unconfigured or invalid database", async () => {
  process.env.NORM_STATS_DATABASE_URL = "invalid";
  await expect(checkSingleService(service)).resolves.toMatchObject({ status: "unknown" });
  expect(pool).not.toHaveBeenCalled();
});
