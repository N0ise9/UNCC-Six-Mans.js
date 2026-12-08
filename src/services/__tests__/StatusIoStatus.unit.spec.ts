import { parseStatusIoStatus } from "../StatusIoStatus";

const page = "https://neonstatus.com/";
const started = "2026-11-13T17:57:00Z";
const updated = "2026-11-13T18:12:00Z";

function snapshot(code = 100) {
  return {
    result: {
      incidents: [],
      maintenance: { active: [], upcoming: [] },
      status: [],
      status_overall: { status_code: code, updated },
    },
  };
}

describe("parseStatusIoStatus", () => {
  it.each([
    [100, "operational"],
    [200, "under_maintenance"],
    [300, "degraded_performance"],
    [400, "partial_outage"],
    [500, "major_outage"],
    [600, "major_outage"],
  ])("maps provider status %s to %s", (code, status) => {
    const parsed = parseStatusIoStatus(JSON.stringify(snapshot(Number(code))), page);
    expect(parsed.status).toBe(status);
    if (code === 600) expect(parsed.description).toContain("Security event");
  });

  it("uses the latest incident state and includes the affected Neon database region", () => {
    const json = snapshot();
    const incident = {
      _id: "6b1599c08eae0c05ee27292a",
      components_affected: [{ name: "Database Connectivity" }],
      containers_affected: [{ name: "AWS us-east-1" }],
      datetime_open: started,
      messages: [
        { datetime: updated, details: "We identified the cause.", state: 200, status: 400 },
        { datetime: started, details: "Investigating connection timeouts.", state: 100, status: 300 },
      ],
      name: "Database connectivity issues",
    };
    const parsed = parseStatusIoStatus(
      JSON.stringify({
        result: {
          ...json.result,
          incidents: [incident],
          status: [
            {
              name: "Database Connectivity",
              status_code: 100,
              containers: [
                { name: "AWS us-east-1", status_code: 400 },
                { name: "AWS eu-west-2", status_code: 100 },
              ],
            },
          ],
        },
      }),
      page
    );
    expect(parsed.status).toBe("partial_outage");
    expect(parsed.description).toContain("Database Connectivity (AWS us-east-1)");
    expect(parsed.description).not.toContain("AWS eu-west-2");
    expect(parsed.incidents).toEqual([
      {
        id: incident._id,
        created_at: started,
        impact: "partial_outage",
        name: incident.name,
        shortlink: page,
        status: "identified",
        incident_updates: [
          { body: "We identified the cause.", created_at: updated },
          { body: "Investigating connection timeouts.", created_at: started },
        ],
      },
    ]);
  });

  it("uses only active Roblox maintenance and leaves future notices off the dashboard", () => {
    const event = {
      _id: "6b11ea7621e01b03cf790232",
      name: "Asset Creation Planned Maintenance",
      datetime_open: started,
      datetime_planned_start: "2030-01-01T00:00:00Z",
      messages: [{ details: "Maintenance started early.", datetime: updated, state: 200, status: 200 }],
    };
    const json = snapshot();
    const pageUrl = "https://status.roblox.com/";
    const parse = (active: Array<typeof event>) =>
      parseStatusIoStatus(
        JSON.stringify({
          result: {
            ...json.result,
            maintenance: { active, upcoming: [{ ...event, _id: "upcoming" }] },
          },
        }),
        pageUrl
      );
    expect(parse([])).toMatchObject({ status: "operational", incidents: [] });
    expect(parse([event])).toMatchObject({
      status: "under_maintenance",
      incidents: [{ id: event._id, name: event.name, status: "in_progress", shortlink: pageUrl }],
    });
  });

  it("reports a manually degraded Databricks component without an incident", () => {
    const json = snapshot();
    const pageUrl = "https://status.databricks.com/";
    const parsed = parseStatusIoStatus(
      JSON.stringify({
        result: {
          ...json.result,
          status: [{ name: "Databricks SQL", status_code: 300, containers: [] }],
        },
      }),
      pageUrl
    );
    expect(parsed.status).toBe("degraded_performance");
    expect(parsed.incidents).toMatchObject([{ name: "Databricks SQL", created_at: updated, shortlink: pageUrl }]);
  });

  it.each(["not JSON", "{}", JSON.stringify(snapshot(999)), JSON.stringify({ result: { status_overall: {} } })])(
    "rejects malformed or unsupported summaries",
    (body) => {
      expect(() => parseStatusIoStatus(body, page)).toThrow();
    }
  );
});
