import { checkSingleService, getApiStatusCatalog, summarizeIssues } from "../ApiStatusService";

const service = getApiStatusCatalog().generalServices.find(({ service }) => service.id === "googleworkspace")!.service;
const feed = "https://www.google.com/appsstatus/dashboard/incidents.json";
const title = "ChromeOS customers are experiencing issues installing version-pinned apps and extensions.";
const firstText = `**Title**\n${title}\n**Description**\nEngineers identified the cause and started mitigation.`;
const first = {
  when: "2026-12-07T23:38:16Z",
  modified: "2026-12-08T03:21:25Z",
  text: firstText,
  status: "SERVICE_INFORMATION",
};
const latest = {
  when: "2026-12-08T12:11:19Z",
  text: "Mitigation is ongoing. Existing installations continue to work.",
  status: "SERVICE_INFORMATION",
};
const advisory = {
  id: "oZGf98jg394wcUgUyu8G",
  begin: "2026-12-04T19:16:00Z",
  created: first.when,
  affected_products: [{ title: "ChromeOS" }],
  external_desc: firstText,
  updates: [first, latest],
  most_recent_update: latest,
  status_impact: "SERVICE_INFORMATION",
};

describe("Google Workspace structured incident feed", () => {
  const originalFetch = global.fetch;
  beforeEach(() => {
    jest.useFakeTimers({ now: Date.parse("2026-12-18T12:00:00Z") });
  });
  afterEach(() => {
    global.fetch = originalFetch;
    jest.useRealTimers();
  });

  function check(body: unknown, status = 200) {
    global.fetch = jest.fn(async () => new Response(JSON.stringify(body), { status }));
    return checkSingleService(service);
  }

  it("retains an older ChromeOS advisory alongside more recent resolved reports, with actual update times and detail", async () => {
    const result = await check([
      { ...advisory, id: "closed", end: "2026-12-17T18:00:00Z" },
      { ...advisory, id: "available", most_recent_update: { status: "AVAILABLE", when: "2026-12-17T20:00:00Z" } },
      advisory,
    ]);
    expect(global.fetch).toHaveBeenCalledTimes(1);
    expect(global.fetch).toHaveBeenCalledWith(feed, expect.anything());
    expect(result.status).toBe("advisory");
    expect(result.description).toBe("ChromeOS · Service information");
    expect(result.incidents).toEqual([
      expect.objectContaining({
        name: title,
        id: advisory.id,
        created_at: advisory.begin,
        status: "Service information",
        impact: "advisory",
        shortlink: `https://www.google.com/appsstatus/dashboard/incidents/${advisory.id}`,
        incident_updates: [
          { created_at: latest.when, body: latest.text },
          { created_at: first.when, body: firstText },
        ],
      }),
    ]);
  });

  it("uses the current product impact for disruptions and for scoped outages, including high severity", async () => {
    const drive = {
      ...advisory,
      id: "drive",
      affected_products: [{ title: "Google Drive" }],
      status_impact: "SERVICE_OUTAGE",
      most_recent_update: {
        status: "SERVICE_DISRUPTION",
        when: "2026-12-09T03:00:00Z",
        text: "Drive latency persists.",
      },
    };
    const keep = {
      ...advisory,
      id: "keep",
      affected_products: [{ title: "Google Keep" }],
      status_impact: "SERVICE_OUTAGE",
      external_desc: "**Summary:**\nGoogle Keep is unavailable in the browser.",
      severity: "high",
      updates: [],
      most_recent_update: undefined,
    };
    const disruption = await check([advisory, drive]);
    expect(disruption.status).toBe("degraded_performance");
    expect(disruption.description).toBe("Google Drive · Service disruption");
    const result = await check([advisory, drive, keep]);
    expect(result.status).toBe("partial_outage");
    expect(result.description).toBe("Google Keep · Service outage");
    expect(result.incidents?.map((i) => [i.id, i.impact])).toEqual([
      ["keep", "partial_outage"],
      ["drive", "degraded_performance"],
      [advisory.id, "advisory"],
    ]);
  });

  it("counts notices and unavailable feeds separately from incidents with service impact", async () => {
    const healthy = await check([]);
    const notice = await check([advisory]);
    const unavailable = await check({ error: "Service unavailable" }, 503);
    expect(healthy.status).toBe("operational");
    expect(unavailable.status).toBe("unknown");
    expect(global.fetch).toHaveBeenCalledTimes(1);
    expect(
      summarizeIssues([
        { name: "Test", services: [healthy, notice, unavailable, { ...notice, status: "major_outage" }] },
      ])
    ).toEqual({ advisories: 1, operational: 1, unknown: 1, issues: 1, critical: 1 });
  });

  it.each([
    { reason: "invalid schema", body: { unexpected: "schema" } },
    { reason: "missing incident identity", body: [{}] },
    { reason: "unrecognized impact", body: [{ ...advisory, most_recent_update: { status: "UNRECOGNIZED" } }] },
  ])("reports unknown for $reason", async ({ body }) => {
    expect((await check(body)).status).toBe("unknown");
    expect(global.fetch).toHaveBeenCalledTimes(1);
  });
});
