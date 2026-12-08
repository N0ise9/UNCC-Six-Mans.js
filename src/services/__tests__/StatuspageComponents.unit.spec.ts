import { checkSingleService, ServiceConfig } from "../ApiStatusService";

const groupId = "d4t23tydt16z";
const rocketLeague: ServiceConfig = {
  componentGroupId: groupId,
  id: "rocketleague",
  name: "Rocket League",
  pageUrl: "https://status.epicgames.com/",
  type: "statuspage",
};
const geforce: ServiceConfig = {
  id: "geforcenow",
  name: "NVIDIA GeForce NOW",
  pageUrl: "https://status.geforcenow.com/",
  type: "statuspage",
};
const group = { components: ["game"], group: true, id: groupId, name: "Rocket League", status: "operational" };
const game = { id: "game", name: "Game Services", status: "operational" };
const chat = { group_id: groupId, id: "chat", name: "Voice Chat", status: "operational" };
const other = { id: "fortnite", name: "Fortnite", status: "major_outage" };
const siteOutage = { description: "Epic-wide outage", indicator: "critical" };
const maintenance = { description: "Service Under Maintenance", indicator: "maintenance" };

function update(body: string, ...ids: string[]) {
  return { affected_components: ids.map((code) => ({ code })), body, created_at: "2026-12-01T12:00:00Z" };
}

function incident(id: string, ...ids: string[]) {
  return { components: ids.map((id) => ({ id })), id, impact: "critical", name: id, status: "identified" };
}

function futureWork(...ids: string[]) {
  return { ...incident("future", ...ids), scheduled_for: "2099-01-01T00:00:00Z", status: "scheduled" };
}

function serve(summary: unknown) {
  return jest.spyOn(global, "fetch").mockImplementation(async () => Response.json(summary));
}

afterEach(() => jest.restoreAllMocks());

describe("product status on shared Statuspages", () => {
  it("ignores the site summary, other games' incidents and unscoped updates", async () => {
    serve({
      components: [game, group, chat, other],
      incidents: [
        incident("Other game incident", other.id),
        incident("Page-wide notice"),
        { ...incident("Unrelated update"), incident_updates: [update("Fortnite news", other.id)] },
      ],
      scheduled_maintenances: [{ ...incident("Other maintenance", other.id), status: "in_progress" }],
      status: siteOutage,
    });
    const result = await checkSingleService(rocketLeague);
    expect(result).toMatchObject({ description: "", incidents: [], status: "operational" });
  });

  it("uses this game's component severity and excludes unrelated updates in a shared incident", async () => {
    serve({
      components: [group, game, { ...chat, status: "degraded_performance" }, other],
      incidents: [
        {
          ...incident("Shared voice problem", chat.id, other.id),
          incident_updates: [
            update("Other game's voice", other.id),
            update("Rocket League voice", chat.id),
            update("No scope"),
          ],
        },
      ],
      status: siteOutage,
    });
    const result = await checkSingleService(rocketLeague);
    expect(result.status).toBe("degraded_performance");
    expect(result.incidents).toHaveLength(1);
    expect(result.incidents![0].incident_updates?.map((u) => u.body)).toEqual(["Rocket League voice"]);
  });

  it("recognizes group IDs, child membership and update-only attribution for ongoing maintenance", async () => {
    serve({
      components: [group, game, chat, other],
      scheduled_maintenances: [
        { ...incident("Group work", groupId), status: "in_progress" },
        { ...incident("Game work"), incident_updates: [update("Match service work", game.id)], status: "in_progress" },
        futureWork(chat.id),
      ],
      status: siteOutage,
    });
    const result = await checkSingleService(rocketLeague);
    expect(result.status).toBe("under_maintenance");
    expect(result.incidents?.map((i) => i.name).sort()).toEqual(["Game work", "Group work"]);
  });

  it("reports unknown if the configured group is absent even when the provider site is healthy", async () => {
    const fetch = serve({
      components: [other, chat],
      status: { description: "All Systems Operational", indicator: "none" },
    });
    expect((await checkSingleService(rocketLeague)).status).toBe("unknown");
    expect(fetch).toHaveBeenCalledTimes(1);
  });
});

describe("component maintenance", () => {
  const active = { id: "lax", name: "Los Angeles", status: "under_maintenance" };
  const scheduled = { id: "nyc", name: "New York", status: "under_maintenance" };

  it("reports an actively maintained GeForce NOW region while other regions have future work", async () => {
    serve({
      components: [active, scheduled],
      incidents: [{ ...incident("Informational game update"), impact: "none" }],
      scheduled_maintenances: [futureWork(scheduled.id)],
      status: maintenance,
    });
    const result = await checkSingleService(geforce);
    expect(result.status).toBe("under_maintenance");
    expect(result.incidents?.map((i) => i.name)).toEqual(["Los Angeles"]);
  });

  it("keeps a future-only maintenance window out of the current status", async () => {
    serve({ components: [scheduled], scheduled_maintenances: [futureWork(scheduled.id)], status: maintenance });
    expect(await checkSingleService(geforce)).toMatchObject({ incidents: [], status: "operational" });
  });
});
