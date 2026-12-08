import { parseGameNetworkStatus } from "../GameNetworkStatus";

const xbox = "https://support.xbox.com/en-US/xbox-live-status";
const psn = "https://status.playstation.com/en-us/";
const lol = "https://status.riotgames.com/?product=leagueoflegends";
const valorant = "https://status.riotgames.com/?product=valorant";

function xboxState(id: number, name: string) {
  return { Id: id, Name: name };
}

function psnCountry(code: string, serviceStatus: unknown[] = [], status: unknown[] = []) {
  return { countryCode: code, services: [{ serviceId: "store", serviceName: "Store", status: serviceStatus }], status };
}

describe("parseGameNetworkStatus", () => {
  it("reads a healthy Xbox XML feed, including singleton categories and empty incident lists", () => {
    const xml = `<ServiceStatus><Status><Overall><State>None</State><Id>1</Id></Overall></Status>
      <CoreServices><Category><Id>23</Id><Name>Account &amp; profile</Name><Status><Id>1</Id></Status>
      <Scenarios><Scenario><Id>18</Id><Name>Sign-in</Name><Status><Id>1</Id></Status>
      <Description>You may be unable to sign in.</Description><Incidents/></Scenario></Scenarios></Category>
      </CoreServices><Titles/></ServiceStatus>`;
    expect(parseGameNetworkStatus("xbox", xml, xbox)).toMatchObject({ incidents: [], status: "operational" });
  });

  it("reads an Xbox game-specific outage alongside a healthy core service", () => {
    const healthy = xboxState(1, "None");
    const impacted = xboxState(2, "Impacted");
    const payload = {
      CoreServices: [{ Id: 23, Name: "Account & profile", Scenarios: [], Status: healthy }],
      Status: { Overall: { Id: 2, State: "Impacted" } },
      Titles: [
        {
          Id: 16,
          Name: "Games & gaming",
          Status: impacted,
          Scenarios: [
            {
              Id: 5,
              Name: "Matchmaking",
              Status: impacted,
              Incidents: [
                { Id: 987, Begin: "2026-12-01T12:00:00Z", LevelOfImpact: xboxState(3, "High"), Status: impacted },
              ],
            },
          ],
        },
      ],
    };
    expect(parseGameNetworkStatus("xbox", JSON.stringify(payload), xbox)).toMatchObject({
      incidents: [{ id: "xbox-987", name: "Games & gaming — Matchmaking", shortlink: xbox }],
      status: "major_outage",
    });
  });

  it.each([
    ["2099-06-01", "operational"],
    ["2020-06-01", "under_maintenance"],
  ])("reads the Xbox maintenance window starting %s", (begin, status) => {
    const maintenance = xboxState(3, "ScheduledMaintenance");
    const data = {
      Status: { Overall: { Id: 3, State: "ScheduledMaintenance" } },
      Titles: [
        {
          Id: 16,
          Name: "Games",
          Status: maintenance,
          Scenarios: [
            {
              Id: 17,
              Name: "Game saves",
              Status: maintenance,
              Incidents: [{ Id: 101, Status: maintenance, Begin: begin }],
            },
          ],
        },
      ],
    };
    expect(parseGameNetworkStatus("xbox", JSON.stringify(data), xbox).status).toBe(status);
  });

  it("ignores other countries and Sony pre-maintenance notices when US services are healthy", () => {
    const scheduled = { message: { messageKey: "tbone.preMaintenance" }, statusId: "later", statusType: "Maintenance" };
    const payload = {
      countries: [psnCountry("CA", [{ statusType: "Outage" }]), psnCountry("US", [scheduled], [scheduled])],
    };
    expect(parseGameNetworkStatus("playstation", JSON.stringify(payload), psn)).toMatchObject({
      incidents: [],
      status: "operational",
    });
  });

  it("deduplicates US notices across country and service while preserving partial outage scope", () => {
    const issue = { startDate: "2026-12-01T12:00:00Z", statusId: "issue", statusType: "Outage" };
    const country = psnCountry("US", [issue], [issue]);
    country.services.push({ serviceId: "account", serviceName: "Account Management", status: [] });
    const payload = { countries: [country] };
    expect(parseGameNetworkStatus("playstation", JSON.stringify(payload), psn)).toMatchObject({
      incidents: [{ id: "psn-issue", name: "Store", shortlink: psn }],
      status: "partial_outage",
    });
  });

  it("recognizes outages across every US PlayStation service and a resource-specific degradation", () => {
    const country = psnCountry("US", [{ statusId: "outage", statusType: "Outage" }]);
    const read = () => parseGameNetworkStatus("playstation", JSON.stringify({ countries: [country] }), psn);
    expect(read().status).toBe("major_outage");
    country.services[0].status.length = 0;
    Object.assign(country.services[0], {
      resources: [{ resourceName: "Checkout", status: [{ statusId: "slow", statusType: "Degraded" }] }],
    });
    expect(read()).toMatchObject({ incidents: [{ name: "Store — Checkout" }], status: "degraded_performance" });
  });

  it.each([
    ["NA1", lol],
    ["NA", valorant],
  ])("accepts an empty healthy Riot %s feed", (id, page) => {
    const payload = JSON.stringify({ id, incidents: [], maintenances: [] });
    expect(parseGameNetworkStatus("riot", payload, page)).toMatchObject({ incidents: [], status: "operational" });
  });

  it("reports the English public update and affected platforms for a VALORANT incident", () => {
    const incident = {
      id: 7,
      incident_severity: "warning",
      platforms: ["ps5", "xbox"],
      titles: [
        { locale: "fr_FR", content: "Connexion" },
        { locale: "en_US", content: "Login problems" },
      ],
      updates: [
        { created_at: "2026-01-01", publish: false, translations: [{ locale: "en_US", content: "Draft" }] },
        { created_at: "2026-01-02", publish: true, translations: [{ locale: "en_US", content: "Investigating." }] },
      ],
    };
    const data = JSON.stringify({ id: "NA", incidents: [incident], maintenances: [] });
    expect(parseGameNetworkStatus("riot", data, valorant)).toMatchObject({
      incidents: [
        {
          id: "riot-NA-7",
          incident_updates: [{ body: "Investigating.", created_at: "2026-01-02" }],
          name: "Login problems (ps5, xbox)",
          shortlink: valorant,
        },
      ],
      status: "degraded_performance",
    });
  });

  it("includes only ongoing Riot maintenance and skips archived incidents", () => {
    const data = {
      id: "NA1",
      incidents: [{ archive_at: "2020-01-01T00:00:00Z", incident_severity: "critical" }],
      maintenances: [
        { maintenance_status: "scheduled" },
        { maintenance_status: "complete" },
        { id: 9, maintenance_status: "in_progress", titles: [{ locale: "en_US", content: "Queues disabled" }] },
      ],
    };
    expect(parseGameNetworkStatus("riot", JSON.stringify(data), lol)).toMatchObject({
      incidents: [{ name: "Queues disabled" }],
      status: "under_maintenance",
    });
  });

  it.each([
    ["xbox", xbox, ""],
    ["xbox", xbox, "<ServiceStatus>"],
    ["xbox", xbox, "{}"],
    ["playstation", psn, "not JSON"],
    ["playstation", psn, '{"countries":[]}'],
    ["playstation", psn, JSON.stringify({ countries: [psnCountry("CA")] })],
    ["playstation", psn, JSON.stringify({ countries: [psnCountry("US", [{ statusType: "FutureUnspecified" }])] })],
    ["riot", lol, '{"id":"NA1","maintenances":[]}'],
    ["riot", valorant, '{"id":"NA1","incidents":[],"maintenances":[]}'],
  ] as const)("returns unknown for unsupported or malformed %s data", (format, page, body) => {
    expect(parseGameNetworkStatus(format, body, page)).toMatchObject({ incidents: [], status: "unknown" });
  });
});
