import { XMLParser } from "fast-xml-parser";
import type { IncidentInfo, ServiceStatus, StatusLevel } from "./ApiStatusService";

type NetworkStatus = Pick<ServiceStatus, "status" | "description" | "incidents">;
type Notice = { level: StatusLevel; incident?: IncidentInfo };
const levels: StatusLevel[] = [
  "operational",
  "unknown",
  "advisory",
  "under_maintenance",
  "degraded_performance",
  "partial_outage",
  "major_outage",
];
const descriptions: Record<StatusLevel, string> = {
  advisory: "Service advisory",
  degraded_performance: "Degraded performance",
  major_outage: "Major outage",
  operational: "All systems operational",
  partial_outage: "Partial outage",
  under_maintenance: "Under maintenance",
  unknown: "Status unavailable",
};

function record(value: unknown): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Expected an object");
  return value as Record<string, unknown>;
}

function list(value: unknown): unknown[] {
  if (!Array.isArray(value)) throw new Error("Expected a list");
  return value;
}

function text(value: unknown): string {
  return typeof value === "string" ? value.trim() : "";
}

function notice(level: StatusLevel, id: string, name: string, pageUrl: string, created?: string): Notice {
  if (level === "operational" || level === "unknown") return { level };
  return {
    incident: { created_at: created || undefined, id, impact: level, name, shortlink: pageUrl, status: level },
    level,
  };
}

function summarize(notices: Notice[]): NetworkStatus {
  let status: StatusLevel = "operational";
  const incidents = new Map<string, IncidentInfo>();
  for (const entry of notices) {
    if (levels.indexOf(entry.level) > levels.indexOf(status)) status = entry.level;
    if (entry.incident && !incidents.has(entry.incident.id)) incidents.set(entry.incident.id, entry.incident);
  }
  return { description: descriptions[status], incidents: [...incidents.values()], status };
}

// The US endpoint serves XML by default and arrays in its negotiated JSON response.
function xboxList(value: unknown, xmlElement: string): unknown[] {
  if (Array.isArray(value)) return value;
  if (value === "" || value == null) return [];
  const children = record(value)[xmlElement];
  if (!children) throw new Error("Missing Xbox list");
  return Array.isArray(children) ? children : [children];
}

function xboxLevel(value: unknown): StatusLevel {
  const state = record(value);
  switch (Number(state.Id)) {
    case 1:
      return "operational";
    case 2:
      return "partial_outage";
    case 3:
      return "under_maintenance";
    default:
      return "unknown";
  }
}

function xboxNotices(body: string, pageUrl: string): Notice[] {
  const root = body.trimStart().startsWith("<")
    ? record(new XMLParser({ ignoreAttributes: true, processEntities: false }).parse(body, true)).ServiceStatus
    : JSON.parse(body);
  const data = record(root);
  const overall = xboxLevel(record(data.Status).Overall);
  const categories = [...xboxList(data.CoreServices, "Category"), ...xboxList(data.Titles, "Category")];
  if (!categories.length) throw new Error("Missing Xbox categories");
  const notices: Notice[] = [];
  for (const input of categories) {
    const category = record(input);
    const categoryName = text(category.Name).replace(/&amp;/g, "&");
    const categoryLevel = xboxLevel(category.Status);
    const count = notices.length;
    for (const item of xboxList(category.Scenarios, "Scenario")) {
      const scenario = record(item);
      const name = `${categoryName} — ${text(scenario.Name).replace(/&amp;/g, "&")}`;
      const rows = xboxList(scenario.Incidents, "Incident");
      if (!rows.length) {
        const level = xboxLevel(scenario.Status);
        if (level !== "operational") notices.push(notice(level, `xbox-scenario-${scenario.Id}`, name, pageUrl));
      }
      for (const row of rows) {
        const incident = record(row);
        let level = xboxLevel(incident.Status);
        if (level === "under_maintenance" && Date.parse(text(incident.Begin)) > Date.now()) {
          // The category and overall rollups include future scheduled incidents.
          notices.push({ level: "operational" });
          continue;
        }
        if (level === "partial_outage" && incident.LevelOfImpact) {
          const impact = Number(record(incident.LevelOfImpact).Id);
          if (impact === 1) level = "degraded_performance";
          if (impact === 3) level = "major_outage";
        }
        if (level !== "operational") {
          notices.push(notice(level, `xbox-${incident.Id}`, name, pageUrl, text(incident.Begin)));
        }
      }
    }
    if (notices.length === count && categoryLevel !== "operational") {
      notices.push(notice(categoryLevel, `xbox-category-${category.Id}`, categoryName, pageUrl));
    }
  }
  // "Impacted" at the overall level gives no severity. Prefer the affected scenarios' impact levels.
  if (
    !notices.length ||
    overall === "unknown" ||
    (overall === "partial_outage" && notices.every((entry) => entry.level === "operational"))
  ) {
    notices.push(notice(overall, "xbox-US", "Xbox Network (US)", pageUrl));
  }
  return notices;
}

function psnNotices(data: Record<string, unknown>, pageUrl: string): Notice[] {
  const country = record(list(data.countries).find((row) => record(row).countryCode === "US"));
  const services = list(country.services);
  if (!services.length) throw new Error("Missing US PlayStation services");
  const notices: Notice[] = [];
  const add = (rows: unknown, id: string, name: string, outageLevel: StatusLevel) => {
    for (const item of list(rows)) {
      const incident = record(item);
      if (incident.message && record(incident.message).messageKey === "tbone.preMaintenance") continue;
      const type = text(incident.statusType).toLowerCase();
      const mapping: Record<string, StatusLevel> = {
        degraded: "degraded_performance",
        maintenance: "under_maintenance",
        ok: "operational",
        outage: outageLevel,
      };
      const level = Object.hasOwn(mapping, type) ? mapping[type] : "unknown";
      notices.push(notice(level, `psn-${incident.statusId ?? id}`, name, pageUrl, text(incident.startDate)));
    }
  };
  let unavailableServices = 0;
  for (const item of services) {
    const service = record(item);
    const name = text(service.serviceName) || text(service.serviceId);
    const start = notices.length;
    add(service.status, String(service.serviceId), name, "partial_outage");
    if (notices.slice(start).some((entry) => entry.level === "partial_outage")) unavailableServices++;
    for (const row of list(service.resources ?? [])) {
      const resource = record(row);
      add(
        resource.status,
        `${service.serviceId}-${resource.resourceName}`,
        `${name} — ${resource.resourceName}`,
        "partial_outage"
      );
    }
  }
  // Sony repeats service notices at the country level. Keep a named service when the IDs match.
  add(country.status, "US", "PlayStation Network (US)", "partial_outage");
  if (unavailableServices === services.length) notices.push({ level: "major_outage" });
  return notices;
}

function english(items: unknown): string {
  const rows = list(items).map(record);
  const match = rows.find((row) => row.locale === "en_US") || rows.find((row) => text(row.locale).startsWith("en_"));
  return text(match?.content);
}

function riotNotices(data: Record<string, unknown>, pageUrl: string): Notice[] {
  const product = new URL(pageUrl).searchParams.get("product");
  if (
    (data.id !== "NA" && data.id !== "NA1") ||
    (product === "valorant" && data.id !== "NA") ||
    (product === "leagueoflegends" && data.id !== "NA1")
  )
    throw new Error("Unexpected Riot region");
  const notices: Notice[] = [];
  for (const [kind, rows] of [
    ["incidents", data.incidents],
    ["maintenances", data.maintenances],
  ] as const) {
    for (const item of list(rows)) {
      const incident = record(item);
      if (incident.archive_at && Date.parse(text(incident.archive_at)) <= Date.now()) continue;
      let level: StatusLevel = "unknown";
      if (kind === "maintenances") {
        if (incident.maintenance_status === "scheduled" || incident.maintenance_status === "complete") continue;
        if (incident.maintenance_status === "in_progress") level = "under_maintenance";
      } else {
        if (incident.incident_severity === "critical") level = "major_outage";
        if (incident.incident_severity === "warning") level = "degraded_performance";
        if (incident.incident_severity === "info") level = "operational";
      }
      if (!incident.id) throw new Error("Missing Riot incident ID");
      const title = english(incident.titles) || "Riot service notice";
      const platforms = list(incident.platforms ?? [])
        .map(text)
        .filter(Boolean);
      const name = platforms.length ? `${title} (${platforms.join(", ")})` : title;
      const entry = notice(level, `riot-${data.id}-${incident.id}`, name, pageUrl, text(incident.created_at));
      if (entry.incident) {
        entry.incident.incident_updates = list(incident.updates ?? [])
          .map(record)
          .filter((update) => update.publish === true)
          .map((update) => ({ body: english(update.translations), created_at: text(update.created_at) }))
          .filter((update) => update.body && update.created_at)
          .sort((a, b) => Date.parse(b.created_at) - Date.parse(a.created_at));
      }
      notices.push(entry);
    }
  }
  return notices;
}

export function parseGameNetworkStatus(
  format: "xbox" | "playstation" | "riot",
  body: string,
  pageUrl: string
): NetworkStatus {
  try {
    if (format === "xbox") return summarize(xboxNotices(body, pageUrl));
    const data = record(JSON.parse(body));
    return summarize(format === "riot" ? riotNotices(data, pageUrl) : psnNotices(data, pageUrl));
  } catch {
    return { description: descriptions.unknown, incidents: [], status: "unknown" };
  }
}
