import type { IncidentInfo, ServiceStatus, StatusLevel } from "./ApiStatusService";

type Component = {
  name: string;
  status_code: number;
  containers?: Array<{ name: string; status_code: number }>;
};
type Event = {
  _id: string;
  name: string;
  datetime_open?: string;
  components_affected?: Array<{ name: string }>;
  containers_affected?: Array<{ name: string }>;
  messages?: Array<{ datetime: string; details: string; state: number; status: number }>;
};

// Status.io uses a separate state code for an event's lifecycle and a status code for its impact.
const statusCodes = new Map<number, { description: string; status: StatusLevel }>([
  [100, { description: "", status: "operational" }],
  [200, { description: "Maintenance in progress", status: "under_maintenance" }],
  [300, { description: "Degraded performance", status: "degraded_performance" }],
  [400, { description: "Partial service disruption", status: "partial_outage" }],
  [500, { description: "Service disruption", status: "major_outage" }],
  [600, { description: "Security event", status: "major_outage" }],
]);
const incidentStates: Record<number, string> = { 100: "investigating", 200: "identified", 300: "monitoring" };

function readStatus(code: number) {
  const value = statusCodes.get(code);
  if (!value) throw new Error("Unrecognized Status.io status code");
  return value;
}

export function parseStatusIoStatus(
  body: string,
  pageUrl: string
): Pick<ServiceStatus, "status" | "description" | "incidents"> {
  const { result } = JSON.parse(body) as {
    result: {
      status_overall: { status_code: number; updated?: string };
      status: Component[];
      incidents: Event[];
      maintenance: { active: Event[] };
    };
  };
  let code = result?.status_overall?.status_code;
  readStatus(code);
  if (!Array.isArray(result.status) || !Array.isArray(result.incidents) || !Array.isArray(result.maintenance?.active)) {
    throw new Error("Incomplete Status.io summary");
  }

  const affected: string[] = [];
  for (const component of result.status) {
    readStatus(component.status_code);
    code = Math.max(code, component.status_code);
    const locations: string[] = [];
    for (const container of component.containers ?? []) {
      readStatus(container.status_code);
      code = Math.max(code, container.status_code);
      if (container.status_code > 100) locations.push(container.name);
    }
    if (locations.length || component.status_code > 100) {
      affected.push(locations.length ? `${component.name} (${locations.join(", ")})` : component.name);
    }
  }

  const incidents: IncidentInfo[] = [];
  const eventScopes = new Set<string>();
  function addEvent(event: Event, maintenance: boolean) {
    if (!event._id || !event.name) throw new Error("Incomplete Status.io event");
    const messages = [...(event.messages ?? [])].sort((a, b) => Date.parse(b.datetime) - Date.parse(a.datetime));
    const latest = messages[0];
    if (maintenance ? latest?.state === 300 : latest?.state === 400) return;
    const eventCode = maintenance ? 200 : (latest?.status ?? result.status_overall.status_code);
    const impact = readStatus(eventCode).status;
    code = Math.max(code, eventCode);
    const components = event.components_affected?.map((component) => component.name).join(", ");
    const locations = event.containers_affected?.map((container) => container.name).join(", ");
    if (components || locations) eventScopes.add([components, locations].filter(Boolean).join(" / "));
    incidents.push({
      created_at: event.datetime_open,
      id: event._id,
      impact,
      incident_updates: messages.map((message) => ({ body: message.details, created_at: message.datetime })),
      name: event.name,
      shortlink: pageUrl,
      status: maintenance ? "in_progress" : (incidentStates[latest?.state] ?? "active"),
    });
  }
  for (const incident of result.incidents) addEvent(incident, false);
  // Providers can start early or extend maintenance. The active bucket is authoritative.
  for (const maintenance of result.maintenance.active) addEvent(maintenance, true);

  const { description, status } = readStatus(code);
  const scope = (affected.length ? affected : [...eventScopes]).join(", ");
  if (status !== "operational" && !incidents.length) {
    incidents.push({
      created_at: result.status_overall.updated,
      id: "statusio-summary",
      impact: status,
      name: scope || description,
      shortlink: pageUrl,
      status,
    });
  }
  return { description: description && scope ? `${description}: ${scope}` : description, incidents, status };
}
