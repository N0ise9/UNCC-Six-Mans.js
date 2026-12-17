// Only the selected recording crosses the relay. Each compressed part belongs to
// one leased host request so an expiring report cannot splice two games together.
async function load(guild, item, signal) {
  const timeout = AbortSignal.timeout(180_000);
  const stop = signal ? AbortSignal.any([signal, timeout]) : timeout;
  const chunks = [];
  let request, parts = 1, restarted = false;
  for (let part = 0; part < parts;) {
    const headers = { "X-Analytics-Guild":guild, "X-Walkthrough-Item":item, "X-Analytics-Part":String(part) };
    if (request) headers["X-Analytics-Request"] = request;
    const response = await fetch("/v2/analytics/walkthrough", { credentials:"same-origin", cache:"no-store",
      redirect:"error", headers, signal:stop });
    if (response.status === 202 || response.status === 429) {
      const seconds = Math.min(15,Math.max(1,Number(response.headers.get("Retry-After")) || 3));
      await new Promise((resolve,reject) => {
        stop.throwIfAborted();
        const cancel = () => { clearTimeout(timer); reject(stop.reason); };
        const timer = setTimeout(() => { stop.removeEventListener("abort",cancel); resolve(); }, seconds*1000);
        stop.addEventListener("abort",cancel,{once:true});
      });
      continue;
    }
    if (response.status === 409 && !restarted) {
      restarted = true; chunks.length = 0; request = undefined; part = 0; parts = 1;
      continue;
    }
    if (response.status === 401) throw new Error("Open a fresh analytics link from Discord or the companion.");
    if (response.status === 404) throw new Error("This recording is no longer available.");
    if (!response.ok) throw new Error("Norm could not load the walkthrough. Try again in a moment.");
    const page = await response.json();
    if (page.part !== part || !Number.isInteger(page.parts) || page.parts < 1 || page.parts > 48 ||
        typeof page.request !== "string" || (request && (request !== page.request || parts !== page.parts)) ||
        typeof page.data !== "string" || page.data.length > 512*1024) throw new Error("Incomplete walkthrough download.");
    parts = page.parts;
    request = page.request;
    chunks.push(Uint8Array.from(atob(page.data),char => char.charCodeAt(0)));
    part++;
  }
  const stream = new Blob(chunks).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Response(stream).json();
}

export async function loadWalkthroughPage(guild,cursor,signal,{day,teamSize,offset,playerId}={}) {
  const filter = day || teamSize || offset || playerId
    ? `?day=${day || ""}&size=${teamSize || ""}&offset=${offset || 0}&player=${playerId || ""}` : "";
  const page = await load(guild,"catalog/" + (cursor ?? "") + filter,signal);
  // Older bots treat an unknown query as an invalid cursor and return an empty
  // page. Don't tell the player they have no games when the host needs updating.
  if (filter && !Number.isInteger(page.total)) throw new Error("Update the Norm bot to search match history.");
  return page;
}
export const loadWalkthroughMatch = (guild,id,signal) => load(guild,"game/" + id,signal);
export const loadTrainingPatterns = (guild,size,source,signal,sample) =>
  load(guild,"training/"+size+"/"+source+(sample ? "/sample" : ""),signal);
