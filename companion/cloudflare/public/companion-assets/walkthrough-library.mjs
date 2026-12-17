const $=id=>document.getElementById("walk-"+id);
const pageSize=40;
const eastern=new Intl.DateTimeFormat("en-US",{timeZone:"America/New_York",weekday:"short",month:"short",day:"numeric",year:"numeric"});
const time=new Intl.DateTimeFormat("en-US",{timeZone:"America/New_York",hour:"numeric",minute:"2-digit",second:"2-digit",timeZoneName:"short"});
export const dayLabel=stamp=>eastern.format(new Date(stamp));
export const sourceLabel=key=>({both:"Live + replay",replay:"Replay",live:"Live",series:"Series"}[key] ?? key);

// Keep the open replay and its playhead untouched until a result is chosen.
export function matchFinder({loadPage,select,pause,matchClock,format}) {
  const dialog=$("library"),status=$("results-status"),list=$("results"),controls=$("page-controls");
  let job,query={},server,initial;
  function stop() {job?.abort();job=null;}
  function close() {stop();dialog.close();}
  function setForm({day="",teamSize="",playerId=""}) {
    $("day").value=day;$("size").value=String(teamSize || "");$("player").value=playerId;
  }
  function render(page,filters) {
    const {matches,total}=page;
    const offset=filters.offset || 0;
    query=filters;
    list.replaceChildren();
    status.textContent=matches.length ? (offset+1)+"–"+(offset+matches.length)+" of "+total.toLocaleString()+" matches" :
      total ? "This page is empty. Try an earlier page." : "No matches found. Change a filter or reset the search.";
    const last=Math.max(1,Math.ceil(total/pageSize));
    controls.hidden=last===1;
    $("page").max=String(last);$("page").value=String(Math.min(last,offset/pageSize+1));
    $("total").textContent="of "+last.toLocaleString();
    $("newer").disabled=!offset;$("older").disabled=offset+matches.length>=total;
    let previous;
    for (const match of matches) {
      const day=dayLabel(match.startedAt);
      if (day!==previous) {
        const heading=document.createElement("h3");heading.textContent=day;
        list.append(heading);previous=day;
      }
      const row=document.createElement("button");row.type="button";
      if (match.id===$("match").value) row.setAttribute("aria-current","true");
      for (const value of [format(match.teamSize).label,time.format(new Date(match.startedAt)),match.recorder,
        sourceLabel(match.source),match.durationMs>0 ? matchClock(match.durationMs) : "—"]) {
        const cell=document.createElement("span");cell.textContent=value;row.append(cell);
      }
      row.addEventListener("click",()=>{close();select(page,filters,match.id);});
      list.append(row);
    }
    list.scrollTop=0;
  }
  async function search(filters) {
    stop();
    const req=new AbortController();job=req;
    list.replaceChildren();controls.hidden=true;status.textContent="Finding matches…";
    try {
      const page=await loadPage(server,null,req.signal,filters);
      if (!req.signal.aborted) render(page,filters);
    } catch(error) {
      if (!req.signal.aborted) status.textContent=error.message.includes("fresh analytics link") ?
        "Your session ended. Open a new analytics link." : "Search unavailable. Try again when Norm is online.";
    } finally {if (job===req) job=null;}
  }
  for (let n=1;n<=8;n++) $("size").add(new Option(format(n).label,n));
  $("find").addEventListener("click",()=>{
    if (!initial) return;
    pause();setForm(initial.filters);render(initial.page,initial.filters);
    dialog.showModal();
  });
  $("close").addEventListener("click",close);
  dialog.addEventListener("cancel",stop);
  $("search").addEventListener("submit",event=>{
    event.preventDefault();
    search({day:$("day").value,teamSize:Number($("size").value),playerId:$("player").value});
  });
  $("reset").addEventListener("click",()=>{setForm({});search({});});
  function go(offset) {setForm(query);search({...query,offset});}
  controls.addEventListener("submit",event=>{
    event.preventDefault();go((Number($("page").value)-1)*pageSize);
  });
  $("newer").addEventListener("click",()=>go(query.offset-pageSize));
  $("older").addEventListener("click",()=>go((query.offset||0)+pageSize));
  return {
    close,
    setup(guild,players) {
      close();server=guild;initial=null;$("find").disabled=true;
      $("player").replaceChildren(new Option("All players",""),...players.map(p=>new Option(p.label,p.id)));
    },
    show(page,filters) {
      const modern=Number.isSafeInteger(page.total);
      initial=modern ? {page,filters} : null;
      $("find").disabled=!modern;$("find").hidden=!modern;
      const name=[...$("player").options].find(o=>o.value && o.value===filters.playerId)?.text;
      $("range").textContent=[name,filters.day,filters.teamSize ? format(filters.teamSize).label : "",
        modern ? page.total.toLocaleString()+(page.total===1 ? " match" : " matches") : "Server recordings",
        "Eastern time"].filter(Boolean).join(" · ");
    },
  };
}
