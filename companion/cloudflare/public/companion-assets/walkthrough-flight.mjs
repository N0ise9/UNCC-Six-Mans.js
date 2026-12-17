// The model clock starts at zero. Convert only the model, never future frames
// of the recording, to the absolute time used by both map renderers.
const point=p=>Array.isArray(p) && p.length===3 && p.every(v=>Number.isFinite(v) && Math.abs(v)<=10000);
const inRange=(t,end)=>Number.isFinite(t) && t>=0 && t<=end;
function track(rows) {
  return Array.isArray(rows) && rows.length>=2 && rows.length<=512 && rows.every((row,i)=>
    inRange(row?.t,3000) && point(row.p) && (!i || rows[i-1].t<row.t));
}

export const flightTime=ms=>"+"+Number((ms/1000).toFixed(2))+" s";
const arrivals=new Map([["you","You"],["teammate","Teammate"],["opponent","Opponent"],["contested","Contested"]]);
function landmarks(flight,end,contactAt) {
  const marks=[];
  const valid=row=>point(row?.p) && inRange(row.t,end);
  if (valid(flight.meet) && arrivals.has(flight.meet.who))
    marks.push({...flight.meet,label:arrivals.get(flight.meet.who),kind:"meet"});
  if (valid(flight.goal)) marks.push({...flight.goal,label:"Possible goal",kind:"goal"});
  if (Array.isArray(flight.bounces)) for (const bounce of flight.bounces) {
    if (marks.length>=3) break;
    if (!valid(bounce) || (contactAt!=null && Math.abs(bounce.t-contactAt)<100) ||
      marks.some(m=>Math.abs(bounce.t-m.t)<150)) continue;
    const surface=bounce.surface;
    const label=["ground","ceiling","back wall","side wall","corner","post","crossbar"].includes(surface)
      ? surface[0].toUpperCase()+surface.slice(1) : "Bounce";
    marks.push({...bounce,label,kind:"bounce"});
  }
  return marks.sort((a,b)=>a.t-b.t);
}

// The approach and ball paths may have different sample rates. Preserve the
// exact contact point and stop drawing a car when its projection runs out.
function at(rows,t) {
  const i=rows.findIndex(row=>row.t>=t);
  if (i<0) return null;
  const b=rows[i];
  if (b.t===t) return b.p;
  if (!i) return null;
  const a=rows[i-1],fraction=(t-a.t)/(b.t-a.t);
  return a.p.map((v,j)=>v+(b.p[j]-v)*fraction);
}
// Report what changes along this branch only. Distances are net changes
// from contact, even if the ball hits the wall and comes back.
function playOutcome(data,ball,side,contactAt) {
  const end=ball.at(-1),time=flightTime(end.t);
  const sign=side===0 ? 1 : side===1 ? -1 : 0;
  const metres=n=>Number((Math.abs(n)/100).toFixed(1))+" m";
  if (contactAt==null) {
    const car=at(data.car,end.t);
    const depth=car && sign*(end.p[1]-car[1]);
    if (car && Math.abs(end.p[0]-car[0])>Math.abs(depth)) {
      const gap=Math.hypot(...car.map((v,i)=>v-end.p[i]));
      return "At "+time+" you could be "+metres(gap)+" from the ball.";
    }
    return depth>100 ? "You could be "+metres(depth)+" behind the ball at "+time+"."
      : "Follow the suggested route until "+time+".";
  }
  if (data.goal && data.goal.t>contactAt && data.goal.t<=end.t)
    return "This touch could send the ball across the goal line at "+flightTime(data.goal.t)+".";
  const hit=at(ball,contactAt),forward=sign*(end.p[1]-hit[1]),across=Math.abs(end.p[0]-hit[0]);
  if (forward>100 && forward>=across)
    return "The touch could move the ball "+metres(forward)+" upfield by "+time+".";
  if (across>100) return "The ball could move "+metres(across)+" sideways by "+time+".";
  return "Possible touch at "+flightTime(contactAt)+".";
}
export function forecastOptions(note,side) {
  const flight=note?.forecast,start=note?.t;
  if (!Number.isFinite(start) || !track(flight?.path) || flight.path[0].t!==0) return [];
  const build=(data,ball,car,label,contactAt)=>{
    const end=ball.at(-1).t;
    const launch=contactAt!=null && inRange(data.launchAt,contactAt) && data.launchAt<contactAt;
    const times=new Set([...ball,...car].map(row=>row.t).filter(t=>t<=end));
    if (contactAt!=null) times.add(contactAt);
    if (launch) times.add(data.launchAt);
    const path=[...times].sort((a,b)=>a-b).map(t=>({t:start+t,ball:at(ball,t),car:at(car,t)}));
    const untouched=data===flight;
    const marks=landmarks(contactAt==null ? flight : data,end,contactAt);
    if (launch) marks.unshift({t:data.launchAt,p:at(car,data.launchAt),kind:"launch",label:"Jump"});
    const outcome=untouched ? "Where the ball could go without another touch." : playOutcome(data,ball,side,contactAt);
    const cue=untouched ? flight.cue : contactAt!=null ? data.cue ?? flight.cue : outcome;
    return {label,path,outcome,contactAt:contactAt==null ? undefined : start+contactAt,
      flight:{marks,end,untouched,estimated:flight.source==="estimated",cue}};
  };
  const options=[build(flight,flight.path,[],"Untouched ball")];
  const play=flight.play;
  if (play && track(play.path) && track(play.car) && play.car[0].t===0 && play.label) {
    const {contactAt}=play;
    if (contactAt!=null && !inRange(contactAt,Math.min(play.path.at(-1).t,play.car.at(-1).t))) return options;
    const first=play.path[0].t;
    if (first!==0 && (first!==contactAt || first>flight.path.at(-1).t)) return options;
    const path=first ? [...flight.path.filter(row=>row.t<first),...play.path] : play.path;
    options.unshift(build(play,path,play.car,play.label,contactAt));
  }
  return options;
}
