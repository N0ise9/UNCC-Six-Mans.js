const columns = 12, rows = 15;
const fieldSize = columns * rows;
const zones = ["Defensive third", "Middle third", "Attacking third"];
const lanes = ["left lane", "central lane", "right lane"];
const layers = {
  occupancy: { title: "Time spent", unit: "observed second", metric: "active car second", description: "Where the player spent time, sampled once per active second." },
  touches: { title: "Ball contacts", unit: "contact", metric: "recorded ball contact", description: "Where the player made contact with the ball." },
  pickups: { title: "Boost pickups", unit: "pickup", metric: "recorded boost pickup", description: "Where the player collected boost." },
};
const $ = id => document.getElementById(id);
const format = value => value.toLocaleString(undefined, {maximumFractionDigits: 1});
const percent = (n,total) => total ? format(n * 100 / total) + "%" : "—";
const plural = (n, noun) => format(n) + " " + noun + (n === 1 ? "" : "s");
const elapsed = ms => {
  const s = Math.round(ms / 1000);
  return Math.floor(s / 60) + ":" + String(s % 60).padStart(2,"0");
};
const dateTime = iso => new Date(iso).toLocaleString(undefined,{timeZone:"UTC",month:"short",day:"numeric",year:"numeric",hour:"numeric",minute:"2-digit",second:"2-digit"}) + " UTC";

export function fieldGrid(styles, layer) {
  const cells = Array(fieldSize).fill(0), thirds = [0,0,0];
  let total = 0, known = 0, peak = 0;
  for (const style of styles) {
    const denominator = layer === "occupancy" ? style?.observedSeconds :
      style?.events?.[layer === "touches" ? "BallHit" : "BoostPickup"];
    if (Number.isFinite(denominator) && denominator >= 0) known += denominator;
    const field = style?.field;
    if (field?.columns !== columns || field.rows !== rows || !Array.isArray(field[layer])) continue;
    for (const bin of field[layer]) {
      if (!Array.isArray(bin)) continue;
      const [id,count] = bin;
      if (!Number.isInteger(id) || id < 0 || id >= fieldSize || !Number.isSafeInteger(count) || count <= 0) continue;
      cells[id] += count;
      thirds[Math.floor(id / (fieldSize / 3))] += count;
      total += count;
      if (cells[id] > cells[peak]) peak = id;
    }
  }
  return {cells, thirds, total, known, peak};
}

export function cellName(id) {
  const row = Math.floor(id / columns), column = id % columns;
  return zones[Math.floor(row / (rows / 3))] + " · " + lanes[Math.floor(column / (columns / 3))];
}
const columnName = column => String.fromCharCode(65+column);
const cellReference = id => columnName(id%columns)+(Math.floor(id/columns)+1);
export function cellAt(x,y) {
  const bounded = (value,max) => Math.max(0, Math.min(max - 1, Math.floor(value*max)));
  return bounded(y,rows)*columns + bounded(x,columns);
}

export function fieldRoutes(style) {
  return (style?.field?.routes ?? []).filter(route =>
    Number.isFinite(Date.parse(route?.at)) && Array.isArray(route.points) && route.points.length >= 2 &&
    route.points.every((point,i) => Array.isArray(point) && point.length === 3 && Number.isFinite(point[0]) &&
      point[0] >= 0 && (i === 0 || point[0] > route.points[i-1][0]) &&
      point.slice(1).every(v => Number.isFinite(v) && v >= 0 && v <= 1)));
}

export function defaultLayer(styles) {
  for (const key of Object.keys(layers)) if (fieldGrid(styles,key).total) return key;
  return "occupancy";
}
const element = (tag,text,css) => {
  const el=document.createElement(tag);
  if (text !== undefined) el.textContent=text;
  if (css) el.className=css;
  return el;
};

function shareBars(name,series) {
  const metric=element("div",undefined,"zone-metric");
  metric.append(element("h4",name));
  for (const [value,total,title,css] of series) {
    const line=element("div",undefined,css), label=percent(value,total);
    const bar=element("progress");
    bar.max=100;bar.value=total ? 100*value/total : 0;
    bar.setAttribute("aria-label",title+" · "+name);bar.setAttribute("aria-valuetext",total ? label : "No reported samples");
    line.append(bar,element("span",label));metric.append(line);
  }
  return metric;
}

export function boostBands(styles) {
  const counts=[0,0,0,0];
  for (const style of styles) {
    if (!Array.isArray(style?.boostBands) || style.boostBands.length !== counts.length ||
      !style.boostBands.every(n=>Number.isSafeInteger(n) && n>=0)) continue;
    style.boostBands.forEach((n,i)=>{counts[i]+=n;});
  }
  return {counts,total:counts.reduce((a,b)=>a+b,0)};
}

export function boostBandChart({player,peers,peerLabel,period}) {
  const own=boostBands([player.styles?.[period]]), peer=boostBands(peers.map(p=>p.styles?.[period]));
  const caption=$("boost-bands-caption"),legend=$("boost-bands-legend"),chart=$("boost-bands");
  if (!own.total && !peer.total) {
    caption.textContent="Boost-level bands are unavailable for this comparison in the selected period.";
    legend.replaceChildren();chart.replaceChildren();return;
  }
  caption.textContent="Share of seconds with a recorded boost-level band. "+player.name+" has "+plural(own.total,"second")+", compared with "+
    plural(peer.total,"second")+" for "+peerLabel+".";
  legend.replaceChildren(element("span",player.name),element("span",peerLabel));
  chart.replaceChildren(...["0–24 boost","25–49 boost","50–74 boost","75–100 boost"].map((name,i)=>
    shareBars(name,[[own.counts[i],own.total,player.name,"zone-line"],[peer.counts[i],peer.total,peerLabel,"zone-line peer"]])));
}

export function fieldView() {
  const canvas = $("field-pitch");
  let model, activeCell=0, chosenLayer=null, selectedRoute=0, pointIndex=0, oldSelection="", geometry;

  function draw() {
    if (!model || $("field").hidden || $("pitch-figure").hidden) return;
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!width || !height) return;
    const dpr = Math.min(window.devicePixelRatio || 1,2);
    canvas.width = Math.round(width*dpr); canvas.height = Math.round(height*dpr);
    const ctx=canvas.getContext("2d");
    if (!ctx) return;
    ctx.scale(dpr,dpr);
    const x = 8, y = 12, w = width - 2*x, h = height - 2*y;
    geometry={x,y,w,h};
    const sx = val=>x+val*w, sy=val=>y+(1-val)*h;
    const line=(x1,y1,x2,y2)=>{ctx.beginPath();ctx.moveTo(x1,y1);ctx.lineTo(x2,y2);ctx.stroke();};
    const outline=()=>{ctx.beginPath();ctx.roundRect(x,y,w,h,w*.115);};
    ctx.save(); outline();ctx.clip();
    ctx.fillStyle="#1b2923";ctx.fillRect(x,y,w,h);
    for (let row=0;row<rows;row+=2) {
      ctx.fillStyle="#1e2d26";ctx.fillRect(x,sy((row+1)/rows),w,h/rows);
    }
    if (model.layer !== "routes") {
      const peak = model.own.cells[model.own.peak];
      model.own.cells.forEach((count,id) => {
        if (!count) return;
        const t = Math.sqrt(count / peak);
        const stops=[[28,42,38],[35,116,102],[142,195,77],[248,230,106]];
        const f=t*(stops.length-1), lo=Math.min(stops.length-2,Math.floor(f)), mix=f-lo;
        const rgb=stops[lo].map((ch,i)=>Math.round(ch*(1-mix)+stops[lo+1][i]*mix));
        ctx.fillStyle="rgb("+rgb.join(",")+")";
        ctx.fillRect(sx(id%columns/columns),sy((Math.floor(id/columns)+1)/rows),w/columns+.35,h/rows+.35);
      });
    }
    ctx.strokeStyle="rgba(223,238,208,.43)";ctx.lineWidth=1;
    line(x,sy(.5),x+w,sy(.5));ctx.beginPath();ctx.arc(sx(.5),sy(.5),w*.095,0,Math.PI*2);ctx.stroke();
    ctx.fillStyle="rgba(223,238,208,.7)";ctx.beginPath();ctx.arc(sx(.5),sy(.5),2,0,Math.PI*2);ctx.fill();
    ctx.setLineDash([3,5]);ctx.strokeStyle="rgba(223,238,208,.27)";
    line(x,sy(1/3),x+w,sy(1/3));line(x,sy(2/3),x+w,sy(2/3));ctx.setLineDash([]);
    if (model.layer === "routes") {
      const pts=model.routes[selectedRoute].points;
      const path=(last,color,size)=>{
        ctx.beginPath();ctx.strokeStyle=color;ctx.lineWidth=size;ctx.lineJoin="round";ctx.lineCap="round";
        for (let i=0;i<=last;i++){const [,px,py]=pts[i];if (!i) ctx.moveTo(sx(px),sy(py));else ctx.lineTo(sx(px),sy(py));}ctx.stroke();
      };
      path(pts.length-1,"#91aaa1",2);
      path(pointIndex,"#ccf76e",3);
      const marker=(index,fill,r)=>{const [,px,py]=pts[index];ctx.beginPath();ctx.arc(sx(px),sy(py),r,0,Math.PI*2);
        ctx.fillStyle=fill;ctx.fill();ctx.strokeStyle="#0c1a12";ctx.lineWidth=2;ctx.stroke();};
      marker(0,"#8bcad2",4);marker(pointIndex,"#ecffa9",5.5);
    } else {
      const left=sx(activeCell%columns/columns), top=sy((Math.floor(activeCell/columns)+1)/rows);
      ctx.lineWidth=3;ctx.strokeStyle="#17221a";ctx.strokeRect(left+1,top+1,w/columns-2,h/rows-2);
      ctx.lineWidth=1.5;ctx.strokeStyle="#fff";ctx.strokeRect(left+1,top+1,w/columns-2,h/rows-2);
    }
    ctx.restore();
    outline();ctx.strokeStyle="#adc3b2";ctx.lineWidth=1.5;ctx.stroke();
    ctx.strokeStyle="#88c8d1";ctx.lineWidth=2;ctx.strokeRect(sx(.39),sy(0),w*.22,7);
    ctx.strokeStyle="#d7be93";ctx.strokeRect(sx(.39),sy(1)-7,w*.22,7);
  }

  function updateInspection() {
    if (model.layer === "routes") {
      const route=model.routes[selectedRoute], [ms,x,y]=route.points[pointIndex];
      $("field-elapsed").textContent=elapsed(ms)+" / "+elapsed(route.points.at(-1)[0]);
      $("field-step").setAttribute("aria-valuetext",elapsed(ms)+" elapsed, "+cellName(cellAt(x,y)));
      $("field-inspect").textContent=elapsed(ms)+" · "+cellName(cellAt(x,y));
    } else {
      const own=model.own.cells[activeCell], peer=model.peer.cells[activeCell], unit=layers[model.layer].unit;
      $("field-inspect").textContent=cellReference(activeCell)+" · "+cellName(activeCell)+" · "+plural(own,unit)+" ("+percent(own,model.own.total)+")"+
        (model.peer.total ? " · "+model.peerLabel+" "+percent(peer,model.peer.total) : "");
    }
    draw();
  }

  function updateRoute() {
    const route=model.routes[selectedRoute];
    const step=$("field-step");
    pointIndex=route.points.length-1;step.max=String(pointIndex);step.value=String(pointIndex);
    const source=route.source==="replay" ? "Replay" : "Live telemetry";
    $("route-detail").textContent=source+" · "+plural(route.points.length,"observed position") + ". The blue dot marks the start. Move the slider to follow the car.";
    updateInspection();
  }

  function cellTable() {
    if (!model || model.layer==="routes" || !$("field-values").open) return;
    $("field-table-caption").textContent=layers[model.layer].title+" by field cell. Row 1 is nearest the own goal.";
    const header=element("tr");
    for (const title of ["Row",...Array.from({length:columns},(_,i)=>columnName(i))]) {
      const th=element("th",title);th.scope="col";header.append(th);
    }
    $("field-table-head").replaceChildren(header);
    const body=[];
    for (let row=rows-1; row>=0; row--) {
      const tr=element("tr"),th=element("th",String(row+1));th.scope="row";tr.append(th);
      for (let x=0; x<columns; x++) tr.append(element("td",format(model.own.cells[row*columns+x])));
      body.push(tr);
    }
    $("field-table-body").replaceChildren(...body);
  }

  function thirdChart() {
    const {own,peer,player,peerLabel,layer}=model;
    $("zone-caption").textContent="Share of mapped " + layers[layer === "routes" ? "occupancy" : layer].unit +
      "s in each third, pooled over the selected period.";
    const legend=$("zone-legend");
    legend.replaceChildren(element("span",player.name),element("span",peerLabel));
    $("zone-bars").replaceChildren(...zones.map((name,i)=>
      shareBars(name,[[own.thirds[i],own.total,player.name,"zone-line"],[peer.thirds[i],peer.total,peerLabel,"zone-line peer"]])));
  }

  function render(state) {
    const {player,peers,peerLabel,period}=state, style=player.styles?.[period];
    const layer=chosenLayer ?? defaultLayer([style]);
    const key=layer==="routes" ? "occupancy" : layer;
    const own=fieldGrid([style],key), peer=fieldGrid(peers.map(p=>p.styles?.[period]),key),routes=fieldRoutes(style);
    const signature=JSON.stringify([player.id,period,layer]);
    const changed=signature!==oldSelection;
    oldSelection=signature;
    model={...state,own,peer,routes,layer};
    if (changed || activeCell>=fieldSize) activeCell=own.peak;
    if (changed || selectedRoute>=routes.length) selectedRoute=0;
    $("field-layer").value=layer;
    $("field-description").textContent=layer==="routes" ? "Follow one continuous stretch of recorded car positions. Both teams attack toward the top." :
      layers[layer].description+" Both teams attack toward the top.";
    const hasData=layer==="routes" ? routes.length>0 : own.total>0;
    $("pitch-figure").hidden=!hasData;$("field-empty").hidden=hasData;
    $("route-controls").hidden=layer!=="routes" || !routes.length;
    $("field-scale").hidden=layer==="routes";
    $("field-help").hidden=layer==="routes";
    const coverage=key==="occupancy" ? plural(own.total,"mapped second")+"."+
      (own.known ? " Live positions cover "+plural(style?.field?.liveSeconds ?? 0,"second")+" out of "+
        plural(own.known,"active car second")+" observed live." : "")+
      (style?.field?.replaySeconds ? " Saved replays contribute "+plural(style.field.replaySeconds,"mapped second")+"." : "") :
      plural(own.total,layers[key].unit)+" mapped"+(own.known>=own.total ? " out of "+plural(own.known,layers[key].metric) : "")+".";
    const overlap=key==="occupancy" && style?.field?.liveSeconds>0 && style?.field?.replaySeconds>0 ?
      " If a replay overlaps a live recording, both recordings can contribute a sample for that second." : "";
    $("field-coverage").textContent=coverage+overlap+" The map needs a usable location, team side and a supported arena.";
    $("field-values").hidden=layer==="routes";
    thirdChart();
    const noun=layer==="occupancy" ? "car positions" : layer==="routes" ? "continuous rotation paths" : layers[layer].unit+" locations";
    if (!hasData) {
      const empty=$("field-empty");empty.querySelector("h3").textContent="No mapped "+noun;
      $("field-empty-detail").textContent=layer==="routes" || layer==="occupancy" ?
        "This view needs car positions from the live feed or an imported replay. Try Ball contacts or Boost pickups to explore recorded event locations." :
        "There are no usable "+noun+" for this player in the selected period. Try another map layer or time range.";
      return;
    }
    if (layer==="routes") {
      const select=$("field-route");select.replaceChildren(...routes.map((r,i)=>
        new Option(dateTime(r.at)+" · "+(r.source==="replay" ? "Replay" : "Live"),i)));
      select.value=String(selectedRoute);canvas.tabIndex=-1;canvas.setAttribute("aria-label","Recorded car path, own goal at the bottom");
      updateRoute();
    } else {
      cellTable();
      canvas.tabIndex=0;canvas.setAttribute("aria-label",layers[layer].title+" heatmap. Own goal at bottom. Tap or use arrow keys to inspect cells.");
      $("field-max").textContent=plural(own.cells[own.peak],layers[layer].unit)+" per cell";
      updateInspection();
    }
  }

  canvas.addEventListener("pointerdown",event=>{
    if (!model || model.layer==="routes" || !geometry) return;
    const rect=canvas.getBoundingClientRect(), {x,y,w,h}=geometry;
    const px=(event.clientX-rect.left-x)/w, py=1-(event.clientY-rect.top-y)/h;
    if (px<0 || px>1 || py<0 || py>1) return;
    activeCell=cellAt(px,py);updateInspection();
  });
  canvas.addEventListener("keydown",event=>{
    if (!model || model.layer==="routes") return;
    const row=Math.floor(activeCell/columns),col=activeCell%columns;
    switch(event.key) {
      case "ArrowUp": activeCell=Math.min(rows-1,row+1)*columns+col;break;
      case "ArrowDown": activeCell=Math.max(0,row-1)*columns+col;break;
      case "ArrowRight": activeCell=row*columns+Math.min(columns-1,col+1);break;
      case "ArrowLeft": activeCell=row*columns+Math.max(0,col-1);break;
      case "Home": activeCell=0;break;
      case "End": activeCell=fieldSize-1;break;
      default:return;
    }
    event.preventDefault();updateInspection();
  });
  $("field-route").addEventListener("change",()=>{selectedRoute=Number($("field-route").value);updateRoute();});
  $("field-step").addEventListener("input",()=>{pointIndex=Number($("field-step").value);updateInspection();});
  $("field-layer").addEventListener("change",()=>{chosenLayer=$("field-layer").value;render(model);});
  $("field-values").addEventListener("toggle",cellTable);
  new ResizeObserver(draw).observe(canvas);
  return render;
}
