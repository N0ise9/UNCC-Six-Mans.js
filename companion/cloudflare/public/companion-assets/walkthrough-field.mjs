import {flightTime} from "./walkthrough-flight.mjs";

// Standard Soccar geometry in Unreal units. https://wiki.rlbot.org/v5/botmaking/useful-game-values/
const halfWidth = 4096, halfLength = 5120, corner = 1152, ceiling = 2044;
const goalHalfWidth = 892.755, goalHeight = 642.775, goalDepth = 880;
const blue = "#74c9ff", orange = "#ffaf72", neutral = "#c3c9c6", ballColor = "#fff1cb", model = "#c8f363";
const modelBall = "#d7aeff", ink = "#0b1813";
const clamp = (value, low, high) => Math.max(low, Math.min(high, value));
const valid = p => Array.isArray(p) && Number.isFinite(p[0]) && Number.isFinite(p[1]);
const polygon = [
  [-halfWidth,-halfLength+corner],[-halfWidth+corner,-halfLength],[halfWidth-corner,-halfLength],
  [halfWidth,-halfLength+corner],[halfWidth,halfLength-corner],[halfWidth-corner,halfLength],[-halfWidth+corner,halfLength],[-halfWidth,halfLength-corner],
];
const arena = polygon.flatMap(([x,y])=>[[x,y,0],[x,y,ceiling]]);
for (const x of [-goalHalfWidth,goalHalfWidth]) for (const y of [-1,1]) {
  const back=y*(halfLength+goalDepth);
  arena.push([x,back,0],[x,back,goalHeight]);
}
const circle = Array.from({length:49},(_,i) => [Math.cos(i*Math.PI/24)*910,Math.sin(i*Math.PI/24)*910]);
const teamColor = team => team === 0 ? blue : team === 1 ? orange : neutral;

// Use the last sample only at its timestamp or briefly between packets. Never bridge a
// recording gap, kickoff reset or destroyed car by drawing it across the pitch.
function upperBound(rows, time) {
  let low=0, high=rows.length;
  while (low < high) {
    const middle = (low + high) >>> 1;
    if (rows[middle].t <= time) low=middle+1;
    else high=middle;
  }
  return low;
}
function adjacent(rows,time) {
  const i=upperBound(rows,time);
  return [rows[i-1],rows[i]];
}
function mixPosition(a,b,fraction,ms,speed) {
  if (!valid(a)) return null;
  if (!valid(b) || Math.hypot(b[0]-a[0],b[1]-a[1]) > speed*ms/1000+170)
    return fraction*ms <= 220 ? a : null;
  return [a[0]+(b[0]-a[0])*fraction,a[1]+(b[1]-a[1])*fraction,
    Number.isFinite(a[2]) && Number.isFinite(b[2]) ? a[2]+(b[2]-a[2])*fraction : null];
}
export function observedFrame(frames,time,players,sampleMs=1000) {
  const [a,b]=adjacent(frames,time);
  if (!a) return null;
  if (time===a.t) return a;
  if (!b || b.cut || b.t-a.t > Math.max(1600,sampleMs*1.1)) return time-a.t <= 220 ? a : null;
  const ms=b.t-a.t, fraction=(time-a.t)/ms;
  const following=new Map(b.cars.map(car=>[car.id,car]));
  const cars=[];
  for (const car of a.cars) {
    const p=players?.get(car.id)?.tracked===false ? car.p : mixPosition(car.p,following.get(car.id)?.p,fraction,ms,3300);
    if (p) cars.push({id:car.id,p});
  }
  return {cars,ball:mixPosition(a.ball,b.ball,fraction,ms,7000)};
}
function projectedFrame(path,time) {
  const [a,b]=adjacent(path,time);
  if (!a || time>path.at(-1).t) return null;
  if (!b || a.t===time) return a;
  const ms=b.t-a.t, f=(time-a.t)/ms;
  return {car:valid(b.car) ? mixPosition(a.car,b.car,f,ms,Infinity) : null,
    ball:mixPosition(a.ball,b.ball,f,ms,Infinity)};
}

// The solid trails end at the playhead, even when the projected route extends
// beyond it. Inspect only the two most recent seconds of the sorted timeline.
const breakEvent=/goal|kickoff|demo|countdown|pause|respawn|round start|play resumed/i;
function recordedTrails(game,frame,time,id) {
  const frames=game.frames,events=game.events ?? [];
  const car=frame?.cars.find(c=>c.id===id)?.p;
  if (!frames?.length || !valid(car) || frame.cut || (frame.t!=null && frame.t!==time)) return [];
  const last=upperBound(frames,time);
  if (!last) return [];
  const maxGap=Math.min(1100,(game.sampleMs ?? 1000)*1.5);
  const a=frames[last-1],b=a.t===time ? a : frames[last];
  if (!b || a.cut || b.cut || b.t-a.t>maxGap) return [];
  let start=time-2000;
  for (let i=upperBound(events,b.t)-1;i>=0 && events[i].t>start;i--) {
    if (breakEvent.test(events[i].label)) {start=events[i].t;break;}
  }
  const cars=[car],balls=valid(frame.ball) ? [frame.ball] : [];
  const travel=(p,q)=>Math.hypot(p[0]-q[0],p[1]-q[1],
    Number.isFinite(p[2]) && Number.isFinite(q[2]) ? p[2]-q[2] : 0);
  let t=time;
  for (let i=last-1;i>=0;i--) {
    const row=frames[i],ms=t-row.t;
    if (!ms) continue;
    const p=row.cars.find(c=>c.id===id)?.p;
    if (row.t<start || row.cut || ms>maxGap || !valid(p) || travel(p,cars.at(-1))>2.65*ms+270) break;
    if (balls.length===cars.length && valid(row.ball) && travel(row.ball,balls.at(-1))<=6.2*ms+350) balls.push(row.ball);
    cars.push(p);
    t=row.t;
  }
  return [cars.reverse(),balls.reverse()];
}
const defaultYaw=-.46;
export const defaultCamera = () => ({yaw:defaultYaw, tilt:.72, zoom:1, dx:0, dy:0});
export function rotateCamera(camera,x,y) {
  camera.yaw+=x*.008;
  camera.tilt=clamp(camera.tilt+y*.008,.18,1.45);
}
export function panCamera(camera,x,y) {
  camera.dx=clamp(camera.dx+x,-.65,.65);
  camera.dy=clamp(camera.dy+y,-.65,.65);
}
export function zoomCamera(camera,factor) { camera.zoom=clamp(camera.zoom*factor,.55,camera.center ? 5 : 2.5); }

function projector(w,h,camera) {
  if (!camera) {
    // In the enlarged portrait view, put the goals above and below the
    // players so the whole length of the phone can be used for the play.
    const tall=h>w;
    const scale=Math.min((Math.max(w,h)-20)/(2*(halfLength+goalDepth)),(Math.min(w,h)-20)/(2*halfWidth));
    return tall ? ([x,y])=>[w/2+x*scale,h/2-y*scale,0] : ([x,y])=>[w/2+y*scale,h/2+x*scale,0];
  }
  // Face upfield on a tall phone screen. A zoomed preview keeps its chosen
  // camera angle so a projected touch stays framed when switching views.
  const yaw=h>w && !camera.center ? camera.yaw-defaultYaw-Math.PI/2 : camera.yaw;
  const cos=Math.cos(yaw),sin=Math.sin(yaw);
  const pitch=Math.sin(camera.tilt),height=Math.cos(camera.tilt);
  function project([x,y,z]) {
    z=Number.isFinite(z) ? z : 0;
    if (camera.center) {x-=camera.center[0];y-=camera.center[1];z-=camera.center[2];}
    const horizontal=y*cos-x*sin, ground=x*cos+y*sin;
    const depth=ground*height+z*pitch, perspective=22500/(22500-depth);
    return [horizontal*perspective,(ground*pitch-z*height)*perspective,depth];
  }
  // Fill the available space without clipping an aerial or either goal.
  // Fixed arena bounds keep the scale stable as players move.
  let cx=0,cy=0,fit=Math.min(w/14000,h/11000);
  if (!camera.center) {
    let x0=Infinity,x1=-Infinity,y0=Infinity,y1=-Infinity;
    for (const vertex of arena) {
      const [x,y]=project(vertex);
      x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y);
    }
    cx=(x0+x1)/2;cy=(y0+y1)/2;
    fit=Math.min((w-20)/(x1-x0),(h-20)/(y1-y0));
  }
  const scale=fit*camera.zoom;
  return p=>{
    const [x,y,depth]=project(p);
    return [w*(.5+camera.dx)+(x-cx)*scale,h*(.5+camera.dy)+(y-cy)*scale,depth];
  };
}

// Fit once per explicit preview, leaving the overhead map as a full-pitch
// reference. Subsequent orbit and zoom gestures stay centered on this play.
export function frameCamera(preview,frame) {
  const camera=defaultCamera(),option=preview?.option;
  if (!option) return camera;
  const points=(option.path ?? []).flatMap(s=>[s.car,s.ball]).filter(valid);
  if ((!points.length || option.flight) && frame) {
    const car=frame.cars.find(c=>c.id===preview.point?.playerId);
    if (valid(car?.p)) points.push(car.p);
    if (valid(frame.ball)) points.push(frame.ball);
  }
  if (valid(option.target?.p)) points.push(option.target.p);
  if (!points.length) return camera;
  camera.center=[0,1,2].map(axis=>{
    const values=points.map(p=>Number.isFinite(p[axis]) ? p[axis] : 0);
    return (Math.min(...values)+Math.max(...values))/2;
  });
  const aspect=1.53,project=projector(aspect,1,camera);
  let extent=0;
  for (const point of points) {
    const [x,y]=project(point);
    extent=Math.max(extent,Math.abs(x/aspect-.5),Math.abs(y-.5));
  }
  camera.zoom=clamp(.34/Math.max(.01,extent),1,option.flight || option.contactAt!=null ? 5 : 2.5);
  return camera;
}

export function paintField(canvas,camera,game,players,frame,time,preview,focusId=preview?.point?.playerId) {
  const w=canvas.clientWidth,h=canvas.clientHeight;
  if (!w || !h) return;
  const pixel=Math.min(2,globalThis.devicePixelRatio || 1);
  if (canvas.width!==Math.round(w*pixel) || canvas.height!==Math.round(h*pixel)) {
    canvas.width=Math.round(w*pixel); canvas.height=Math.round(h*pixel);
  }
  const ctx=canvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(pixel,0,0,pixel,0,0);
  ctx.clearRect(0,0,w,h);
  const project=projector(w,h,camera);
  const display=Math.min(Math.max(w,h),1.45*Math.min(w,h));
  const marker=clamp(display/420,1.1,1.65),font=clamp(Math.round(display/120)+9,12,15);
  const halfLabel=(font+4)/2;
  ctx.lineJoin="round";ctx.lineCap="round";
  function path(points,color,width=1,fill=null,close=false) {
    ctx.beginPath();
    for (let i=0;i<points.length;i++) {
      const p=project(points[i]);
      if (i) ctx.lineTo(p[0],p[1]); else ctx.moveTo(p[0],p[1]);
    }
    if (close) ctx.closePath();
    if (fill) {ctx.fillStyle=fill;ctx.fill();}
    if (color) {ctx.strokeStyle=color;ctx.lineWidth=width;ctx.stroke();}
  }
  path(polygon,"#6b8f7e",1.2,"#183527",true);
  ctx.save();ctx.clip();
  for (let y=-4000;y<=4000;y+=2000) {
    path([[-halfWidth,y],[-halfWidth,y+500],[halfWidth,y+500],[halfWidth,y]],null,0,"#1b392a",true);
  }
  ctx.restore();
  path([[-halfWidth,0],[halfWidth,0]],"#749482");
  path(circle,"#749482");
  for (const side of [-1,1]) {
    const edge=side*halfLength,back=edge+side*goalDepth,color=side<0 ? blue : orange;
    path([[-2000,edge],[-2000,edge-side*1024],[2000,edge-side*1024],[2000,edge]],"#536f60");
    path([[-goalHalfWidth,edge],[-goalHalfWidth,back],[goalHalfWidth,back],[goalHalfWidth,edge]],color,1.3,side<0?"#23455a":"#4b3927");
    if (camera) {
      for (const x of [-goalHalfWidth,goalHalfWidth]) path([[x,edge],[x,edge,goalHeight],[x,back,goalHeight],[x,back]],color);
      path([[-goalHalfWidth,edge,goalHeight],[goalHalfWidth,edge,goalHeight]],color);
      path([[-goalHalfWidth,back,goalHeight],[goalHalfWidth,back,goalHeight]],color);
    }
  }
  for (const pad of game.pads) {
    const [x,y]=project([pad.x,pad.y,0]);
    ctx.beginPath(); ctx.ellipse(x,y,pad.large ? 3.1 : 1.7,pad.large && !camera ? 3.1 : 1.65,0,0,Math.PI*2);
    ctx.strokeStyle="#bba56b85";ctx.lineWidth=1;ctx.stroke();
  }

  const items=[],labels=[],occupied=[];
  const focus=players.get(focusId);
  if (focus?.linked && focus.tracked!==false) {
    const [car,ball]=recordedTrails(game,frame,time,focusId);
    for (const [points,color] of [[car,teamColor(focus.team)],[ball,ballColor]]) {
      if (!points) continue;
      for (let i=1;i<points.length;i++) {
        ctx.globalAlpha=.22+.58*i/(points.length-1);
        path([points[i-1],points[i]],color,2.2);
      }
    }
    ctx.globalAlpha=1;
  }
  // Give each route a direction even when paused. Space arrowheads by screen
  // distance so a camera turn cannot inflate or flatten them into the line.
  function arrow(points,color) {
    const line=points.map(project);
    for (const [x,y] of line) occupied.push({left:x-4,right:x+4,y,gap:10});
    const lengths=line.slice(1).map(([x,y],i)=>Math.hypot(x-line[i][0],y-line[i][1]));
    const length=lengths.reduce((a,b)=>a+b,0);
    if (length<24) return;
    let offset=length*.66;
    for (let i=0;i<lengths.length;i++) {
      const span=lengths[i];
      if (offset>span || !span) {offset-=span;continue;}
      const [a,b]=line[i],dx=(line[i+1][0]-a)/span,dy=(line[i+1][1]-b)/span;
      const x=a+dx*offset,y=b+dy*offset;
      ctx.beginPath();ctx.moveTo(x-4*dx+4*dy,y-4*dy-4*dx);ctx.lineTo(x+3*dx,y+3*dy);
      ctx.lineTo(x-4*dx-4*dy,y-4*dy+4*dx);ctx.closePath();
      ctx.strokeStyle=ink;ctx.lineWidth=2;ctx.stroke();ctx.fillStyle=color;ctx.fill();return;
    }
  }
  const option=preview?.option,steps=option?.path ?? [],flight=option?.flight;
  // A forecast keeps the real cars and ball at the decision. The animated
  // outlines run on a separate clock, including during single-frame scrubs.
  const projectedTime=preview?.clock ?? time;
  const target=valid(option?.target?.p) && project(option.target.p);
  const touch=Number.isFinite(option?.contactAt) && projectedFrame(steps,option.contactAt)?.ball;
  const hit=valid(touch) && project(touch);
  if (steps.length>=2) {
    for (const [key,color,dash] of [["car",model,[7,5]],["ball",modelBall,[2,5]]]) {
      let run=[];
      function finish() {
        if (run.length<2) return;
        ctx.setLineDash(dash);
        path(run,ink+"b0",4.2);path(run,color,2.2);
        ctx.setLineDash([]);
        arrow(run,color);
      }
      for (const step of steps) {
        if (valid(step[key])) run.push(step[key]);
        else {finish();run=[];}
      }
      finish();
    }
  }
  const radius=10*marker,landmarks=[];
  for (const mark of flight?.marks ?? []) {
    const [x,y]=project(mark.p),bounce=mark.kind==="bounce";
    const color=bounce ? modelBall : model,r=bounce ? radius*.44 : radius;
    if (camera && mark.p[2]>180) {
      ctx.setLineDash([3,4]);
      path([mark.p,[mark.p[0],mark.p[1],0]],color+"99",1.4);
      ctx.setLineDash([]);
    }
    ctx.beginPath();
    if (mark.kind==="launch") {
      ctx.moveTo(x-r,y);ctx.lineTo(x,y-r);ctx.lineTo(x+r,y);
      ctx.moveTo(x-r,y+r*.6);ctx.lineTo(x,y-r*.4);ctx.lineTo(x+r,y+r*.6);
    } else ctx.arc(x,y,r,0,2*Math.PI);
    if (bounce) {ctx.fillStyle=ink;ctx.fill();}
    ctx.strokeStyle=ink;ctx.lineWidth=4;ctx.stroke();
    ctx.strokeStyle=color;ctx.lineWidth=2;ctx.stroke();
    if (bounce) {
      ctx.beginPath();ctx.arc(x,y,2,0,2*Math.PI);ctx.fillStyle=color;ctx.fill();
    }
    const label={x,y,name:mark.label+" "+flightTime(mark.t),color,marker:true};
    if (bounce) labels.push(label);else labels.unshift(label);
    landmarks.push([x,y]);
  }
  if (target && (!hit || Math.hypot(hit[0]-target[0],hit[1]-target[1])>1.8*radius)) {
    const [x,y]=target;
    ctx.beginPath();ctx.arc(x,y,radius,0,2*Math.PI);
    ctx.strokeStyle=ink;ctx.lineWidth=4;ctx.stroke();
    ctx.strokeStyle=model;ctx.lineWidth=1.8;ctx.stroke();
    for (const [dx,dy] of [[0,-1],[1,0],[0,1],[-1,0]]) {
      ctx.beginPath();ctx.moveTo(x+dx*(radius-2),y+dy*(radius-2));ctx.lineTo(x+dx*(radius+3),y+dy*(radius+3));ctx.stroke();
    }
    if (option.target.label) labels.push({x,y,name:option.target.label,color:model,marker:true});
  }
  if (hit) {
    const [x,y]=hit;
    ctx.beginPath();ctx.moveTo(x,y-radius);ctx.lineTo(x+radius,y);ctx.lineTo(x,y+radius);ctx.lineTo(x-radius,y);ctx.closePath();
    ctx.strokeStyle=ink;ctx.lineWidth=4;ctx.stroke();
    ctx.strokeStyle=modelBall;ctx.lineWidth=2;ctx.stroke();
    labels.unshift({x,y,name:"Touch "+flightTime(option.contactAt-steps[0].t),color:modelBall,marker:true});
  }
  for (const car of frame?.cars ?? []) {
    if (!valid(car.p)) continue;
    const player=players.get(car.id);
    items.push({p:car.p,color:teamColor(player?.team),label:player?.linked ? player.name : "",
      linked:player?.linked,focus:car.id===focusId && player?.linked});
  }
  if (valid(frame?.ball)) items.push({p:frame.ball,color:ballColor,ball:true});
  const predicted=steps.length && projectedFrame(steps,projectedTime);
  if (valid(predicted?.car)) items.push({p:predicted.car,color:model,modeled:true});
  if (valid(predicted?.ball)) items.push({p:predicted.ball,color:modelBall,modeled:true,ball:true});
  items.forEach(item=>{item.screen=project(item.p);});
  items.sort((a,b)=>Number(a.modeled || false)-Number(b.modeled || false) || a.screen[2]-b.screen[2]);
  for (const item of items) {
    const [x,y]=item.screen;
    const r=marker*(item.ball ? item.modeled ? 6.5 : 4.3 : item.modeled ? 8.5 : item.linked ? 5.5 : 4.2);
    if (camera && item.p[2]>100) {
      const ground=project([item.p[0],item.p[1],0]);
      ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(ground[0],ground[1]);ctx.lineWidth=1;ctx.strokeStyle="#abc6b759";ctx.stroke();
      ctx.beginPath();ctx.ellipse(ground[0],ground[1],r,2.2,0,0,Math.PI*2);ctx.fillStyle="#0c1b1399";ctx.fill();
    }
    ctx.beginPath();
    if (item.ball) ctx.arc(x,y,r,0,Math.PI*2); else ctx.rect(x-r,y-r*.7,2*r,1.4*r);
    if (!item.modeled) {ctx.fillStyle=item.color;ctx.fill();}
    ctx.lineWidth=item.modeled ? 2.1 : 1.5;ctx.strokeStyle=item.modeled ? item.color : "#15271b";ctx.stroke();
    occupied.push({left:x-r-2,right:x+r+2,y,gap:halfLabel+2+r});
    if (item.label) {
      if (item.focus) labels.unshift({x,y,name:item.label,color:item.color,focus:true});
      else labels.push({x,y,name:item.label});
    }
  }
  ctx.font="600 "+font+"px Inter, sans-serif";ctx.textAlign="start";ctx.textBaseline="middle";
  if (steps.length>=2) {
    const span=steps.at(-1).t-steps[0].t,elapsed=clamp(projectedTime-steps[0].t,0,span);
    if (span>0) {
      const clock=flight ? (flight.untouched ? "No touch  " : "Simulation  ")+flightTime(elapsed)
        : "Preview  "+(elapsed/1000).toFixed(1)+" / "+(span/1000).toFixed(1)+" s";
      const width=ctx.measureText(clock).width+16;
      ctx.fillStyle=ink+"e8";ctx.fillRect(6,6,width,21);
      ctx.fillStyle=model;ctx.fillText(clock,14,16);
      ctx.fillRect(6,26,width*elapsed/span,2);
      occupied.push({left:6,right:6+width,y:17,gap:20});
    }
  }
  for (const mark of [target,hit,...landmarks]) if (mark)
    occupied.push({left:mark[0]-radius-4,right:mark[0]+radius+4,y:mark[1],gap:radius+halfLabel+1});
  for (const label of labels) {
    if (label.x<0 || label.y<0 || label.x>w || label.y>h) continue;
    const name=label.name,width=Math.min(w-8,ctx.measureText(name).width+10);
    let x,y;
    const step=2*halfLabel+3;
    for (const dy of [-step-2,step+2,-2*step-2,2*step+2,-3*step-2,3*step+2]) {
      const cy=label.y+dy;
      if (cy<halfLabel+1 || cy>h-halfLabel-1) continue;
      const cx=[label.x-width/2,label.x+12,label.x-width-12].map(v=>clamp(v,3,w-width-3))
        .find(v=>occupied.every(box=>Math.abs(box.y-cy)>=box.gap || box.right<v || box.left>v+width));
      if (cx!=null) {x=cx;y=cy;break;}
    }
    if (x==null) continue;
    occupied.push({left:x,right:x+width,y,gap:2*halfLabel+2});
    const color=label.color ?? "#f2f6ee";
    const tx=clamp(label.x,x+4,x+width-4),ty=y+(y<label.y ? halfLabel : -halfLabel);
    const lead=Math.hypot(tx-label.x,ty-label.y),offset=(label.marker ? radius+1 : 6*marker)/lead;
    ctx.beginPath();ctx.moveTo(label.x+(tx-label.x)*offset,label.y+(ty-label.y)*offset);ctx.lineTo(tx,ty);
    ctx.strokeStyle=color+"aa";ctx.lineWidth=1;ctx.stroke();
    ctx.fillStyle=label.focus ? color : ink+"ed";ctx.fillRect(x,y-halfLabel,width,2*halfLabel);
    ctx.fillStyle=label.focus ? ink : color;ctx.fillText(name,x+5,y,width-9);
  }
}
