// Standard Soccar geometry in Unreal units. https://wiki.rlbot.org/v5/botmaking/useful-game-values/
const halfWidth = 4096, halfLength = 5120, corner = 1152;
const goalHalfWidth = 892.755, goalHeight = 642.775, goalDepth = 880;
const blue = "#74c9ff", orange = "#ffaf72", neutral = "#c3c9c6", ballColor = "#fff1cb", model = "#c8f363";
const clamp = (value, low, high) => Math.max(low, Math.min(high, value));
const valid = p => Array.isArray(p) && Number.isFinite(p[0]) && Number.isFinite(p[1]);
const polygon = [
  [-halfWidth,-halfLength+corner],[-halfWidth+corner,-halfLength],[halfWidth-corner,-halfLength],
  [halfWidth,-halfLength+corner],[halfWidth,halfLength-corner],[halfWidth-corner,halfLength],[-halfWidth+corner,halfLength],[-halfWidth,halfLength-corner],
];
const circle = Array.from({length:49},(_,i) => [Math.cos(i*Math.PI/24)*910,Math.sin(i*Math.PI/24)*910]);
const teamColor = team => team === 0 ? blue : team === 1 ? orange : neutral;

// Use the last sample only at its timestamp or briefly between packets. Never bridge a
// recording gap, kickoff reset or destroyed car by drawing it across the pitch.
function adjacent(rows, time) {
  let low=0, high=rows.length;
  while (low < high) {
    const middle = (low + high) >>> 1;
    if (rows[middle].t <= time) low=middle+1;
    else high=middle;
  }
  return [rows[low-1],rows[low]];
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
  return {car:mixPosition(a.car,b.car,f,ms,Infinity),ball:mixPosition(a.ball,b.ball,f,ms,Infinity)};
}
export const defaultCamera = () => ({yaw:-.46, tilt:.72, zoom:1, dx:0, dy:0});
export function rotateCamera(camera,x,y) {
  camera.yaw+=x*.008;
  camera.tilt=clamp(camera.tilt+y*.008,.18,1.45);
}
export function panCamera(camera,x,y) {
  camera.dx=clamp(camera.dx+x,-.65,.65);
  camera.dy=clamp(camera.dy+y,-.65,.65);
}
export function zoomCamera(camera,factor) { camera.zoom=clamp(camera.zoom*factor,.55,2.5); }

function projector(w,h,camera) {
  if (!camera) {
    const scale=Math.min((w-26)/(2*(halfLength+goalDepth)),(h-24)/(2*halfWidth));
    return ([x,y])=>[w/2+y*scale,h/2+x*scale,0];
  }
  const cos=Math.cos(camera.yaw),sin=Math.sin(camera.yaw);
  const pitch=Math.sin(camera.tilt),height=Math.cos(camera.tilt);
  const scale=Math.min(w/14000,h/11000)*camera.zoom;
  return ([x,y,z])=>{
    z=Number.isFinite(z) ? z : 0;
    const horizontal=y*cos-x*sin, ground=x*cos+y*sin;
    const depth=ground*height+z*pitch, perspective=22500/(22500-depth);
    return [w*(.5+camera.dx)+horizontal*scale*perspective,h*(.50+camera.dy)+(ground*pitch-z*height)*scale*perspective,depth];
  };
}

export function paintField(canvas,camera,game,players,frame,time,preview) {
  const w=canvas.clientWidth,h=canvas.clientHeight;
  if (!w || !h) return;
  const pixel=Math.min(2,window.devicePixelRatio || 1);
  if (canvas.width!==Math.round(w*pixel) || canvas.height!==Math.round(h*pixel)) {
    canvas.width=Math.round(w*pixel); canvas.height=Math.round(h*pixel);
  }
  const ctx=canvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(pixel,0,0,pixel,0,0);
  ctx.clearRect(0,0,w,h);
  const project=projector(w,h,camera);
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

  // Model paths remain visible for the entire short preview. The recorded play stays
  // visible underneath, including the recorded movement of every other car.
  if (preview) {
    ctx.setLineDash([4,4]);
    for (const [key,color] of [["car",model],["ball",ballColor]]) {
      let run=[];
      for (const step of preview.option.path) {
        if (valid(step[key])) run.push(step[key]);
        else {if (run.length>1) path(run,color,1.6);run=[];}
      }
      if (run.length>1) path(run,color,1.6);
    }
    ctx.setLineDash([]);
    if (valid(preview.option.target?.p)) {
      const [x,y]=project(preview.option.target.p);
      ctx.beginPath();ctx.arc(x,y,9,0,2*Math.PI);
      ctx.strokeStyle=model;ctx.lineWidth=2;ctx.stroke();
    }
  }
  const items=[];
  for (const car of frame?.cars ?? []) {
    if (!valid(car.p)) continue;
    const player=players.get(car.id);
    items.push({p:car.p,color:teamColor(player?.team),label:player?.linked ? player.name : "",linked:player?.linked});
  }
  if (valid(frame?.ball)) items.push({p:frame.ball,color:ballColor,ball:true});
  const predicted=preview && projectedFrame(preview.option.path,time);
  if (valid(predicted?.car)) items.push({p:predicted.car,color:model,modeled:true});
  if (valid(predicted?.ball)) items.push({p:predicted.ball,color:ballColor,modeled:true,ball:true});
  const labels=[];
  items.forEach(item=>{item.screen=project(item.p);});
  items.sort((a,b)=>Number(a.modeled || false)-Number(b.modeled || false) || a.screen[2]-b.screen[2]);
  for (const item of items) {
    const [x,y]=item.screen, r=item.ball ? 4.3 : item.modeled ? 6.2 : item.linked ? 5.5 : 4.2;
    if (camera && item.p[2]>100) {
      const ground=project([item.p[0],item.p[1],0]);
      ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(ground[0],ground[1]);ctx.lineWidth=1;ctx.strokeStyle="#abc6b759";ctx.stroke();
      ctx.beginPath();ctx.ellipse(ground[0],ground[1],r,2.2,0,0,Math.PI*2);ctx.fillStyle="#0c1b1399";ctx.fill();
    }
    ctx.beginPath();
    if (item.ball) ctx.arc(x,y,r,0,Math.PI*2); else ctx.rect(x-r,y-r*.7,2*r,1.4*r);
    if (!item.modeled) {ctx.fillStyle=item.color;ctx.fill();}
    ctx.lineWidth=item.modeled ? 2.1 : 1.5;ctx.strokeStyle=item.modeled ? item.color : "#15271b";ctx.stroke();
    if (item.label) labels.push({x,y,name:item.label});
  }
  ctx.font="600 11px Inter, sans-serif";ctx.textAlign="start";ctx.textBaseline="middle";
  const occupied=[];
  for (const label of labels) {
    const name=label.name, width=Math.min(w-8,ctx.measureText(name).width+7);
    const x=clamp(label.x+7,3,w-width-3);
    const offsets=[-12,12,-27,27,-42,42,0];
    const candidates=offsets.map(d=>clamp(label.y+d,8,h-8));
    const y=candidates.find(y=>occupied.every(box=>Math.abs(box.y-y)>13 || box.right<x || box.left>x+width)) ?? candidates[0];
    occupied.push({left:x,right:x+width,y});
    ctx.fillStyle="#102018db";ctx.fillRect(x,y-6.5,width,13);
    ctx.fillStyle="#f2f6ee";ctx.fillText(name,x+3,y,width-6);
  }
}
