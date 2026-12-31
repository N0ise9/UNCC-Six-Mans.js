// Local, on-demand WebGL spectator. Poses use the simulator's native Z-up frame.
import * as THREE from "three";
import { stadium } from "./study-stadium.js";
import { vehicle, football } from "./study-vehicles.js";

const { Vector3: V, Quaternion: Q, Matrix4, MathUtils: { clamp } } = THREE;
const up = new V(0,0,1);
const box = [120.50738,86.69941,38.659073,13.87566,0,20.754988];
const palette = [0x68bdff,0xff853f];
const pitch = (p) => new V(...p);
const verticalFov = 62;

// Fit both silhouettes, including when the ball passes directly above or
// below the car. Pull back only as far as the available vertical angle needs.
export function ballFraming(horizontal, dz, zoom) {
  const half = (verticalFov/2-3)*Math.PI/180;
  const distance = Math.hypot(horizontal,dz);
  const height = .37-.32*clamp((dz-horizontal*.6)/500,0,1);
  function frame(range) {
    const lift=range*height;
    const carAngle=-Math.atan(height);
    const ballAngle=Math.atan2(dz-lift,range+horizontal);
    const carRadius=Math.asin(75/Math.hypot(range,lift));
    const ballRadius=Math.asin(91.25/Math.hypot(range+horizontal,dz-lift));
    const min=Math.max(carAngle+carRadius,ballAngle+ballRadius)-half;
    const max=Math.min(carAngle-carRadius,ballAngle-ballRadius)+half;
    const preferred=Math.atan((clamp(dz/(distance+range),-.29,.78)-height)/1.52);
    return {range,lift,tilt:clamp(preferred,min,max),fits:min<=max};
  }
  // During a close pass the camera can hold its heading for a few frames
  // with the ball between it and the car. Keep the lens clear of the ball.
  let near=clamp((485+Math.max(0,dz)*.22)*zoom,Math.max(165,165-horizontal),3800);
  const view=frame(near);
  if(view.fits)return view;
  let far=3800;
  for(let i=0;i<11;i++){
    const mid=(near+far)/2;
    if(frame(mid).fits)far=mid;
    else near=mid;
  }
  return frame(far);
}

function pose(row, i) {
  const [team,x,y,z,yaw,demo] = row.cars[i];
  const axes = row.attitude?.[i];
  const forward = axes ? new V(...axes.slice(0,3)).normalize() : new V(Math.cos(yaw),Math.sin(yaw),0);
  const normal = axes ? new V(...axes.slice(3)).normalize() : up;
  const side = new V().crossVectors(normal,forward).normalize();
  const rot = new Q().setFromRotationMatrix(new Matrix4().makeBasis(
    forward,side,new V().crossVectors(forward,side)));
  const size = row.hitboxes?.[i] || box;
  const pos = new V(x,y,z).add(new V(...size.slice(3)).applyQuaternion(rot));
  return {team, pos, rot, size, demo};
}

function shadow(w,h) {
  const shape = new THREE.Mesh(new THREE.CircleGeometry(1,32),
    new THREE.MeshBasicMaterial({color:0x03101c,transparent:true,opacity:.55,depthWrite:false}));
  shape.scale.set(w,h,1);
  return shape;
}

function nameplate(color) {
  const canvas = document.createElement('canvas');
  canvas.width=256;canvas.height=64;
  const pen=canvas.getContext('2d');
  const texture=new THREE.CanvasTexture(canvas);
  texture.colorSpace=THREE.SRGBColorSpace;
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({map:texture,transparent:true,depthWrite:false}));
  sprite.setName=text=>{
    if(sprite.name===text)return;
    sprite.name=text;
    pen.clearRect(0,0,256,64);
    pen.font='bold 30px system-ui';pen.textAlign='center';
    const half=Math.min(126,pen.measureText(text).width/2+15);
    pen.fillStyle=color;
    pen.beginPath();pen.roundRect(128-half,1,2*half,46,9);pen.fill();
    pen.beginPath();pen.moveTo(115,45);pen.lineTo(141,45);pen.lineTo(128,61);pen.fill();
    pen.fillStyle='#08151e';pen.fillText(text,128,34);
    texture.needsUpdate=true;
  };
  return sprite;
}

function pathLine(color) {
  const points=new THREE.BufferGeometry();
  const position=new THREE.BufferAttribute(new Float32Array(3*128),3);
  points.setAttribute('position',position);
  const line=new THREE.Line(points,new THREE.LineBasicMaterial({color,transparent:true,opacity:.85}));
  line.frustumCulled=false;
  line.update=(from,targets)=>{
    line.visible=!!targets?.length;
    if(!line.visible)return;
    position.setXYZ(0,...from);
    const n=Math.min(position.count-1,targets.length);
    for(let i=0;i<n;i++)position.setXYZ(i+1,...targets[i]);
    position.needsUpdate=true;points.setDrawRange(0,n+1);
  };
  return line;
}

export function create(canvas, controls) {
  const renderer=new THREE.WebGLRenderer({canvas,antialias:true,alpha:false,powerPreference:'low-power'});
  const scene=new THREE.Scene(),camera=new THREE.PerspectiveCamera(verticalFov,1,5,70000);
  camera.up.copy(up);
  stadium(scene);
  const ball=football(), ground=shadow(92,92);
  scene.add(ball,ground);
  // The watched seat records actual fuel burn, distinct from a dry button press.
  const exhaust = new THREE.Group();
  for(const y of [-8,8]) for(const [radius,length,color] of [[7,106,0x42bfff],[4,64,0xfaffff]]){
    const plume=new THREE.Mesh(new THREE.ConeGeometry(radius,length,10),
      new THREE.MeshBasicMaterial({color,transparent:true,opacity:.82,blending:THREE.AdditiveBlending,depthWrite:false}));
    plume.rotation.z=Math.PI/2;
    plume.position.set(-59-length/2,y,-8.8);
    exhaust.add(plume);
  }
  const drivers=[], lines=[0xffffff,0xffcf50,0x4cffe1,0xd09bff,...Array(5).fill(0x66bdff)].map(pathLine);
  scene.add(...lines);
  const {mode,focus,paths,labels}=controls;
  let last, target, frameId=0, start=0, duration=0, first=true, drag=null;
  let azimuth=0,elevation=.38,zoom=1,active=false;
  const eye=new V(), aim=new V(), axis=new V(), previousAxis=new V(0,1,0);
  function seat(i,team) {
    if(!drivers[i]){
      const car=vehicle(i?palette[team]:0x69ffce);
      const tag=nameplate(i?'#ffffff':'#75ffcd');
      const shade=shadow(75,48);
      const root=new THREE.Group();
      root.add(car);scene.add(root,tag,shade);
      if(!i)root.add(exhaust);
      drivers.push({root,tag,shade,team,car});
    }
    const slot=drivers[i];
    if(slot.team!==team){
      slot.root.remove(slot.car);
      release(slot.car);
      slot.car=vehicle(i?palette[team]:0x69ffce);
      slot.root.add(slot.car);slot.team=team;
    }
    return slot;
  }
  function release(group) {
    group.traverse(m=>{
      m.geometry?.dispose();
      for(const mat of [m.material].flat()) { mat?.map?.dispose(); mat?.dispose(); }
    });
  }
  function label(i,team,car) {
    if(!i)return 'Norm';
    const n=car.slice(0,i+1).filter(v=>v.team===team).length;
    return (team?'Orange ':'Blue ')+n;
  }
  function resize(){
    const w=canvas.clientWidth,h=canvas.clientHeight;
    if(!w||!h)return;
    const scale=Math.min(devicePixelRatio||1,1.5,1920/w);
    const width=Math.round(w*scale),height=Math.round(h*scale);
    if(canvas.width!==width||canvas.height!==height){
      renderer.setSize(width,height,false);
      camera.aspect=w/h;camera.updateProjectionMatrix();
    }
  }
  function paint(now) {
    frameId=0;
    if(!active||!target||document.hidden)return;
    resize();
    const t=duration?clamp((now-start)/duration,0,1):1;
    const {cars,side}=target;
    ball.position.lerpVectors(last.ball,target.ball,t);
    ground.position.set(ball.position.x,ball.position.y,4);
    ground.material.opacity=.58/(1+ball.position.z/800);
    drivers.forEach(({root,tag,shade},i)=>{
      root.visible=tag.visible=shade.visible=!!cars[i]&&!cars[i].demo;
      if(!root.visible)return;
      const car=cars[i], from=last.cars[i]?.demo?car:last.cars[i];
      root.position.lerpVectors(from.pos,car.pos,t);
      root.quaternion.slerpQuaternions(from.rot,car.rot,t);
      root.scale.set(...box.slice(0,3).map((v,j)=>car.size[j]/v));
      shade.position.set(root.position.x,root.position.y,4);
      const v=new V(1,0,0).applyQuaternion(root.quaternion);
      shade.rotation.z=Math.atan2(v.y,v.x);
      shade.material.opacity=.65/(1+root.position.z/350);
    });
    const index=Math.min(cars.length-1,Number(focus.value)||0);
    const tracked=drivers[index].root;
    const center=tracked.visible?tracked.position:ball.position;
    const delta=ball.position.clone().sub(center);
    axis.copy(delta);axis.z=0;
    if(mode.value==='chase') {
      axis.set(1,0,0).applyQuaternion(tracked.quaternion);
      axis.z=0;
    }
    if(axis.lengthSq()<.005)axis.copy(previousAxis);
    axis.normalize();
    if(!first && mode.value==='ball' && (Math.hypot(delta.x,delta.y)<80 || delta.length()<210 ||
      axis.dot(previousAxis)<-.85&&delta.length()<380))
      axis.copy(previousAxis);
    previousAxis.copy(axis);
    if(mode.value==='broadcast'){
      aim.copy(ball.position).lerp(center,.28);
      aim.z=Math.max(220,aim.z*.7);
      eye.set((side?-1:1)*(4250+Math.abs(aim.x)*.32),aim.y*.68,2900);
      eye.sub(aim);
      eye.setLength(Math.max(3300,eye.length())*zoom).add(aim);
    }else if(mode.value==='orbit'){
      aim.copy(center);
      eye.set(Math.cos(azimuth)*Math.cos(elevation),Math.sin(azimuth)*Math.cos(elevation),Math.sin(elevation))
        .multiplyScalar(690*zoom).add(aim);
    }else if(mode.value==='chase'){
      // Chase uses the car's horizontal heading, staying upright during rolls.
      const range=clamp(430*zoom,165,3800);
      eye.copy(center).addScaledVector(axis,-range);
      eye.z+=range*.37;
      aim.copy(center).addScaledVector(axis,range*.52);
      aim.z+=range*.10;
    }else{
      const {range,lift,tilt}=ballFraming(axis.dot(delta),delta.z,zoom);
      eye.copy(center).addScaledVector(axis,-range);
      eye.z+=lift;
      aim.copy(eye).addScaledVector(axis,range);
      aim.z+=range*Math.tan(tilt);
    }
    eye.z=Math.max(45,eye.z);
    camera.position.copy(eye);
    camera.lookAt(aim);
    camera.updateMatrixWorld();
    drivers.forEach(({tag,root},i)=>{
      tag.visible=root.visible&&labels.checked&&(i!==index||mode.value==='broadcast');
      if(!tag.visible)return;
      const distance=camera.position.distanceTo(root.position);
      tag.position.copy(root.position);tag.position.z+=Math.max(92,distance*.065);
      const height=clamp(distance*.048,20,640);
      tag.scale.set(height*4,height,1);
      tag.material.color.set(!i?0xffffff:palette[cars[i].team]);
    });
    for(const line of lines)line.visible=paths.checked&&line.geometry.drawRange.count>1&&line.present;
    renderer.render(scene,camera);
    first=false;
    if(t<1)frameId=requestAnimationFrame(paint);
  }
  function draw(row,preview,side,ms,continuous) {
    active=true;
    const cars=row.cars.map((_,i)=>pose(row,i));
    const next={cars,side,ball:pitch(row.ball)};
    const cut=!target||!continuous||side!==target.side||cars.length!==target.cars.length||
      next.ball.distanceTo(target.ball)>1100||cars.some((car,i)=>car.pos.distanceTo(target.cars[i].pos)>1300);
    last=cut?next:target;target=next;
    exhaust.visible=!!row.boost?.burn;
    if(cut)first=true;
    start=performance.now();duration=cut?0:Math.min(100,ms);
    const names=cars.map((v,i)=>label(i,v.team,cars));
    if(focus.dataset.names!==names.join()){
      const selected=focus.value;
      focus.replaceChildren(...names.map((name,i)=>new Option(name,String(i))));
      focus.value=cars[selected]?selected:'0';
      focus.dataset.names=names.join();
    }
    for(let i=0;i<cars.length;i++)seat(i,cars[i].team).tag.setName(names[i]);
    const projects=[[row.ball,row.path],[row.ball,preview?.ball],[row.cars[0].slice(1,4),preview?.car],
      [row.ball,preview?.future],...(preview?.cars||[]).map(p=>[p.start,p.path])];
    lines.forEach((line,i)=>{
      const [origin,points]=projects[i]||[];
      line.present=!!points?.length;
      if(line.present)line.update(origin,points);
      if(i>=4&&preview?.cars[i-4])line.material.color.set(preview.cars[i-4].color);
    });
    controls.note.textContent=!row.attitude?.[Number(focus.value)]?'Heading only · Older sample':
      cars[Number(focus.value)].demo?'Demolished':!row.hitboxes?.[Number(focus.value)]?'Standard body size':'';
    cancelAnimationFrame(frameId);paint(start);
  }
  function refresh(){
    if(!active)return;
    cancelAnimationFrame(frameId);paint(performance.now());
  }
  function reset(){
    zoom=1;first=true;azimuth=(target?.side?-1:1)*1.35;elevation=.38;
    refresh();
  }
  function zoomBy(amount){zoom=clamp(zoom*amount,.36,6);refresh();}
  canvas.addEventListener('pointerdown',e=>{
    if(e.button!==0)return;
    canvas.setPointerCapture(e.pointerId);
    drag=[e.clientX,e.clientY];
  });
  canvas.addEventListener('pointermove',e=>{
    if(!drag||!canvas.hasPointerCapture(e.pointerId))return;
    if(mode.value!=='orbit'){
      mode.value='orbit';
      const offset=camera.position.clone().sub(drivers[Number(focus.value)].root.position);
      azimuth=Math.atan2(offset.y,offset.x);
      elevation=Math.asin(clamp(offset.z/offset.length(),-.99,.99));
      zoom=clamp(offset.length()/690,.36,6);
    }
    azimuth-=(e.clientX-drag[0])*.009;
    elevation=clamp(elevation+(e.clientY-drag[1])*.009,-1.35,1.51);
    drag=[e.clientX,e.clientY];refresh();
  });
  canvas.addEventListener('lostpointercapture',()=>{drag=null;});
  canvas.addEventListener('wheel',e=>{
    if(e.ctrlKey||!active)return;
    e.preventDefault();zoomBy(Math.exp(clamp(e.deltaY,-200,200)*.0016));
  },{passive:false});
  canvas.addEventListener('dblclick',reset);
  const observer=new ResizeObserver(refresh);
  observer.observe(canvas);
  return {draw,reset,refresh,zoomBy,stop(){
    active=false;first=true;target=last=null;cancelAnimationFrame(frameId);
  }};
}
