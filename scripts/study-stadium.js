// Original, Z-up arena. Pitch coordinates match the recorded physics.
import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

const X=4096, Y=5120, ROUND=1152, POST=893, BAR=642, DEPTH=880;
const BLUE='#32a4ff', ORANGE='#ff8a31';

function randomSource(seed){
  return ()=>{
    seed=(Math.imul(seed,1664525)+1013904223)>>>0;
    return seed/4294967296;
  };
}

function paint(width,height,draw){
  const canvas=document.createElement('canvas');
  canvas.width=width;
  canvas.height=height;
  draw(canvas.getContext('2d'));
  const map=new THREE.CanvasTexture(canvas);
  map.colorSpace=THREE.SRGBColorSpace;
  map.wrapS=map.wrapT=THREE.RepeatWrapping;
  map.anisotropy=4;
  return map;
}

function glow(c,x,y,r,center,edge){
  const g=c.createRadialGradient(x,y,0,x,y,r);
  g.addColorStop(0,center);
  g.addColorStop(1,edge);
  c.fillStyle=g;
  c.fillRect(x-r,y-r,2*r,2*r);
}

function pitchMap(){
  // Bake paint, light falloff, grass and 34 pad positions once. The pad
  // markings are fixed landmarks and make no claim about pickup state.
  return paint(X/2,Y/2,c=>{
    const rng=randomSource(741);
    c.translate(X/4,Y/4);
    c.scale(.25,-.25);
    const circle=(x,y,r)=>{
      c.beginPath();
      c.arc(x,y,r,0,Math.PI*2);
    };
    function line(x,y,u,v){
      c.beginPath();
      c.moveTo(x,y);
      c.lineTo(u,v);
      c.stroke();
    }
    function boundary(inset){
      c.beginPath();
      c.roundRect(-X+inset,-Y+inset,2*(X-inset),2*(Y-inset),ROUND-inset);
    }
    c.fillStyle='#102833';
    c.fillRect(-X,-Y,X*2,Y*2);
    c.save();
    boundary(0);
    c.clip();
    // Alternating, cross-cut turf, with a darker apron at the rail.
    for(let i=-10;i<10;i++){
      c.fillStyle=(i<0?-i-1:i)%2?'#246555':'#286f5d';
      c.fillRect(-X,i*512,2*X,512);
    }
    c.fillStyle='#a5ead50a';
    for(let i=-8;i<8;i+=2)c.fillRect(i*512,-Y,512,Y*2);
    glow(c,0,0,6000,'#b9f6d217','#06182665');
    c.lineWidth=720;
    c.strokeStyle='#07172778';
    boundary(0);
    c.stroke();
    for(const side of [-1,1]){
      c.save();
      c.scale(1,side);
      const color=side<0?BLUE:ORANGE;
      // Each defending half has its own colored setback and goal box.
      const fade=c.createLinearGradient(0,Y-2700,0,Y);
      fade.addColorStop(0,color+'00');
      fade.addColorStop(1,color+'48');
      c.fillStyle=fade;
      c.fillRect(-X,Y-2700,2*X,2700);
      c.beginPath();
      c.moveTo(-1990,Y);
      c.lineTo(-1990,Y-850);
      c.quadraticCurveTo(-1990,Y-1660,-1250,Y-1660);
      c.lineTo(1250,Y-1660);
      c.quadraticCurveTo(1990,Y-1660,1990,Y-850);
      c.lineTo(1990,Y);
      c.fillStyle=color+'22';
      c.fill();
      c.lineWidth=22;
      c.strokeStyle=color+'aa';
      c.stroke();
      c.lineWidth=14;
      c.strokeStyle='#def9f685';
      c.beginPath();
      c.arc(0,Y-1250,840,Math.PI*1.17,Math.PI*1.83);
      c.stroke();
      c.beginPath();
      c.roundRect(-1260,Y-790,2520,1100,235);
      c.stroke();
      // Kickoff lanes and broken hash marks along the sideline.
      for(const s of [-1,1]){
        c.save();
        c.scale(s,1);
        c.strokeStyle=color+'55';
        c.lineWidth=17;
        line(690,506,3352,3168);
        line(2700,3900,X-440,2940);
        c.lineWidth=13;
        c.strokeStyle='#ecffff8a';
        for(let i=1;i<=14;i++)line(X-480,i*220,X-(i%4?403:352),i*220);
        c.strokeStyle=color;
        c.lineWidth=20;
        for(let i=0;i<3;i++){
          c.beginPath();
          c.moveTo(X-1010,700+145*i);
          c.lineTo(X-895,600+145*i);
          c.lineTo(X-780,700+145*i);
          c.stroke();
        }
        c.restore();
      }
      c.lineWidth=25;
      c.strokeStyle=color;
      c.beginPath();
      c.arc(0,0,855,.06,Math.PI-.06);
      c.stroke();
      c.lineWidth=30;
      line(-POST,Y-18,POST,Y-18);
      c.restore();
    }
    c.strokeStyle='#e2fff1bb';
    c.lineWidth=17;
    boundary(365);
    c.stroke();
    line(-X+365,0,-815,0);
    line(815,0,X-365,0);
    circle(0,0,802);
    c.stroke();
    circle(0,0,790);
    c.fillStyle='#102a3950';
    c.fill();
    c.setLineDash([13,45]);
    c.lineWidth=12;
    circle(0,0,721);
    c.stroke();
    c.setLineDash([]);
    circle(0,0,156);
    c.stroke();
    c.restore();
    // Fine deterministic grain, kept out of the high-contrast pad artwork.
    const image=c.getImageData(0,0,X/2,Y/2),pixels=image.data;
    for(let i=0;i<pixels.length;i+=4){
      const value=(rng()-.5)*24;
      pixels[i]+=value*.75;pixels[i+1]+=value;pixels[i+2]+=value*.85;
    }
    c.putImageData(image,0,0);
    const pad=(x,y,large=false)=>{
      const r=large?111:60;
      glow(c,x,y,2*r,'#ffbd4d55','#ffbd4d00');
      circle(x,y,r);
      c.fillStyle='#142b32';
      c.fill();
      c.strokeStyle='#07131e';
      c.lineWidth=13;
      c.stroke();
      circle(x,y,r*.88);
      c.strokeStyle=large?'#ffcc66':'#ebead4';
      c.lineWidth=large?16:10;
      c.stroke();
      circle(x,y,r*.39);
      c.fillStyle='#ffbf59';
      c.fill();
      if(large){
        c.lineWidth=13;
        for(let i=0;i<3;i++){
          c.beginPath();
          c.arc(x,y,145,2*i*Math.PI/3,2*i*Math.PI/3+1.52);
          c.stroke();
        }
      }
    };
    for(const d of [-1,1]){
      pad(0,4240*d);pad(0,2816*d);pad(0,1024*d);
      pad(1024*d,0);pad(3584*d,0,true);
      for(const s of [-1,1]){
        pad(1792*s,4184*d);pad(940*s,3308*d);pad(3584*s,2484*d);
        pad(1788*s,2302*d);pad(2048*s,1036*d);pad(3072*s,4096*d,true);
      }
    }
  });
}

// Closed counterclockwise boundary. Store the outward normal at each point
// so the same profile can sweep the turf ramp, rail, fencing and terraces.
function outline(){
  const path=[];
  function add(x,y,nx,ny){
    const last=path.at(-1);
    path.push({x,y,nx,ny,d:last?last.d+Math.hypot(x-last.x,y-last.y):0});
  }
  function corner(dx,dy,start){
    for(let i=0;i<=16;i++){
      const angle=(start+i/16)*Math.PI/2,u=Math.cos(angle),v=Math.sin(angle);
      add(dx*(X-ROUND)+ROUND*u,dy*(Y-ROUND)+ROUND*v,u,v);
    }
  }
  add(POST,-Y,0,-1);
  corner(1,-1,-1);
  add(X,0,1,0);
  corner(1,1,0);
  add(POST,Y,0,1);add(-POST,Y,0,1);
  corner(-1,1,1);
  add(-X,0,-1,0);
  corner(-1,-1,2);
  add(-POST,-Y,0,-1);add(POST,-Y,0,-1);
  return path;
}

// One draw per surface finish. Discard each near section as the spectator
// flies outside its field boundary, including terraces above a sideline view.
function sweep(scene,path,map,repeat,transparent=false){
  const xyz=[],rgb=[],uv=[],clip=[],indices=[];
  function band(r0,z0,r1,z1,bottom,top=bottom,opening=false){
    for(let i=1;i<path.length;i++){
      const a=path[i-1],b=path[i];
      if(opening&&Math.abs(a.x)<=POST&&Math.abs(b.x)<=POST)continue;
      const color=typeof bottom==='function'?bottom((a.y+b.y)/2):bottom;
      const upper=typeof top==='function'?top((a.y+b.y)/2):top;
      const offset=xyz.length/3;
      for(const p of [a,b]){
        for(const [r,z,tone,v] of [[r0,z0,color,0],[r1,z1,upper,1]]){
          xyz.push(p.x+r*p.nx,p.y+r*p.ny,z);
          rgb.push(...new THREE.Color(tone).toArray());
          uv.push(p.d*repeat/path.at(-1).d,v);
          clip.push(p.nx,p.ny,p.x*p.nx+p.y*p.ny);
        }
      }
      indices.push(offset,offset+1,offset+2,offset+1,offset+3,offset+2);
    }
  }
  function build(){
    const geometry=new THREE.BufferGeometry();
    for(const [key,array,size] of [['position',xyz,3],['color',rgb,3],['uv',uv,2],['edge',clip,3]])
      geometry.setAttribute(key,new THREE.Float32BufferAttribute(array,size));
    geometry.setIndex(indices);
    const material=new THREE.MeshBasicMaterial({map,vertexColors:true,side:THREE.DoubleSide,
      transparent,depthWrite:!transparent});
    material.forceSinglePass=true;
    material.onBeforeCompile=shader=>{
      shader.vertexShader='attribute vec3 edge; varying float outside;\n'+
        shader.vertexShader.replace('#include <begin_vertex>',
          '#include <begin_vertex>\noutside = dot(cameraPosition.xy, edge.xy) - edge.z;');
      shader.fragmentShader='varying float outside;\n'+
        shader.fragmentShader.replace('#include <clipping_planes_fragment>',
          '#include <clipping_planes_fragment>\nif(outside > 0.0) discard;');
    };
    scene.add(new THREE.Mesh(geometry,material));
  }
  return {band,build};
}

// Seamless tiling trims keep the outer bowl cheap, even in a wide orbit.
function seating(){
  return paint(2048,384,c=>{
    const rng=randomSource(365);
    c.fillStyle='#142236';
    c.fillRect(0,0,2048,384);
    for(let row=0;row<24;row++){
      const y=16*row;
      c.fillStyle='#324865';
      c.fillRect(0,y+13,2048,2);
      c.fillStyle='#182b40';
      c.fillRect(0,y+15,2048,1);
      for(let i=0;i<148;i++){
        const x=i*14+rng()*4;
        const aisle=Math.abs(x%512-256);
        if(aisle<12){
          c.fillStyle=row%3?'#495c74':'#a7c9db';
          c.fillRect(x,y+9,12,4);
          continue;
        }
        if(aisle<46&&row>=14&&row<=19){
          c.fillStyle='#080e1a';
          c.fillRect(x,y,14,16);
          continue;
        }
        if(rng()<.13)continue;
        const tint=rng();
        c.fillStyle=tint>.96?'#f1e1b6':tint>.88?'#9adffc':tint>.74?'#4881af':
          tint>.39?'#315277':'#152537';
        c.fillRect(x,y+5,10,9);
        c.fillStyle=rng()<.87?'#142237':'#8dbada';
        c.fillRect(x+2,y,6,6);
        if(rng()<.02)glow(c,x,y,13,'#e6fcff','#bceaff00');
      }
    }
  });
}

function floodlights(){
  return paint(512,80,c=>{
    c.fillStyle='#101e33';
    c.fillRect(0,0,512,80);
    for(let i=0;i<12;i++){
      const x=106+i*26;
      glow(c,x+8,40,77,'#9edcff88','#4273ff00');
      for(const y of [15,41]){
        c.fillStyle='#b3e3ff';
        c.fillRect(x,y,20,21);
        c.fillStyle='#ffffff';
        c.fillRect(x+2,y+3,16,15);
      }
    }
  });
}

function grid(){
  return paint(256,256,c=>{
    c.strokeStyle='#c3eaff45';
    c.lineWidth=2;
    c.beginPath();
    for(let i=-1;i<=4;i++){
      c.moveTo(i*64,-1);c.lineTo(i*64+64,257);
      c.moveTo(i*64,257);c.lineTo(i*64+64,-1);
    }
    c.stroke();
  });
}

function perimeter(scene,path){
  const rail=sweep(scene,path,null,1);
  const team=y=>y<0?BLUE:ORANGE;
  const shade=y=>y<0?'#164c76':'#8e4528';
  const deep=y=>y<0?'#0b263f':'#481f18';
  // Concave lower rail, then the colored dasher and transparent high fence.
  const ramp=256;
  for(let i=0;i<10;i++){
    const a=i*Math.PI/20,b=(i+1)*Math.PI/20;
    rail.band(ramp*(Math.sin(a)-1),ramp*(1-Math.cos(a)),
      ramp*(Math.sin(b)-1),ramp*(1-Math.cos(b)),i===2?team:i<2?'#14313a':i===3?shade:deep,
      i===2?team:i<2?'#14313a':deep,true);
  }
  rail.band(0,256,0,276,team,team,true);
  rail.band(0,276,0,440,deep,shade,true);
  rail.band(0,440,0,452,'#daf1ff','#dbf6ff',true);
  rail.band(0,452,0,475,team,team,true);
  rail.band(0,BAR,0,BAR+12,team);
  rail.band(0,1970,0,1990,team);
  rail.band(0,1990,0,2044,'#1c3148','#081b30');
  const fence=sweep(scene,path,grid(),13,true);
  fence.band(0,475,0,BAR,'#536d87','#536d87',true);
  fence.band(0,BAR+12,0,1970,'#47647e');
  fence.build();
  // A recessed apron behind the goal allows a low camera to see the nets.
  rail.band(0,-2,1100,-2,'#0b1722','#142231');
  rail.band(1100,-3,1100,202,'#0f1b2a','#2a4561');
  const fans=sweep(scene,path,seating(),7);
  const lights=sweep(scene,path,floodlights(),20);
  for(const [r,z,tone] of [[1100,202,'#d2e4f5'],[2090,1162,'#a3bdde'],[3150,2190,'#7891b0']]){
    rail.band(r,z,r,z+25,team);
    fans.band(r,z+25,r+1030,z+695,tone);
    rail.band(r+1030,z+695,r+1030,z+804,'#112235','#071222');
    rail.band(r+1030,z+804,r+860,z+834,'#0a1527','#48657a');
    rail.band(r+860,z+834,r+860,z+856,team);
    rail.band(r+860,z+856,r+860,z+875,'#bfe9ff');
    rail.band(r+860,z+875,r+860,z+916,shade,'#0e243d');
    rail.band(r+860,z+916,r+1110,z+916,'#2a4261','#071425');
    rail.band(r+1110,z+916,r+1110,z+1040,'#0f2238');
  }
  fans.build();
  rail.band(4270,3180,4380,3800,'#162743','#0b182d');
  rail.band(4380,3800,2160,3410,'#102038','#344b69');
  rail.band(2160,3410,2160,3430,'#9cddff');
  lights.band(2160,3430,2150,3870,'#ffffff');
  lights.build();
  rail.band(2150,3870,2150,3898,'#a7eaff');
  rail.band(2150,3898,2320,4050,'#45617c','#0c192c');
  rail.build();
}

function gates(scene){
  const netMap=paint(128,128,c=>{
    c.strokeStyle='#deebffac';
    c.lineWidth=3;
    c.strokeRect(0,0,128,128);
  });
  const net=new THREE.MeshBasicMaterial({map:netMap,side:THREE.DoubleSide,transparent:true,depthWrite:false});
  net.forceSinglePass=true;
  const panels=[],rims={};
  function panel(w,h,x,y,z,rx=0,ry=0){
    const piece=new THREE.PlaneGeometry(w,h);
    const uv=piece.getAttribute('uv');
    for(let i=0;i<uv.count;i++)uv.setXY(i,uv.getX(i)*w/84,uv.getY(i)*h/84);
    panels.push(piece.rotateX(rx).rotateY(ry).translate(x,y,z));
  }
  // Merge each finish into one static mesh across both nets.
  function bar(a,b,r,color){
    const axis=b.clone().sub(a);
    const part=new THREE.CylinderGeometry(r,r,axis.length()+2,12);
    const rotation=new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0,1,0),axis.normalize());
    const middle=a.clone().lerp(b,.5);
    (rims[color]??=[]).push(part.applyQuaternion(rotation).translate(middle.x,middle.y,middle.z));
  }
  for(const side of [-1,1]){
    const y=side*Y,back=side*(Y+DEPTH),mid=(y+back)/2;
    const color=side<0?BLUE:ORANGE;
    const front=side<0?'#80daff':'#ffd096';
    const point=(x,y,z)=>new THREE.Vector3(x,y,z);
    const floor=new THREE.Mesh(new THREE.PlaneGeometry(2*POST,DEPTH),
      new THREE.MeshBasicMaterial({color:side<0?'#124477':'#74391f'}));
    floor.position.set(0,mid,0);
    scene.add(floor);
    panel(2*POST,BAR,0,back,BAR/2,Math.PI/2);
    panel(2*POST,DEPTH,0,mid,BAR);
    for(const s of [-1,1]){
      const x=s*POST;
      panel(BAR,DEPTH,x,mid,BAR/2,0,Math.PI/2);
      bar(point(x,y,0),point(x,y,BAR),31,front);
      bar(point(x,back,0),point(x,back,BAR),21,color);
      bar(point(x,y,BAR),point(x,back,BAR),20,color);
      bar(point(x,y,10),point(x,back,10),14,color);
    }
    bar(point(-POST,y,BAR),point(POST,y,BAR),31,front);
    bar(point(-POST,back,BAR),point(POST,back,BAR),20,color);
    bar(point(-POST,back,16),point(POST,back,16),17,color);
    // A soft team-color wash on the backboard, above the crossbar.
    const wash=paint(512,128,c=>{
      c.translate(256,64);
      c.scale(1,.21);
      glow(c,0,0,252,color+'7c',color+'00');
    });
    const halo=new THREE.Mesh(new THREE.PlaneGeometry(2*POST+420,480),
      new THREE.MeshBasicMaterial({map:wash,transparent:true,side:THREE.DoubleSide,depthWrite:false,
        blending:THREE.AdditiveBlending}));
    halo.rotation.x=Math.PI/2;
    halo.position.set(0,y-side*10,BAR+30);
    scene.add(halo);
  }
  for(const [color,pieces] of Object.entries(rims))
    scene.add(new THREE.Mesh(mergeGeometries(pieces),new THREE.MeshBasicMaterial({color})));
  scene.add(new THREE.Mesh(mergeGeometries(panels),net));
}

export function stadium(scene){
  scene.background=new THREE.Color('#071329');
  const horizon=paint(8,256,c=>{
    const g=c.createLinearGradient(0,0,0,256);
    g.addColorStop(0,'#060d20');
    g.addColorStop(.33,'#153457');
    g.addColorStop(.49,'#254963');
    g.addColorStop(.54,'#0c1e32');
    g.addColorStop(1,'#050d19');
    c.fillStyle=g;
    c.fillRect(0,0,8,256);
  });
  horizon.wrapT=THREE.ClampToEdgeWrapping;
  const sky=new THREE.Mesh(new THREE.SphereGeometry(22000,48,24),
    new THREE.MeshBasicMaterial({map:horizon,side:THREE.BackSide,depthWrite:false}));
  sky.rotation.x=Math.PI/2;
  sky.renderOrder=-10;
  scene.add(sky);

  const path=outline(),shape=new THREE.Shape(path.map(p=>new THREE.Vector2(p.x,p.y)));
  const floor=new THREE.ShapeGeometry(shape),uv=floor.getAttribute('uv');
  for(let i=0;i<uv.count;i++)uv.setXY(i,.5+uv.getX(i)/(2*X),.5+uv.getY(i)/(2*Y));
  scene.add(new THREE.Mesh(floor,new THREE.MeshBasicMaterial({map:pitchMap()})));
  perimeter(scene,path);
  gates(scene);

  // Three broad sources keep the ball, paint and car silhouettes readable
  // in both attack directions without shadow maps in the dashboard.
  const fill=new THREE.HemisphereLight(0xd9ebff,0x6e9a9a,1.52);
  fill.position.set(0,0,1);
  const key=new THREE.DirectionalLight(0xfff5df,2.12);
  key.position.set(3200,-2300,6800);
  const rim=new THREE.DirectionalLight(0x9dcfff,1.24);
  rim.position.set(-4500,3800,3250);
  scene.add(fill,key,rim);
}
