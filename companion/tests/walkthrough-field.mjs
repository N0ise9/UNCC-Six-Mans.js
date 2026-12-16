import assert from "node:assert/strict";
import test from "node:test";
import { defaultCamera, frameCamera, observedFrame, paintField, rotateCamera }
  from "../cloudflare/public/companion-assets/walkthrough-field.mjs";

const players=new Map([
  ["me",{team:0,name:"Finisher",linked:true}],
  ["away",{team:1,name:"Private guest",linked:false}],
]);
const frame=(t,y)=>({t,ball:[0,y+350,93],cars:[{id:"me",p:[0,y,17]},{id:"away",p:[1800,3500,17]}]});
const game={frames:[frame(0,-2100),frame(1000,-1450),frame(2000,-800)],events:[],pads:[],sampleMs:1000};
const preview={point:{playerId:"me"},option:{
  contactAt:1500,target:{label:"Ball after the touch",p:[1200,1600,360]},
  path:[
    {t:1000,car:[0,-1450,17],ball:[0,-1100,93]},
    {t:1500,car:[0,-800,17],ball:[0,-650,93]},
    {t:2000,car:[0,0,17],ball:[1200,1600,360]},
  ],
}};

// Record canvas commands without requiring a browser, GPU or system fonts.
function draw({time=1000,clip=game,overlay,camera,width=530,roster=players}={}) {
  const strokes=[],labels=[],noop=()=>{};
  const context={
    setTransform:noop,clearRect:noop,save:noop,restore:noop,clip:noop,
    beginPath:noop,moveTo:noop,lineTo:noop,closePath:noop,fill:noop,
    arc:noop,rect:noop,ellipse:noop,fillRect:noop,
    setLineDash(v){this.dash=v;},
    stroke(){strokes.push({color:this.strokeStyle,dashed:!!this.dash?.length,width:this.lineWidth});},
    measureText(value){return {width:value.length*6};},
    fillText(value,x,y){
      assert.ok(x>=0 && x<canvas.clientWidth && y>=0 && y<canvas.clientHeight);
      labels.push(value);
    },
  };
  const canvas={clientWidth:width,clientHeight:Math.round(width/1.53),getContext:()=>context};
  const current=observedFrame(clip.frames,time,roster,clip.sampleMs);
  paintField(canvas,camera,clip,roster,current,time,overlay,"me");
  const trails=strokes.filter(s=>s.width===2.2 && !s.dashed);
  return {labels,trails,dashes:new Set(strokes.filter(s=>s.dashed).map(s=>s.color))};
}

test("both maps separate the proposed car and ball, including the paused contact time",()=>{
  for (const width of [310,530]) for (const camera of [null,frameCamera(preview)]) {
    const start=draw({overlay:preview,camera,width});
    assert.ok(start.dashes.has("#c8f363") && start.dashes.has("#d7aeff"));
    assert.ok(start.labels.includes("Finisher") && !start.labels.includes("Private guest"));
    assert.ok(start.labels.includes("Preview  0.0 / 1.0 s") && start.labels.includes("Touch +0.5 s"));
    const end=draw({overlay:preview,camera,width,time:2000});
    assert.ok(end.labels.includes("Preview  1.0 / 1.0 s"));
    assert.ok(end.labels.includes("Ball after the touch"));
  }
  for (const contactAt of [undefined,999,2001]) {
    const overlay={...preview,option:{...preview.option,contactAt}};
    assert.ok(!draw({overlay}).labels.some(text=>text.startsWith("Touch")));
  }
});

test("static references keep the car and target in the orbit view without fabricating a route",()=>{
  const overlay={point:preview.point,option:{path:[],target:{label:"Cover",p:[1200,-4300,17]}}};
  assert.deepEqual(frameCamera(null),defaultCamera());
  const camera=frameCamera(overlay,game.frames[1]);
  assert.ok(camera.zoom>1 && camera.zoom<=2.5);
  const center=[...camera.center];
  rotateCamera(camera,45,15);
  assert.deepEqual(camera.center,center);
  const {dashes,labels}=draw({overlay,camera,width:310});
  assert.equal(dashes.size,0);
  assert.deepEqual(labels,["Finisher","Cover"]);
});

test("recorded motion trails end at the playhead and stop at gaps, resets or loss of identity",()=>{
  assert.equal(draw({time:0}).trails.length,0);
  assert.deepEqual(draw().trails.map(s=>s.color),["#74c9ff","#fff1cb"]);
  assert.equal(draw({time:2000}).trails.length,4);
  for (const label of ["Kickoff","Blue goal","Demolition","Pause","Play resumed","Countdown"]) {
    const clip={...game,events:[{t:900,label}]};
    assert.equal(draw({clip}).trails.length,0);
    assert.equal(draw({clip,time:2000}).trails.length,2);
  }
  for (const prior of [{...game.frames[0],cut:true},frame(0,4600),{...game.frames[0],cars:[]},frame(-900,-2000)]) {
    assert.equal(draw({clip:{...game,frames:[prior,game.frames[1]]}}).trails.length,0);
  }
  const roster=new Map(players).set("me",{...players.get("me"),tracked:false});
  assert.equal(draw({roster}).trails.length,0);
});
