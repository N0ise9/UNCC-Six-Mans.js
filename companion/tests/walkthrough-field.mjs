import assert from "node:assert/strict";
import test from "node:test";
import { defaultCamera, frameCamera, observedFrame, paintField, rotateCamera }
  from "../cloudflare/public/companion-assets/walkthrough-field.mjs";
import { forecastOptions } from "../cloudflare/public/companion-assets/walkthrough-flight.mjs";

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
function draw({time=1000,clip=game,overlay,camera,width=530,height=Math.round(width/1.53),roster=players}={}) {
  const strokes=[],labels=[],dots=[],cars=[],noop=()=>{};
  const context={
    setTransform:noop,clearRect:noop,save:noop,restore:noop,clip:noop,
    beginPath:noop,moveTo:noop,lineTo:noop,closePath:noop,fill:noop,
    arc(x,y,r){dots.push({x,y,r});},
    rect(x,y,w,h){cars.push({x:x+w/2,y:y+h/2,w});},
    ellipse:noop,fillRect:noop,
    setLineDash(v){this.dash=v;},
    stroke(){strokes.push({color:this.strokeStyle,dashed:!!this.dash?.length,width:this.lineWidth});},
    measureText(value){return {width:value.length*6};},
    fillText(value,x,y){
      assert.ok(x>=0 && x<canvas.clientWidth && y>=0 && y<canvas.clientHeight);
      labels.push(value);
    },
  };
  const canvas={clientWidth:width,clientHeight:height,getContext:()=>context};
  const current=observedFrame(clip.frames,time,roster,clip.sampleMs);
  paintField(canvas,camera,clip,roster,current,time,overlay,"me");
  const trails=strokes.filter(s=>s.width===2.2 && !s.dashed);
  return {labels,trails,dots,cars,font:context.font,dashes:new Set(strokes.filter(s=>s.dashed).map(s=>s.color))};
}

test("portrait overhead uses the long edge for the goals and enlarges the same recorded play",()=>{
  const clip={...game,frames:[{t:1000,ball:[0,6000,93],cars:[{id:"me",p:[0,-6000,17]}]}]};
  const small=draw({clip,width:332,height:236}),phone=draw({clip,width:332,height:460});
  const desktop=draw({clip,width:980,height:534});
  assert.equal(small.dots[0].y,small.cars[0].y);
  assert.equal(phone.dots[0].x,phone.cars[0].x);
  assert.ok(phone.cars[0].y-phone.dots[0].y>1.3*(small.dots[0].x-small.cars[0].x));
  assert.ok(desktop.cars[0].w>small.cars[0].w && desktop.dots[0].r>small.dots[0].r);
  assert.ok(parseInt(desktop.font.split(" ")[1])>parseInt(small.font.split(" ")[1]));
});

test("the 3D camera fits the goals and aerials at different viewport sizes and orbits",()=>{
  const ends=[[-892,6000,642],[892,-6000,0],[4096,3968,2044],[-4096,-3968,2044],[2944,-5120,2044]];
  for (const [width,height] of [[320,225],[344,362],[535,390],[962,454]]) {
    const camera=defaultCamera();
    for (const [dx,dy] of [[0,0],[130,60],[-420,-145]]) {
      rotateCamera(camera,dx,dy);
      for (const ball of ends) {
        const clip={...game,frames:[{t:1000,ball,cars:[]}]};
        const [{x,y,r}]=draw({clip,camera,width,height}).dots;
        assert.ok(x>=r && y>=r && x+r<=width && y+r<=height);
      }
    }
  }
});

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

const flight={
  source:"estimated",cue:"Get there before the bounce.",
  path:[{t:0,p:[0,-1100,93]},{t:500,p:[1000,0,250]},{t:1000,p:[2000,1100,93]},{t:1600,p:[3200,2410,180]}],
  bounces:[{t:1000,p:[2000,1100,93],surface:"ground"}],
  meet:{t:500,p:[1000,0,250],who:"you"},
  play:{label:"Cut wide",contactAt:500,
    path:[{t:500,p:[1000,0,250]},{t:1600,p:[-600,1800,630]}],
    car:[{t:0,p:[0,-1450,17]},{t:500,p:[850,-90,150]},{t:1200,p:[900,600,17]}]},
};
test("the projected ball keeps its approach, branches exactly at contact and outlasts a shorter car path",()=>{
  const [play,free]=forecastOptions({t:1000,forecast:flight});
  assert.equal(play.flight.estimated,true);
  assert.equal(play.contactAt,1500);
  assert.deepEqual(play.path.map(s=>s.t),[1000,1500,2200,2600]);
  assert.deepEqual(play.path[0].ball,free.path[0].ball);
  assert.deepEqual(play.path[1].ball,free.path[1].ball);
  assert.equal(play.path.at(-1).car,null);
  assert.notDeepEqual(play.path.at(-1).ball,free.path.at(-1).ball);
  assert.deepEqual(free.flight.marks.map(m=>[m.t,m.label]),[[500,"You"],[1000,"Ground"]]);
  assert.deepEqual(play.flight.marks,[]);
  const [blue]=forecastOptions({t:1000,forecast:flight},0);
  assert.match(blue.outcome,/18 m upfield/);
  const reversed={...flight,play:{...flight.play,path:flight.play.path.map(({p:[x,y,z],t})=>({t,p:[x,-y,z]}))}};
  assert.equal(forecastOptions({t:1000,forecast:reversed},1)[0].outcome,blue.outcome);
  const withGoal={...flight,goal:{t:1590,p:[0,5213,95],side:1}};
  assert.equal(forecastOptions({t:0,forecast:withGoal})[1].flight.marks.at(-1).label,"Possible goal");
});

test("the same model clock drives both views with the recording held at the moment of the decision",()=>{
  const point={playerId:"me",t:1000,forecast:flight};
  const [play,free]=forecastOptions(point);
  for (const option of [play,free]) for (const camera of [null,frameCamera({point,option},game.frames[1])]) {
    const initial=draw({overlay:{point,option,clock:1000},camera,width:750});
    const later=draw({overlay:{point,option,clock:1500},camera,width:750});
    assert.deepEqual(initial.cars.slice(0,2),later.cars.slice(0,2),"recorded cars remain still");
    assert.notDeepEqual(initial.dots.at(-1),later.dots.at(-1),"projected ball moved");
    assert.ok(later.labels.includes(option===play ? "Simulation  +0.5 s" : "No touch  +0.5 s"));
    assert.ok(later.labels.includes(option===play ? "Touch +0.5 s" : "You +0.5 s"));
    assert.equal(later.dashes.has("#c8f363"),option===play);
    assert.equal(later.labels.includes("Ground +1 s"),option===free);
    assert.ok(!later.labels.includes("Private guest"));
  }
});

test("timed jumps follow the car on both maps and never appear on the untouched line",()=>{
  for (const launchAt of [0,250,750,undefined]) {
    const point={playerId:"me",t:1000,forecast:{...flight,play:{...flight.play,launchAt}}};
    const [option,free]=forecastOptions(point);
    assert.ok(!free.flight.marks.some(m=>m.kind==="launch"));
    const launch=option.flight.marks.find(m=>m.kind==="launch");
    if (launchAt!==0 && launchAt!==250) {assert.equal(launch,undefined);continue;}
    assert.equal(launch.t,launchAt);
    const step=option.path.find(s=>s.t===1000+launchAt);
    assert.deepEqual(launch.p,step.car);
    assert.notDeepEqual(launch.p,step.ball);
    for (const camera of [null,frameCamera({point,option})]) {
      const map=draw({overlay:{point,option,clock:step.t},camera,width:780});
      assert.ok(map.labels.includes("Jump +"+launchAt/1000+" s"));
    }
  }
});

test("malformed forecasts and older walkthroughs cannot introduce a bad overlay",()=>{
  assert.deepEqual(forecastOptions(null),[]);
  assert.deepEqual(forecastOptions({t:0}),[]);
  for (const path of [null,[],[null,null],flight.path.slice(1),flight.path.toReversed(),
    [...flight.path,{t:3001,p:[0,4000,100]}],[flight.path[0],{t:900,p:[100,600,null]}]])
    assert.deepEqual(forecastOptions({t:20,forecast:{...flight,path}}),[]);
  for (const play of [null,{...flight.play,car:[]},{...flight.play,contactAt:1400},{...flight.play,contactAt:320}]) {
    const options=forecastOptions({t:20,forecast:{...flight,play}});
    assert.equal(options.length,1);
    assert.ok(options[0].flight.untouched);
  }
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
