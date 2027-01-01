import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { pathToFileURL } from "node:url";
import { promisify } from "node:util";

const browser = [
  process.env.CHROME_BIN,
  path.join(process.env.ProgramFiles || "", "Google/Chrome/Application/chrome.exe"),
  "/usr/bin/chromium",
  "/usr/bin/google-chrome",
].find(bin => bin && existsSync(bin));

// The dashboard only sees synthetic files and a mocked loopback API.
function fixture() {
  const totals = { games: 6, decisions: 100, goalsFor: 2, goalsAgainst: 4, touches: 8, shots: 2, saves: 0, ownGoalTouches: 0 };
  const match = {
    phase: "learning", active: true, stage: 7, generation: 500,
    play: { phase: "playing", generation: 321, controlMode: "learner", autonomous: false },
    freedom: { foundationGeneration: 253, updates: 247, totals, autonomous: { ready: true, updates: 200, totals } },
  };
  window.STUDY = {
    updated: new Date().toISOString(), live: [], models: [], replays: [],
    practice: {
      modes: [], library: 0, local: 0, training: null, matches: null, validated: null,
      watching: true, continuous: true, academy: { suite: { completed: [], lessons: [] } }, match,
    },
  };
  if (window.calls) return;
  window.endpoint = { port: 41111, token: "11111111-2222-4333-8444-555555555555" };
  window.endpointReads = 0;
  window.calls = [];
  window.traces = { training: null, lan: null };
  window.fetch = async (url, options) => {
    if (new URL(url).pathname === "/resources") return { ok:true, json:async () => ({ sampledAt:Date.now() }) };
    const source = new URL(url).pathname.split("/").pop();
    window.calls.push({ url, options, endpoint: window.endpoint });
    if (window.offline) throw Error("Offline fixture");
    const sample = structuredClone(window.traces[source]);
    if (source === "lan" && window.streamStart) {
      // The publisher advances independently of the browser polling rate.
      const tick = Math.floor((Date.now() - window.streamStart) * 15 / 1000);
      sample.updated = window.streamStart + Math.floor(tick * 1000 / 15);
      sample.frames.forEach((frame, i) => {
        frame.tick = tick + i;
        frame.read[0] = (tick + i) % 100;
      });
    }
    return { ok: true, json: async () => ({ sample }) };
  };
}

function sample(source, generation, age = 0) {
  const lan = source === "lan";
  return {
    version: 1, source, generation, driver: lan ? "assisted" : "autonomous", rival: lan ? "LAN" : "Nexto",
    side: 0, mode: 1, updated: Date.now() - age,
    frames: Array.from({ length: lan ? 6 : 60 }, (_, i) => ({
      tick: i * 3, clock: 290 - i / 5, score: [1, 2], inputs: Array(882).fill(i),
      h1: Array(96).fill(i - 30), h2: Array(96).fill(80 - i),
      action: [.8, -.2, 0, 0, 0, 0, i % 2, 0], policy: [.7, -.1, 0, 0, 0, .1, .7, .3],
      value: -.3, reward: lan ? null : .02, ball: [1200, 20 * i, 100, 0, 100, 0],
      cars: [[0, 1000, -2400 + 40 * i, 1, 1.5, 0], [1, 1500, 3000, 17, -1.5, 0]],
      path: [[1200, 20 * i + 20, 100]], read: [42, 1200, 1.1, 1.4, 0, 0, 0],
    })),
  };
}

async function verify(trace) {
  const $ = id => document.getElementById(id);
  const visible = id => $(id)?.getClientRects().length > 0;
  const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
  const check = (ok, reason) => { if (!ok) throw Error(reason); };
  async function until(ready, reason) {
    for (let i = 0; i < 100 && !ready(); i++) await wait(50);
    check(ready(), reason + " / " + $("brainStatus").textContent);
  }
  const generation = n => visible("brainGeneration") && $("brainGeneration").textContent.includes(String(n));
  const status = text => $("brainStatus").textContent.includes(text);
  const layout = () => check(document.documentElement.scrollWidth <= innerWidth + 1, "Overflow at " + innerWidth);
  // Rotate the physical scene by half a turn for Orange. In a team-relative
  // view the same car noses, ball and projected endpoint must occupy the
  // same pixels on both sides. Both teams attack right, with left at the top.
  function pitchTrace(source, gen, side) {
    const data = trace(source, gen), d = side ? -1 : 1;
    data.side = side;
    for (const { cars } of data.frames) {
      cars[0][0] = side;
      cars[1][0] = 1 - side;
    }
    Object.assign(data.frames.at(source === "training" ? 0 : -1), {
      cars: [[side, d * 1000, -d * 2000, 17, side * Math.PI, 0],
        [1 - side, -d * 1000, d * 2000, 17, d * Math.PI / 2, 0]],
      ball: [d * 2000, d * 1000, 100, -d * 2000, d * 1000, 0],
      path: Array.from({ length: 10 }, (_, i) => [d * (1600 - 400 * i), d * (1200 + 200 * i), 100]),
    });
    return data;
  }
  function checkPitch(team) {
    const ctx = $("brainField").getContext("2d");
    const pixel = (x, y) => ctx.getImageData(x, y, 1, 1).data;
    const mint = ([r, g, b]) => r < 160 && g > 190 && b > 145;
    const orange = ([r, g, b]) => r > 200 && g > 120 && b < 160;
    const blue = ([r, g, b]) => r < 160 && g > 160 && b > 230;
    const [own,rival] = team === "Blue" ? [blue,orange] : [orange,blue];
    const white = ([r, g, b]) => Math.min(r, g, b) > 210;
    check(own(pixel(13, 407)) && rival(pixel(1067, 407)), team + " should defend its own color on the left");
    check($("brainRival").textContent.includes(team + " attacks →") &&
      $("brainTeam").className === (team === "Blue" ? "blue" : "amber"), team + " legend disagreed with field");
    check(mint(pixel(354, 314)), team + " car should be above midfield");
    check(mint(pixel(354, 298)) && !mint(pixel(354, 330)), team + " nose should point up");
    check(rival(pixel(742, 500)) && !rival(pixel(710, 500)), team + " rival should point right");
    check(white(pixel(633, 221)), team + " ball should be in the upper right");
    check(white(pixel(829, 593)), team + " forecast should end in the lower right");
  }
  try {
    await wait(1300);
    check(visible("brainView") && !visible("brainPanel") && !window.calls.length, "Polled outside Brain");
    $("brainView").click();
    await until(() => window.calls.length && status("Waiting for training"), "Waiting state");
    check(!visible("matchPanel") && visible("brainPanel") && !visible("academy"), "Mixed tabs");
    window.traces.training = pitchTrace("training", 499, 0);
    const initial = window.traces.training;
    Object.assign(initial, { leagueUpdate: 499, precision: true, contactCredit: true });
    initial.frames[0].read[0] = 0;
    initial.frames[0].action[6] = 1;
    initial.frames[0].boost = { mid: 1, burn: false, pickup: 0, end: 0 };
    initial.frames[1].read[0] = 0;
    initial.frames[1].action[6] = 0;
    initial.frames[1].boost = { mid: 1, burn: true, pickup: 12, end: 11.2 };
    initial.frames[1].credits = [.0205, ...Array(25).fill(0), -.0005];
    initial.frames[2].read[0] = .3;
    initial.frames[2].boost = { mid: 0, burn: true, pickup: 0, end: 0 };
    initial.frames[2].credits = [.021, ...Array(24).fill(0), -.001];
    await until(() => generation(499) && visible("brainField") && visible("brainLayer1") &&
      status("Following league training"), "Missing training trace");
    check(visible("brainRewardBox") && $("brainDriver").textContent.includes("Autonomous") &&
      $("brainAxes").textContent.includes("+0.800") && $("brainReward").textContent.includes("+0.02"),
      "Wrong simulation reward or controls");
    layout();
    $("brainPause").click();
    const scrub = $("brainScrub");
    const seek = value => {
      scrub.value = value;
      scrub.dispatchEvent(new Event("input", { bubbles: true }));
    };
    check(!scrub.disabled && Number(scrub.max) > 0, "Scrubber disabled");
    seek(scrub.min);
    await wait(100);
    checkPitch("Blue");
    const boost = text => $("brainBoost").textContent.includes(text);
    check($("brainButtons").textContent.includes("Boost inputOn") && boost("No boost used") &&
      boost("Empty tank"), "An empty request appeared to spend boost");
    seek(1);
    check($("brainButtons").textContent.includes("Boost inputOff") && boost("Button on at midpoint") &&
      boost("Boost used") && boost("Picked up 12%") && boost("Tank 0% → 11.2%") &&
      $("brainRewardNote").textContent.includes("Wasted boost"), "Missing midpoint boost or pickup");
    const ordered = $("brainOrdered"), block = $("brainBlock");
    const key = key => block.dispatchEvent(new KeyboardEvent("keydown", { key, bubbles:true, cancelable:true }));
    const reading = text => $("brainBlockRead").textContent.includes(text);
    ordered.click();
    check(ordered.textContent.trim() === "Full map" && ordered.getAttribute("aria-pressed") === "true" &&
      $("brainMaps").getAttribute("aria-pressed") === "false" && !visible("brainLinked") &&
      visible("brainWhole") && visible("brainBlock") && $("brainWhole").querySelectorAll("canvas").length === 1 &&
      /sampled/i.test($("brainWhole").textContent) &&
      $("brainBlockCount").textContent.replace(/[,\s]/g,"").includes(String(882+96+96+1+8+8)),
      "Legacy ordered map should show only sampled activity");
    check(scrub.value === "1" && status("Paused"), "Full map changed the paused frame");
    block.focus();
    key("Home");
    check(document.activeElement === block && reading("Input 1") && reading("Car X"), "Full map lost the first input");
    key("Enter");
    check(reading("Pinned"), "Full map input could not be pinned with Enter");
    const firstReading = $("brainBlockRead").textContent;
    $("brainNext").click();
    check(scrub.value === "2" && reading("Pinned") && reading("Car X") &&
      $("brainBlockRead").textContent !== firstReading, "Stepping lost the selection or froze its value");
    block.focus();
    key("Escape");
    check(!reading("Pinned"), "Escape did not unpin the full map");
    key("End");
    check(reading("Powerslide"), "Last sampled cell was not the final control");
    layout();
    $("brainConnections").click();
    check(!visible("brainWhole") && visible("brainLinked") && ordered.getAttribute("aria-pressed") === "false",
      "Linked view retained the full map");
    $("brainMaps").click();
    check(!visible("brainWhole") && visible("brainLayer1") && scrub.value === "2" && status("Paused"),
      "Returning to activity maps disturbed sampled playback");
    layout();
    seek(2);
    check(boost("Button off at midpoint") && boost("Boost used") && $("brainFuel").textContent === "0.3%" &&
      $("brainRewardNote").textContent.includes("Idle in net"), "Lost latched boost or legacy reward");
    seek(0);
    const canvas = $("brainLayer1");
    const hoverFirstUnit = () => {
      const box = canvas.getBoundingClientRect();
      canvas.dispatchEvent(new PointerEvent("pointermove", { clientX: box.left + 3, clientY: box.top + 3 }));
    };
    hoverFirstUnit();
    check($("brainInspect").textContent.includes("-0.30"), "Wrong first hidden unit");
    canvas.click();
    canvas.dispatchEvent(new PointerEvent("pointerleave"));
    check($("brainInspect").textContent.includes("Pinned"), "Neuron selection lost");
    $("brainNext").click();
    check(scrub.value === "1" && $("brainInspect").textContent.includes("-0.29"),
      "Step lost the inspected unit");
    $("brainPrev").click();
    check(scrub.value === "0" && $("brainInspect").textContent.includes("-0.30"), "Failed to step back");
    hoverFirstUnit();
    canvas.click();
    check(!$("brainInspect").textContent.includes("Pinned"), "Could not release the inspected unit");
    const inputs = $("brainInputs").getBoundingClientRect();
    $("brainInputs").dispatchEvent(new PointerEvent("pointermove", { clientX: inputs.left+1, clientY: inputs.top+1 }));
    check($("brainInspect").textContent.includes("Car X"), "Missing input group label");
    const image = id => $(id).toDataURL();
    const field = image("brainField"), layer = image("brainLayer1");
    seek(scrub.max);
    await until(() => field !== image("brainField") && layer !== image("brainLayer1"), "Scrub left stale canvases");
    window.traces.training = trace("training", 500);
    await wait(1500);
    check(generation(499) && scrub.value === scrub.max && status("Paused"), "Paused trace replaced by refresh");
    $("brainPause").click();
    await until(() => generation(500), "Failed to resume training feed");
    check(boost("Input only") && boost("unavailable for this clip"), "Legacy clip claimed to measure boost");
    // At 2x this clip lasts six seconds. The feed can publish multiple
    // updates while the viewer is still watching the first one.
    window.traces.training = trace("training", 501);
    await wait(1250);
    check(generation(500) && Number(scrub.value) > 5, "A training poll restarted the current clip");
    window.traces.training = trace("training", 502);
    await wait(1200);
    check(generation(500) && Number(scrub.value) > 20, "Newer trace interrupted playback");
    $("brainPause").click();
    const held = scrub.value;
    await wait(1150);
    check(generation(500) && scrub.value === held, "Queued training replaced paused playback");
    $("brainPause").click();
    await until(() => generation(500) && scrub.value === scrub.max, "Last training frame was skipped");
    await until(() => generation(502), "Did not start the newest queued training after the final frame");
    check(Number(scrub.value) <= 1, "Next training did not begin at its start");
    $("brainLan").click();
    await until(() => status("Waiting for LAN"), "Training trace carried over to LAN");
    window.traces.lan = trace("lan", 321, 600000);
    await until(() => status("Last sample"), "Stale LAN feed looked live");
    const mixed = pitchTrace("lan", 320, 1);
    mixed.teamSizes = [2, 1];
    mixed.mode = 2;
    for (const frame of mixed.frames) frame.cars.push([0, 2500, 2400, 17, 0, 0]);
    window.traces.lan = mixed;
    await until(() => generation(320) && status("Live LAN"), "Missing uneven LAN field");
    check($("brainRival").textContent.includes("2 Blue vs 1 Orange on LAN") &&
      !$("brainSituation").textContent.includes(" man") && !/balanced|bot-only/.test($("brainHelp").textContent),
      "Uneven LAN game mislabeled or solo driver given a team role");
    window.traces.lan = pitchTrace("lan", 321, 1);
    await until(() => generation(321) && status("Live LAN") &&
      $("brainDriver").textContent.includes("Assisted"), "Missing LAN driver");
    check(!visible("brainRewardBox") && scrub.value === scrub.max, "LAN showed a reward or old frame");
    check(boost("LAN reports button presses only") && !boost("Boost used"), "LAN invented a measured burn");
    checkPitch("Orange");
    layout();
    // Count distinct decisions that actually make it to the viewer.
    const frames = new Set(), fuel = $("brainFuel"), loads = window.endpointReads;
    const observer = new MutationObserver(() => frames.add(fuel.textContent));
    observer.observe(fuel, { childList: true });
    window.streamStart = Date.now();
    await wait(1190); // From tick zero through tick 17, before tick 18 at 1200 ms.
    observer.disconnect();
    check(frames.size >= 16 && frames.size <= 18, "Displayed " + frames.size + " of 18 LAN decisions");
    check(/\d+\s*ms ago/.test($("brainAge").textContent), "Missing millisecond sample age");
    check(window.endpointReads === loads, "Repeatedly reloaded the token during live LAN playback");
    window.offline = true;
    await until(() => status("Feed offline") && generation(321), "Lost last known LAN trace");
    window.endpoint = { port: 41112, token: "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee" };
    window.offline = false;
    await until(() => status("Live LAN"), "Failed to reconnect to a restarted watcher");
    check(window.endpointReads > loads, "Reused an expired dashboard token");
    $("autoRefresh").click();
    check(!$("autoRefresh").checked, "Failed to disable automatic refresh");
    $("brainTraining").click();
    await until(() => generation(502), "Failed to return to training");
    const stopped = window.calls.length;
    await wait(2300);
    check(window.calls.length === stopped, "Kept polling after opting out of refresh");
    window.traces.training = trace("training", 503);
    $("refresh").click();
    await wait(200);
    check(generation(502), "Manual refresh interrupted a training clip");
    await until(() => generation(503), "Manual refresh did not read the feed");
    const manual = window.calls.length;
    $("autoRefresh").click();
    await until(() => window.calls.length > manual, "No requests after re-enabling refresh");
    $("matchView").click();
    await wait(200);
    const count = window.calls.length;
    await wait(2200);
    check(!visible("brainPanel") && visible("matchPanel") && window.calls.length === count, "Hidden feed kept polling");
    for (const { url, options, endpoint } of window.calls) {
      check(["training", "lan"].some(name => url === "http://127.0.0.1:" + endpoint.port + "/brain/" + name) &&
        options.method === "POST" && options.headers["X-Norm-Token"] === endpoint.token &&
        !options.body && options.credentials === "omit" && options.redirect === "error", "Unexpected dashboard command");
    }
    document.body.dataset.result = "pass";
  } catch (error) {
    document.body.dataset.result = error.message;
  }
  if (parent !== window) parent.postMessage(document.body.dataset.result, "*");
}

async function verifyPlans(trace) {
  const $ = id => document.getElementById(id);
  const visible = id => $(id)?.getClientRects().length > 0;
  const check = (ok, reason) => { if (!ok) throw Error(reason); };
  async function until(ready, reason) {
    for (let i = 0; i < 100 && !ready(); i++) await new Promise(resolve => setTimeout(resolve, 50));
    check(ready(), reason + " / " + $("brainStatus").textContent);
  }
  function forecast(source, side) {
    const data=trace(source, 120), sign=side?-1:1;
    Object.assign(data,{side,driver:"autonomous",architecture:"large",hiddenWidth:512,precision:true});
    if (source==="training") Object.assign(data,{rival:"self",leagueUpdate:119,
      shadowAudit:{version:1,origins:16,changed:9,won:6,tied:2,lost:1}});
    const activity=new Uint8Array(18262);
    for (const offset of [0,24,160]) activity.fill(255,offset,offset+4);
    const kinds=["driver","jump","slide","left","learned","learned","rise","rise"];
    data.mode=2;
    data.frames=data.frames.slice(0,3);
    data.frames.forEach((frame,i)=>{
      // Vary the first attention head and history cell between decisions.
      activity[0]=255-60*i;
      activity[4]=60*i;
      activity[288]=24*i;
      frame.network=btoa(String.fromCharCode(...activity));
      frame.planning=btoa(String.fromCharCode(...new Uint8Array(source==="training"?756:560)));
      if(source==="training")frame.memory=btoa(String.fromCharCode(...new Uint8Array(1296)));
      frame.cars=[[side,500*sign,-2000*sign,0,1,0],[1-side,-500*sign,4000*sign,0,1,0],
        [side,2200*sign,-4000*sign,17,1,0],[1-side,-2200*sign,-4000*sign,17,1,0]];
      frame.ball=[0,0,100,0,0,0];
      frame.path=[[0,500*sign,100]];
      frame.shadow={version:1,updates:818,choice:1,learned:{updates:95,groups:430,ready:true},options:kinds.map((kind,id)=>({
        kind, score:id===1 ? .1345 : id ? -.15 : 0, action:id?[1,0,0,0,0,1,0,1]:frame.action,
        ball:[[0,100,100],[sign*500,sign*1000,300],[sign*id*1000,sign*2000,700]],
        car:[[0,0,0],[0,sign*500,100],[-1000*sign,sign*2000,200]],touch:[.1,.2,.3,.4],
        forecast:{gain:id ? .1845 : 0,sigma:id ? .2 : 0,ballError:[45,160,390],carError:[22,91,181],
          others:[1,-1].map(team=>({ally:team===1,start:[2200*team*sign,-4000*sign,17],
            path:[-3600,-3300,-3000].map(y=>[2000*team*sign,y*sign,17]),error:[43,217,835]}))},
      }))};
      if(i===0 || source==="lan"){
        frame.shadow.network=btoa(String.fromCharCode(...new Uint8Array(3453).fill(44)));
        frame.shadow.interactions={version:1,updates:89,
          network:btoa(String.fromCharCode(...new Uint8Array(2304).fill(22))),
          players:[[.6,.32,.15,.08,.23,.1],[.2,.04,.31,.12,.37,.3],[.1,.01,.21,.4,.2,.4]],
          futures:[.2,.1,.3,.4].map((p,j)=>({p,path:[[0,0,93],[0,100*sign,450],[0,j*1000*sign,800]]}))};
      }
    });
    return data;
  }
  try {
    const training=window.traces.training=forecast("training",0);
    training.frames[0].midButtons=[1,1,0];
    training.frames[1].midButtons=[0,0,1];
    training.frames[1].policy[7]=1;
    const checks={training:90,origins:4,changed:2,won:2,tied:0,lost:0,rejected:26,better:3,equal:7,worse:16,missed:1,regret:.33};
    training.shadowReview={version:1,ground:checks,aerial:checks,defense:checks};
    training.frames[1].shadow.choice=0;
    training.frames[1].shadow.options[1].score=-.1;
    training.frames[1].shadow.learned={ready:false,updates:7,groups:33,minUpdates:32,minGroups:256};
    delete training.frames[2].shadow;
    window.traces.lan=forecast("lan",1);
    $("brainView").click();
    await until(()=>visible("brainAudit"),"Held-out tests missing");
    const seek = n => {
      $("brainScrub").value=n;
      $("brainScrub").dispatchEvent(new Event("input",{bubbles:true}));
    };
    const pressed=()=>[...$("brainChoices").children].findIndex(b=>b.getAttribute("aria-pressed")==="true");
    const ctx=$("brainField").getContext("2d");
    const pixel=(x,y)=>[...ctx.getImageData(x,y,1,1).data].slice(0,3).join(",");
    const gold="255,218,113", mint="121,233,196", blue="131,200,255",orange="255,180,113";
    const layout=()=>check(document.documentElement.scrollWidth<=innerWidth+1&&
      [...$("brainChoices").children].every(node=>node.scrollWidth<=node.clientWidth+1),"Play selector overflow at "+innerWidth);
    const checkLayout=(reason,full=false)=>{
      const controller=$("brainAxes").closest(".brainOutput");
      const parts=[...controller.children].filter(n=>n.getClientRects().length).map(n=>n.getBoundingClientRect());
      check(visible("brainAxes")&&visible("brainButtons")&&
        parts.every((r,i)=>!i||(r.top>=parts[i-1].bottom&&r.top-parts[i-1].bottom<30))&&
        controller.getBoundingClientRect().bottom-parts.at(-1).bottom<40,
        reason+" · Controller stretched or overlapped at "+innerWidth+" px");
      for(const id of ["brainInputs","brainHistory","brainAttention","brainEstimates"]){
        if(full&&id==="brainEstimates"){
          check(visible(id)&&$(id).closest(".brainAside"),reason+" · Lost the Full map estimates");
          continue;
        }
        check(full?!visible(id):visible(id)&&!$(id).closest(".brainGrid"),
          reason+" · Incorrect "+id+" placement at "+innerWidth+" px");
      }
      if(!full){
        const linked=visible("brainLinked");
        check($(linked?"brainLinked":"brainNetwork").contains($("brainEstimates")),
          reason+" · Missing estimates by the network outputs");
        const signals=$("brainSignals").getBoundingClientRect(),field=$("brainField").getBoundingClientRect();
        check($("brainFirst").getAttribute("aria-pressed")==="true"?signals.bottom<=field.top:signals.top>=field.bottom,
          reason+" · Signal maps did not follow the network");
      }
      layout();
    };
    const fullMap=(extras,reason)=>{
      const count=882+18262+extras+8+8,block=$("brainBlock");
      check(visible("brainWhole")&&visible("brainBlock")&&!visible("brainLinked")&&!visible("brainNetwork")&&
        $("brainOrdered").getAttribute("aria-pressed")==="true"&&
        $("brainBlockCount").textContent.replace(/[,\s]/g,"").includes(String(count)),
        reason+" · Expected "+count+" cells, saw "+$("brainBlockCount").textContent);
      block.focus();
      block.dispatchEvent(new KeyboardEvent("keydown",{key:"End",bubbles:true,cancelable:true}));
      check($("brainBlockRead").textContent.includes("Powerslide"),reason+" · Last control was displaced");
      checkLayout(reason,true);
    };
    seek(0);
    $("brainMaps").click();
    const buttons=$("brainButtons");
    check(buttons.textContent.includes("JumpOff → On · 10%")&&buttons.textContent.includes("Boost inputOff → On · 70%")&&
      buttons.textContent.includes("PowerslideOff · 30%")&&buttons.firstElementChild.classList.contains("pressed")&&
      $("brainCommandHint").textContent.includes("Training samples"),"Missing sampled midpoint press or changed model probability");
    const buttonHeight=buttons.offsetHeight;
    seek(1);
    check(buttons.textContent.includes("Boost inputOn → Off · 70%")&&buttons.textContent.includes("PowerslideOff → On · 100%")&&
      buttons.offsetHeight===buttonHeight,
      "Missing midpoint release or slide");
    seek(2);
    check(!buttons.textContent.includes("→")&&!buttons.firstElementChild.classList.contains("pressed"),"Midpoint state persisted");
    check(buttons.offsetHeight===buttonHeight,"Midpoint resized the controller at "+innerWidth+
      " from "+buttons.offsetHeight+" to "+buttonHeight+" for "+buttons.clientWidth);
    seek(0);
    check(visible("brainShadow")&&visible("brainNetwork")&&$("brainChoices").childElementCount===8&&pressed()===1&&
      $("brainPick").textContent.includes("Jump")&&$("brainChoices").children[1].textContent.includes("+0.1345")&&
      $("brainShadow").textContent.includes("Driver keeps control"),"Missing advisory ranking");
    check(pixel(726,314)===gold&&pixel(726,500)===mint,"Incorrect Blue path endpoints");
    check(pixel(261,234)===blue&&pixel(261,606)===orange,"Other car endpoints missing or mixed up");
    const purple="212,178,255";
    const rivalBranch=$("brainFutures").children[3];
    rivalBranch.click();
    check(rivalBranch.textContent==="R140%"&&pixel(834,407)===purple&&pixel(726,314)===gold,
      "Blue rival branch projection mixed up conditional and default paths");
    $("brainOthers").click();
    check(pixel(261,234)!==blue&&pixel(261,606)!==orange&&pixel(726,314)===gold&&pixel(834,407)===purple,
      "Individual paths did not toggle independently");
    $("brainOthers").click();
    check($("brainLearned").textContent.includes("430 training starts")&&$("brainGain").textContent.includes("+0.1845")&&
      $("brainGain").textContent.includes("Uncertainty 0.2")&&$("brainChoices").children[5].textContent.includes("Neural"),
      "Learned score, proposal source or uncertainty is missing");
    check($("brainTouchNone").textContent==="10%"&&$("brainTouchSelf").textContent==="20%"&&
      $("brainTouchAlly").textContent==="30%"&&$("brainTouchRival").textContent==="40%","Touch classes swapped");
    check($("brainAuditCount").textContent.includes("9 / 16")&&$("brainAuditResults").textContent.includes("6 better · 2 tied · 1 worse"),
      "Held-out totals mislabeled");
    check(visible("brainReview")&&$("brainReview").textContent.includes("All 7 alternatives")&&
      $("brainReview").textContent.includes("3 of 6 driver picks"),"Rejected alternatives counted as separate starts");
    $("brainErrors").closest("details").querySelector("summary").click();
    check(visible("brainErrors")&&$("brainDistances").textContent.includes("835")&&
      $("brainDistances").textContent.includes("T1")&&$("brainDistances").textContent.includes("R1"),
      "Missing expected position errors");
    check(visible("brainPlayInputs")&&$("brainPlayInputs").textContent.includes("Jump on")&&
      $("brainPlayHeights").textContent.includes("100 → 300 → 700")&&$("brainWorldVersion").textContent.includes("818"),
      "Missing forecast details");
    checkLayout("Activation Maps");
    const controls=$("brainAxes").textContent+$("brainButtons").textContent;
    $("brainChoices").children[7].click();
    check(!visible("brainInteractions")&&pixel(834,407)!==purple,"Preview retained conditional branch for a different pick");
    check(pressed()===7&&$("brainPreview").textContent.includes("Rise 8"),"Duplicate maneuver labels hid a distinct play");
    $("brainChoices").children[0].click();
    check($("brainGain").textContent.includes("Driver reference"),"Driver inherited another play’s gain");
    check(pressed()===0&&pixel(726,407)===gold&&pixel(726,314)!==gold&&$("brainPlayInputs").textContent.includes("Jump off")&&
      controls===$("brainAxes").textContent+$("brainButtons").textContent,"Preview changed driver controls or kept the old path");
    $("brainFollowPick").click();
    $("brainConnections").click();
    check(visible("brainLinked")&&visible("brainShadow")&&pressed()===1&&pixel(726,314)===gold&&
      $("brainScrub").value==="0","Network view reset preview or playback");
    checkLayout("Connections");
    const maps=[$("brainInputs"),$("brainHistory"),$("brainAttention").querySelector("canvas")];
    const firstCell=canvas=>canvas.getContext("2d").getImageData(3,3,1,1).data.join(",");
    const beforeStep=maps.map(firstCell);
    seek(1);
    check(maps.every((canvas,i)=>firstCell(canvas)!==beforeStep[i]),"Connections froze a live input map");
    seek(0);
    $("brainPaths").click();
    check(pixel(726,314)!==gold&&pixel(726,500)!==mint,"Path toggle ineffective");
    $("brainPaths").click();
    $("brainOrdered").click();
    fullMap(756+1296+3453+2304,"Complete training trace");
    const originalHeight=$("brainBlock").height;
    const details=$("brainBlockRead").textContent;
    $("brainBlockSize").click();
    check($("brainBlockSize").getAttribute("aria-pressed")==="true"&&$("brainBlock").height>originalHeight&&
      $("brainBlockRead").textContent===details,"Larger cells lost the current signal or failed to resize");
    layout();
    $("brainBlockSize").click();
    check($("brainBlock").height===originalHeight&&$("brainBlockRead").textContent===details,
      "Returning to fit changed the inspected signal or map size");
    const stages=[...$("brainBlockStages").children];
    const titles=stages.map(b=>b.textContent.slice(2));
    check(titles[0]==="Inputs"&&titles.at(-1)==="Controls"&&
      titles.indexOf("History")<titles.indexOf("Projection")&&
      titles.indexOf("Attention")<titles.indexOf("Block 1")&&
      titles.indexOf("Block 4")<titles.indexOf("Planning")&&
      titles.indexOf("Planning")<titles.indexOf("Policy & value")&&
      titles.indexOf("Futures")<titles.indexOf("Ranking"),"Full map is out of order");
    for(const [title,signal] of [["History","2.13s ago"],["Attention","Head 1 · Ball"],
        ["Planning","100 ms"],["Futures","No touch"],["Controls","Throttle"]]){
      stages[titles.indexOf(title)].click();
      check($("brainBlockRead").textContent.includes(signal),"Wrong first signal for "+title);
    }
    $("brainBlock").dispatchEvent(new KeyboardEvent("keydown",{key:"Enter",bubbles:true}));
    check($("brainBlockRead").textContent.includes("Pinned"),"Could not pin selected output");
    check(pressed()===1&&pixel(726,314)===gold&&$("brainScrub").value==="0",
      "Full map reset the current play or pitch preview");
    seek(1);
    check($("brainBlockRead").textContent.includes("Pinned")&&$("brainBlockRead").textContent.includes("Throttle"),
      "Removing advisory rows displaced a pinned control");
    fullMap(756+1296,"Frame without advisory activity");
    $("brainConnections").click();
    check(visible("brainLinked")&&!visible("brainWhole")&&visible("brainAxes"),"Linked mode lost the controller");
    check(!visible("brainInteractions")&&!$("brainGraph").textContent.includes("Player interactions"),
      "Previous architecture inherited interaction layers");
    check(pressed()===0&&$("brainPick").textContent.includes("Driver")&&$("brainPick").textContent.includes("Warming up")&&
      $("brainChoices").children[1].textContent.includes("—")&&$("brainLearned").textContent.includes("7 / 32 ranking updates")&&
      $("brainLearned").textContent.includes("33 / 256 training starts"),"Warmup scores or targets mislabeled");
    seek(2);
    check(!visible("brainShadow")&&visible("brainAudit")&&pixel(726,407)!==gold,"Frame inherited stale paths");
    $("brainLan").click();
    await until(()=>visible("brainShadow")&&$("brainRival").textContent.includes("Orange"),"Missing Orange LAN trace");
    check(!buttons.textContent.includes("→")&&$("brainCommandHint").textContent.includes("50% or higher"),
      "LAN inherited sampled button behavior");
    check(!visible("brainAudit")&&!visible("brainReview")&&!visible("brainRewardBox")&&pixel(726,314)===gold&&pixel(726,500)===mint,
      "LAN inherited training metrics or inverted the paths");
    check(pixel(261,234)===orange&&pixel(261,606)===blue,"Orange team car forecasts were not rotated");
    $("brainOrdered").click();
    fullMap(560+3453+2304,"LAN map included training decoders or missing memory");
    $("brainMaps").click();
    check(!visible("brainWhole")&&visible("brainNetwork")&&visible("brainButtons")&&pixel(726,314)===gold,
      "Leaving full map lost the Orange LAN forecast");
    checkLayout("LAN Activation Maps");
    rivalBranch.click();
    check(visible("brainInteractions")&&pixel(834,407)===purple,"Orange conditional path was not rotated");
    $("brainInteractions").querySelector("summary").click();
    layout();
    const basic=forecast("lan",1);
    for(const frame of basic.frames){
      delete frame.planning;
      delete frame.shadow;
    }
    window.traces.lan=basic;
    await until(()=>visible("brainNetwork")&&!visible("brainShadow"),"Missing older LAN network");
    $("brainOrdered").click();
    fullMap(0,"LAN map without any optional traces");
    $("brainMaps").click();
    window.traces.lan=trace("lan",121);
    await until(()=>visible("brainField")&&!visible("brainShadow")&&!visible("brainNetwork"),"Legacy driver retained forecast");
    document.body.dataset.result="pass";
  } catch (error) {
    document.body.dataset.result=error.message;
  }
  if(parent!==window)parent.postMessage(document.body.dataset.result,"*");
}

async function checkDashboard(t, verify) {
  const dir = await mkdtemp(path.join(tmpdir(), "norm-study-brain-"));
  t.after(() => rm(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 250 }));
  const source = await readFile(new URL("../../scripts/study-report.html", import.meta.url), "utf8");
  await writeFile(path.join(dir, "Study.html"), source.replace("</body>", () =>
    "<script>(" + verify + ")(" + sample + ")</script></body>"));
  await writeFile(path.join(dir, "Mobile.html"),
    "<body><script>onmessage=e=>document.body.dataset.result=e.data</script>" +
    '<iframe src="Study.html#practice" width="360" height="800"></iframe></body>');
  await writeFile(path.join(dir, "study-data.js"), "(" + fixture + ")();");
  await writeFile(path.join(dir, "practice-data.js"),
    "window.PRACTICE = {practice: window.STUDY.practice, updated: new Date().toISOString()};");
  await writeFile(path.join(dir, "training-controls.js"), "window.endpointReads++;window.NORM_TRAINING=window.endpoint;");
  const screens=[["Study.html","1240,900"], ["Mobile.html","1240,900"]];
  if(verify===verifyPlans)screens.push(["Study.html","2560,1440"]);
  for (const [page,size] of screens) {
    const { stdout } = await promisify(execFile)(browser, [
      "--headless", "--disable-gpu", "--disable-extensions", "--disable-background-networking", "--no-first-run",
      "--hide-scrollbars", "--user-data-dir=" + path.join(dir, "profile"), "--window-size="+size,
      "--virtual-time-budget=40000", "--dump-dom", pathToFileURL(path.join(dir, page)).href + "#practice",
    ], { windowsHide: true, timeout: 30000, maxBuffer: 2 << 20 });
    assert.equal(stdout.match(/<body[^>]*data-result="([^"]*)"/)?.[1], "pass", page);
  }
}

const browserOptions = { skip: browser ? false : "Set CHROME_BIN to Chromium or Chrome" };
test("Brain follows sampled training and LAN decisions and lets a viewer inspect a paused frame",
  browserOptions, t => checkDashboard(t,verify));
test("Shadow previews track each decision in either layout and rotate with Blue and Orange",
  browserOptions, t => checkDashboard(t,verifyPlans));
