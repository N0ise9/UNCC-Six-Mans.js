import type { Point, Sample, WalkthroughCoachFrame, WalkthroughCoachPlayer } from "./walkthroughCoaching";

type Roster = ReadonlyMap<string, WalkthroughCoachPlayer>;
type Car = WalkthroughCoachFrame["cars"][number];
type FieldTarget = { label: string; p: Point };

const planar = (a: Point, b: Point) => Math.hypot(a[0]-b[0],a[1]-b[1]);
export function contactDistance(a: Point, b: Point) {
  const vertical = a[2] === null || b[2] === null ? 0 : Math.abs(a[2]-b[2]);
  return Math.hypot(planar(a,b),vertical);
}
const clamp = (v: number, min: number, max: number) => Math.max(min,Math.min(max,v));

export function hasContestedTouch(teammateGap: number, enemyGap: number): boolean {
  return teammateGap <= 660 && enemyGap <= 720 && Math.abs(teammateGap-enemyGap) <= 520;
}

export function readPressure(frame: WalkthroughCoachFrame, roster: Roster, id: string, side: 0 | 1,
  size: number | null) {
  const { ball } = frame;
  if (!ball || !size) return undefined;
  const team = frame.cars.filter(car=>roster.get(car.id)?.team===side);
  const enemy = frame.cars.filter(car=>roster.get(car.id)?.team===1-side);
  if (team.length!==size || enemy.length!==size || new Set([...team,...enemy].map(car=>car.id)).size!==2*size) {
    return undefined;
  }
  const mate = team.filter(car=>car.id!==id).sort((a,b)=>contactDistance(a.p,ball)-contactDistance(b.p,ball))[0];
  if (!mate) return undefined;
  const teammateGap = contactDistance(mate.p,ball);
  const enemyGap = Math.min(...enemy.map(car=>contactDistance(car.p,ball)));
  const contested = hasContestedTouch(teammateGap,enemyGap);
  const room = ball[2]!==null && ball[2]<235 && mate.p[2]!==null && teammateGap<=475 &&
    enemyGap>=Math.max(950,teammateGap+550);
  return { contested, enemy, mate, room };
}

export function outletLaneOpen(ball: Point, target: Point, opponents: Car[]) {
  const dx=target[0]-ball[0],dy=target[1]-ball[1],len2=dx*dx+dy*dy;
  if (len2<250_000) return false;
  return !opponents.some(car=>{
    // Check the lane including its ends. Allow an interception margin, not just
    // an exact line collision. A high car is not assumed unable to land.
    const q=clamp(((car.p[0]-ball[0])*dx+(car.p[1]-ball[1])*dy)/len2,0,1);
    return Math.hypot(car.p[0]-ball[0]-q*dx,car.p[1]-ball[1]-q*dy) <= 625+q*275;
  });
}

export function projectedPathBlocked(
  path: { t: number; car: Point }[], window: Sample[], roster: Roster, actor: string
): boolean {
  const frames=window.filter(sample=>sample.frame.t===sample.t);
  for(let i=1;i<frames.length;i++) {
    const a=frames[i-1], b=frames[i], dt=b.t-a.t;
    if(dt<=0 || dt>1100) continue;
    for(const car of a.frame.cars) {
      if(car.id===actor || !roster.has(car.id) || roster.get(car.id)?.tracked===false || car.p[2]===null) continue;
      const next=b.frame.cars.find(c=>c.id===car.id);
      if(!next || next.p[2]===null || contactDistance(car.p,next.p)>270+dt*2.65) continue;
      if(path.some(step=>{
        if(step.t<=path[0].t+200 || step.t<a.t || step.t>b.t || step.car[2]===null) return false;
        const f=(step.t-a.t)/dt;
        const at: Point=[car.p[0]+(next.p[0]-car.p[0])*f,
          car.p[1]+(next.p[1]-car.p[1])*f,car.p[2]!+(next.p[2]!-car.p[2]!)*f];
        return contactDistance(at,step.car)<210;
      })) return true;
    }
  }
  return false;
}

export function holdForNextTouch(frame: WalkthroughCoachFrame, id: string, side: 0 | 1): FieldTarget | undefined {
  if (!frame.ball || !frame.cars.some(car=>car.id===id && car.p[2]!==null && car.p[2]<240)) return;
  const direction=side===0 ? 1 : -1;
  // The dot is a reference point in the goal-side lane, not an asserted path.
  return { label:"Goal-side cover", p:[
    clamp(frame.ball[0]*0.62,-2450,2450),
    clamp(frame.ball[1]-direction*1450,-4650,4650),
    20,
  ] };
}
