from unittest import TestCase
from math import sqrt
from random import Random

from arena import Car, Controls, Frame
from neural_pro_replay import Case, HORIZON, Outcome, extract, ready, remember
from neural_play import Arena, frozen_teacher

def snapshot(me=(0,-550,17), ball=(0,0,105), velocity=(0,300,0), enemy=(690,0,17), size=1):
    def car(pos, vel=(0,0,0)):
        return dict(p=list(pos),v=list(vel),q=[0.,0.,0.,1.],omega=[0.,0.,0.],boost=50.)
    cars = [car(me), car(enemy)]
    for i in range((size-1)*2):
        cars.append(car((1550+300*i,-1800,17)))
    return dict(source="pro", ball=list(ball),ballVelocity=list(velocity),ballSpin=[0.,0.,0.],cars=cars)

def frames(t, *, touch=False, rival_touch=False, base=0, grounded=True, other=900):
    ball=(0,base,110)
    return [Frame(t/15, Car(i,i,(0,base-(125 if i==0 else other),17),(0,750,0),0.,50.,grounded),
                  (),ball,(0,460,0), touched=touch if i==0 else rival_touch) for i in range(2)]

class ProReplayTests(TestCase):
    def test_requires_diversity_before_sampling_and_does_not_mix_skill_buckets(self):
        pool = [Case(snapshot(me=(x,-550,17)),0,"contest") for x in range(4)]
        recovery = Case(snapshot(me=(0,-550,240)),0,"recovery",(0,-800))
        self.assertEqual(ready(pool[:3],pool[:3]),{})
        self.assertEqual(ready(pool[:2],pool[2:]+[recovery]),{"contest":tuple(pool)})

    def test_extracts_pro_contest_only_with_verified_recorded_follow_up(self):
        good = [snapshot()]
        good += [snapshot(me=(0,-420,17))]
        good += [snapshot(me=(0,-120,17),velocity=(0,900,0))]
        good += [snapshot(me=(0,-120+i*95,17),ball=(0,i*95,105),velocity=(0,900,0))
                 for i in range(1,6)]
        data = dict(source="pro", size=1, frames=good)
        self.assertEqual([c.kind for c in extract([data,data], lambda c:c["frames"])[1]], ["contest"])
        lost = good[:-2] + [snapshot(me=(0,-740,17),enemy=(150,0,17))]*2
        self.assertFalse(extract([dict(data,frames=lost)], lambda c:c["frames"])[1])
        ssl = dict(data,source="ssl", frames=[dict(s,source="ssl") for s in good])
        self.assertEqual(extract([ssl],lambda c:c["frames"])[1][0].scene["source"],"ssl")
        self.assertFalse(extract([dict(data,source="elite")], lambda c:c["frames"])[1])

    def test_keeps_per_source_coverage_across_cache_rotation_without_duplicate_geometry(self):
        pro = tuple(Case(snapshot(me=(x,-550,17)),0,"contest") for x in range(3))
        repeated = Case(dict(pro[0].scene, source="ssl"),0,"contest")
        ssl = Case(dict(snapshot(me=(48,-550,17)), source="ssl"),0,"contest")
        self.assertEqual(remember(pro, (), limit=2),pro[-2:])
        self.assertEqual(ready(pro, (repeated,)),{})
        self.assertEqual(ready(pro,(repeated,ssl))["contest"],(*pro,ssl))

    def test_pro_touch_needs_an_active_continuation_and_no_turnover(self):
        case = Case(snapshot(),0,"contest")
        for error in ("none","idle","turnover","simultaneous","one_action","loose"):
            trial=Outcome(case)
            for i in range(12):
                cmd=Controls(throttle=float(error!="idle" and (error!="one_action" or i==2)))
                ok=trial.observe(frames(i,base=i*52 if error!="loose" else 0,touch=i==2,
                    rival_touch=(error=="turnover" and i==6 or error=="simultaneous" and i==2)),cmd)
                if i<9: self.assertFalse(ok)
            self.assertEqual(ok,error=="none",error)

    def test_recovery_needs_a_useful_next_move_not_just_wheels_down(self):
        scene = snapshot(me=(0,-1200,275))
        for mode in ("active","idle","stuck","still_falling"):
            trial = Outcome(Case(scene,0,"recovery",(0,-800)))
            for i in range(13):
                p = -1170+40*i if mode!="stuck" else -1170
                f = frames(i,base=p+125,grounded=mode!="still_falling" and i>=3)
                ok = trial.observe(f,Controls(throttle=float(mode!="idle")))
            self.assertEqual(ok,mode=="active",mode)

    def test_real_arena_keeps_recorded_future_out_of_observation_and_neutral_pays_nothing(self):
        case=Case(snapshot(),0,"contest")
        env=Arena(1,Random(12),lane="situations")
        env.reset(frozen_teacher() | {"league":[]},[],[],{},pro_case=case)
        for actual, target in zip(env.frame.ball,case.scene["ball"]):
            self.assertAlmostEqual(actual,target,places=3)
        self.assertEqual(env.length,HORIZON)
        for _ in range(HORIZON):
            reward,done,teachers = env.act(Controls())
            self.assertEqual(reward,0.)
            self.assertTrue(all(x==-1 for x in teachers))
            if done: break
        self.assertTrue(done)
        self.assertEqual(env.stats["pro_1_contest_attempts"],1)
        self.assertEqual(env.stats["pro_1_contest_completed"],0)

    def test_physics_first_touch_is_not_enough_but_sustained_control_scores(self):
        scene = snapshot(me=(0,-245,17), ball=(0,0,93), velocity=(0,250,0), enemy=(850,250,17))
        scene["cars"][0].update(q=[0.,0.,sqrt(.5),sqrt(.5)],v=[0.,650.,0.])
        weights = frozen_teacher() | {"league":[]}
        for source in ("pro", "ssl"):
            for cutoff in (5,HORIZON):
                env = Arena(1,Random(42),lane="situations")
                env.reset(weights,[],[],{},pro_case=Case(dict(scene,source=source),0,"contest"))
                for i in range(HORIZON):
                    reward,done,_ = env.act(Controls(throttle=float(i < cutoff)))
                    if done: break
                self.assertTrue(env.pro.stage)
                self.assertEqual(env.succeeded, cutoff == HORIZON)
                self.assertEqual(reward, float(cutoff == HORIZON))
                self.assertEqual(env.stats[f"pro_1_contest_{source}_attempts"],1)
                self.assertEqual(env.stats[f"pro_1_contest_{source}_completed"],int(env.succeeded))

    def test_recorded_recovery_requires_getting_back_into_the_play(self):
        start=snapshot(me=(350,-1800,260),ball=(200,-1600,110),velocity=(0,-980,0),enemy=(300,-1000,17))
        start["cars"][0]["v"]=[0,-650,-280]
        good= [start]+[snapshot(me=(250,-2460,17),ball=(200,-1600,110),velocity=(0,500,0))]*7
        data=dict(source="pro",size=1,frames=good)
        self.assertEqual([c.kind for c in extract([data],lambda c:c["frames"])[1]],["recovery"])
        failed=[start]+[snapshot(me=(350,-1800,17),ball=(200,-1600,110),velocity=(0,500,0))]*7
        self.assertFalse(extract([dict(data,frames=failed)],lambda c:c["frames"])[1])
