use boxcars::RemoteId;
use serde_json::{Value, json};
use subtr_actor::{
    PlayerStatEventKind, ProcessorView, TouchEvent,
    stats::{KickoffCalculator, KickoffSupportBehavior},
};

const MAX_EVENTS: usize = 16000;

#[derive(Default)]
pub struct Coaching {
    rows: Vec<Value>,
    overflow: bool,
    previous_frame: Option<f32>,
    last_clock: Option<(i32, f32)>,
    // Only currently attributable, uninterrupted events can gain an outcome.
    last_touch: Option<(usize, f32)>,
    last_shot: Option<(usize, f32)>,
    shot_teams: Vec<(f32, bool)>,
    goal_credits: Vec<(f32, bool, Option<bool>)>,
    own_shots: Vec<(usize, f32, bool)>,
    ball_touch: Option<(f32, Value)>,
}

fn side(blue: bool) -> u8 {
    u8::from(!blue)
}
fn ms(time: f32) -> i64 {
    (time * 1000.).round() as i64
}

impl Coaching {
    fn push(&mut self, event: Value) -> Option<usize> {
        if self.rows.len() >= MAX_EVENTS {
            self.overflow = true;
            return None;
        }
        self.rows.push(event);
        Some(self.rows.len() - 1)
    }
    fn boundary(&mut self) {
        self.last_touch = None;
        self.last_shot = None;
        self.ball_touch = None;
        self.last_clock = None;
    }
    pub fn frame(
        &mut self,
        v: &dyn ProcessorView,
        owner: &RemoteId,
        t: f32,
        active: bool,
        touches: &[TouchEvent],
        overtime: Option<bool>,
    ) {
        if self.overflow {
            return;
        }
        if self
            .previous_frame
            .is_some_and(|p| !(0.0..=0.25).contains(&(t - p)))
        {
            self.boundary();
        }
        self.previous_frame = Some(t);
        let goals = v.current_frame_goal_events();
        // A scoring tick can itself be the first non-playing frame.
        if !active && goals.is_empty() {
            self.boundary();
            return;
        }
        let stats = v.current_frame_player_stat_events();
        let raw_touch = !v.current_frame_touch_events().is_empty();
        if !touches.is_empty() || raw_touch {
            if let Some((idx, prior)) = self.last_touch.take()
                && let [hit] = touches
                && (0.04..=8.).contains(&(hit.time - prior))
                && v.current_frame_touch_events()
                    .iter()
                    .all(|other| other.team_is_team_0 == hit.team_is_team_0)
            {
                self.rows[idx]["nextTeam"] = json!(side(hit.team_is_team_0));
            }
            // Keep a possible scoring shot through a credited defender save tick, otherwise
            // subsequent touches make shot-to-goal attribution ambiguous.
            if !stats.iter().any(|s| s.kind == PlayerStatEventKind::Save) {
                self.last_shot = None;
            }
            self.ball_touch = None;
            if let [hit] = touches
                && hit.player.as_ref() == Some(owner)
                && hit.closest_approach_distance.is_some_and(|gap| gap <= 15.)
                && v.current_frame_touch_events()
                    .iter()
                    .all(|other| other.team_is_team_0 == hit.team_is_team_0)
                && let Some(xyz) = hit
                    .contact_world_hitbox_point
                    .and_then(|p| super::xyz(p[0], p[1], p[2]))
            {
                self.ball_touch = Some((hit.time, xyz.clone()));
                self.last_touch = self.push(json!({"event":"touch","ms":ms(hit.time),"TeamNum":side(hit.team_is_team_0),"Location":xyz})).map(|i| (i,hit.time));
            }
        }
        for stat in stats {
            if stat.kind == PlayerStatEventKind::Save {
                if let Some((idx, prior)) = self.last_shot.take()
                    && (0.0..=4.).contains(&(stat.time - prior))
                    && self.rows[idx]["TeamNum"] != json!(side(stat.is_team_0))
                    && goals.is_empty()
                {
                    self.rows[idx]["scored"] = json!(false);
                }
            } else if stat.kind == PlayerStatEventKind::Shot {
                if self.shot_teams.len() >= MAX_EVENTS {
                    self.overflow = true;
                    return;
                }
                self.shot_teams.push((stat.time, stat.is_team_0));
                self.last_shot = None;
                if &stat.player == owner
                    && stats
                        .iter()
                        .filter(|s| s.kind == PlayerStatEventKind::Shot)
                        .count()
                        == 1
                {
                    let mut shot =
                        json!({"event":"shot","ms":ms(stat.time),"TeamNum":side(stat.is_team_0)});
                    // The scoreboard may credit a shot well after contact and at a different location.
                    if let Some((hit, pos)) = &self.ball_touch
                        && (0.0..=1.5).contains(&(stat.time - *hit))
                    {
                        shot["Location"] = pos.clone();
                        shot["ms"] = json!(ms(*hit));
                    }
                    self.last_shot = self.push(shot).map(|i| {
                        self.own_shots.push((i, stat.time, stat.is_team_0));
                        (i, stat.time)
                    });
                }
            }
        }
        if let [goal] = goals {
            if self.goal_credits.len() >= MAX_EVENTS {
                self.overflow = true;
                return;
            }
            self.goal_credits.push((
                goal.time,
                goal.scoring_team_is_team_0,
                goal.player.as_ref().map(|p| p == owner),
            ));
            if let Some((idx, prior)) = self.last_shot
                && (0.0..=6.).contains(&(goal.time - prior))
                && goal.player.as_ref() == Some(owner)
                && self.rows[idx]["TeamNum"] == json!(side(goal.scoring_team_is_team_0))
            {
                self.rows[idx]["scored"] = json!(true);
            }
            self.push(json!({"event":"goal","ms":ms(goal.time),"TeamNum":side(goal.scoring_team_is_team_0)}));
        }
        if !goals.is_empty() || !active {
            self.boundary();
            return;
        }
        if let Ok(seconds @ 0..=21600) = v.get_seconds_remaining()
            && self
                .last_clock
                .is_none_or(|(sec, p)| sec != seconds || t - p >= 1.)
        {
            self.last_clock = Some((seconds, t));
            let mut row = json!({"event":"clock","ms":ms(t),"seconds":seconds});
            if let Some(value) = overtime {
                row["overtime"] = json!(value);
            }
            if let Ok(boost) = v.get_player_boost_percentage(owner)
                && (0.0..=100.).contains(&boost)
            {
                row["boost"] = json!(boost.round() as u8);
            }
            self.push(row);
        }
    }
    pub fn pickup(&mut self, t: f32, blue: bool, x: i32, y: i32, big: bool) {
        self.push(json!({"event":"pickup","ms":ms(t),"TeamNum":side(blue),"Location":{"X":x,"Y":y,"Z":0},"pad":if big {"big"}else{"small"}}));
    }
    pub fn kickoffs(&mut self, data: &KickoffCalculator, owner: &RemoteId) {
        for k in data.events() {
            let Some(t) = k.first_touch_time else {
                continue;
            };
            let role = [k.team_zero_taker.as_ref(), k.team_one_taker.as_ref()]
                .into_iter()
                .flatten()
                .find(|p| &p.player == owner)
                .map(|p| (p.is_team_0, "taker"))
                .or_else(|| {
                    k.team_zero_non_takers
                        .iter()
                        .chain(&k.team_one_non_takers)
                        .find(|p| &p.player == owner)
                        .and_then(|p| {
                            Some((
                                p.is_team_0,
                                match p.support_behavior {
                                    KickoffSupportBehavior::GoForBoost => "boost",
                                    KickoffSupportBehavior::Cheat => "cheat",
                                    KickoffSupportBehavior::Other => "other",
                                    KickoffSupportBehavior::Unknown => return None,
                                },
                            ))
                        })
                });
            if let Some((blue, role)) = role {
                let mut row =
                    json!({"event":"kickoff","ms":ms(t),"role":role,"TeamNum":side(blue)});
                if let (Some(team), Some(follow)) = (
                    k.first_follow_up_touch_team_is_team_0,
                    k.first_follow_up_touch_time,
                ) && (0.04..=8.).contains(&(follow - t))
                {
                    row["nextTeam"] = json!(side(team));
                }
                let i = self.shot_teams.partition_point(|(time, _)| *time < t);
                if let Some(&(at, team)) = self.shot_teams.get(i)
                    && at - t <= 8.
                    && self
                        .shot_teams
                        .get(i + 1)
                        .is_none_or(|&(other, other_team)| other - at > 0.03 || other_team == team)
                {
                    row["nextShotTeam"] = json!(side(team));
                }
                self.push(row);
            }
        }
    }
    pub fn finish(mut self, expected_goals: Option<usize>) -> Option<Vec<Value>> {
        if self.overflow || self.rows.is_empty() {
            return None;
        }
        // A complete goal ledger and another official shot/goal can rule out conversion,
        // including shots that miss the net. Leave a clipped ending or unresolved goal alone.
        if expected_goals == Some(self.goal_credits.len()) {
            for (i, t, blue) in self.own_shots {
                if self.rows[i].get("scored").is_some() {
                    continue;
                }
                let goal = self.goal_credits.get(
                    self.goal_credits
                        .partition_point(|(at, _, _)| *at < t - 0.25),
                );
                let next_shot = self
                    .shot_teams
                    .get(self.shot_teams.partition_point(|(at, _)| *at <= t + 0.25));
                if next_shot
                    .is_some_and(|(at, _)| goal.is_none_or(|(time, _, _)| *at + 0.25 < *time))
                    || goal.is_some_and(|(_, side, credit)| *side != blue || *credit == Some(false))
                {
                    self.rows[i]["scored"] = json!(false);
                }
            }
        }
        self.rows.sort_by_key(|e| e["ms"].as_i64().unwrap_or(0));
        Some(self.rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shots_need_a_complete_ledger_and_a_subsequent_play_to_rule_out_goals() {
        let fixture = || {
            let mut c = Coaching::default();
            for t in [3., 12., 33.] {
                let i = c.push(json!({"event":"shot","ms":ms(t)})).unwrap();
                c.own_shots.push((i, t, true));
                c.shot_teams.push((t, true));
            }
            c.goal_credits.push((13., true, None));
            c
        };
        assert!(
            fixture()
                .finish(Some(0))
                .unwrap()
                .iter()
                .all(|e| e.get("scored").is_none())
        );
        let rows = fixture().finish(Some(1)).unwrap();
        assert_eq!(rows[0]["scored"], false);
        assert!(rows[1].get("scored").is_none());
        assert!(rows[2].get("scored").is_none());
    }
}
