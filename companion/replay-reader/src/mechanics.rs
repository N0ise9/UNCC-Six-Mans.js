use boxcars::{Frame, RemoteId};
use serde_json::{Map, Value, json};
use std::collections::VecDeque;
use subtr_actor::{
    Collector, ProcessorView,
    stats::{
        AirDribbleCalculator, DodgeResetCalculator, DoubleTapCalculator, FlickCalculator,
        HalfFlipCalculator, LivePlayState, SpeedFlipCalculator, TouchState, WavedashCalculator,
        WhiffCalculator, WhiffEventKind,
        analysis_graph::{AnalysisGraph, AnalysisNodeCollector, graph_with_builtin_analysis_nodes},
    },
};

/// Require usable active-play samples; header-only or short/undecodable recordings
/// must not contribute a game full of zeroes. Never project the graph's roster.
pub struct Mechanics {
    analysis: AnalysisNodeCollector,
    player: PlayerMechanics,
}

pub(super) struct PlayerMechanics {
    last_active: Option<f32>,
    observed: f32,
    observed_controls: f32,
    has_reset_channel: bool,
    expected_goals: Option<usize>,
    goals: usize,
    saw_touch: bool,
    own_goals: usize,
    redirect: Option<Redirect>,
    ball_history: VecDeque<(f32, f32)>,
}

struct Redirect {
    time: f32,
    blue: bool,
    goal_bound: bool,
}

impl Mechanics {
    pub(super) fn graph() -> Option<AnalysisNodeCollector> {
        let graph = graph_with_builtin_analysis_nodes([
            "air_dribble",
            "double_tap",
            "whiff",
            "flick",
            "wavedash",
            "half_flip",
            "speed_flip",
            "dodge_reset",
            "kickoff",
        ])
        .ok()?;
        Some(AnalysisNodeCollector::new(graph))
    }
    pub fn new(has_reset_channel: bool, expected_goals: Option<usize>) -> Option<Self> {
        Some(Self {
            analysis: Self::graph()?,
            player: PlayerMechanics::new(has_reset_channel, expected_goals),
        })
    }
    pub fn frame(
        &mut self,
        view: &dyn ProcessorView,
        frame: &Frame,
        index: usize,
        owner: &RemoteId,
    ) -> Option<()> {
        self.analysis
            .process_frame(view, frame, index, frame.time)
            .ok()?;
        self.player
            .frame(self.analysis.graph(), view, frame.time, owner)
    }
    pub fn touches(&self) -> &[subtr_actor::TouchEvent] {
        self.analysis
            .graph()
            .state::<TouchState>()
            .map(|s| s.touch_events.as_slice())
            .unwrap_or_default()
    }
    pub fn finish(
        mut self,
        owner: &RemoteId,
        coaching: &mut super::coaching::Coaching,
    ) -> Option<Value> {
        self.analysis.graph_mut().finish().ok()?;
        let graph = self.analysis.graph();
        if self.player.observed >= 15.
            && let Some(kickoff) = graph.state::<subtr_actor::stats::KickoffCalculator>()
        {
            coaching.kickoffs(kickoff, owner);
        }
        self.player.counts(graph, owner)
    }
}

impl PlayerMechanics {
    pub(super) fn new(has_reset_channel: bool, expected_goals: Option<usize>) -> Self {
        Self {
            last_active: None,
            observed: 0.,
            observed_controls: 0.,
            has_reset_channel,
            expected_goals,
            goals: 0,
            saw_touch: false,
            own_goals: 0,
            redirect: None,
            ball_history: VecDeque::new(),
        }
    }

    pub fn frame(
        &mut self,
        graph: &AnalysisGraph,
        view: &dyn ProcessorView,
        t: f32,
        owner: &RemoteId,
    ) -> Option<()> {
        let touch_state = graph.state::<TouchState>()?;
        let touches = &touch_state.touch_events;
        // A new ambiguous, simultaneous, non-owner or unattributed touch cancels any claim.
        if !touches.is_empty() || !view.current_frame_touch_events().is_empty() {
            self.redirect = None;
        }
        self.saw_touch |= touches.iter().any(|hit| hit.player.is_some());
        if let [touch] = touches.as_slice() {
            let side = touch.team_is_team_0;
            if touch.player.as_ref() == Some(owner)
                && touch
                    .closest_approach_distance
                    .is_some_and(|gap| gap <= 15.)
                && view
                    .current_frame_touch_events()
                    .iter()
                    .all(|other| other.team_is_team_0 == side)
                && let Some((_, prior_y)) = self.ball_history.iter().rev().find(|(time, _)| {
                    let age = touch.time - time;
                    (0.075..=0.20).contains(&age)
                })
                && away_from_own_goal(side, *prior_y) >= 0.
            {
                self.redirect = Some(Redirect {
                    time: touch.time,
                    blue: side,
                    goal_bound: false,
                });
            }
        }
        let ball = view.get_normalized_ball_rigid_body().ok();
        let arena = graph.arena_geometry();
        if let Some(redirect) = &mut self.redirect
            && (0.0..=0.20).contains(&(t - redirect.time))
            && let Some(ball) = &ball
            && let Some(v) = &ball.linear_velocity
        {
            let p = &ball.location;
            redirect.goal_bound |= arena.goal_mouth().is_some()
                && away_from_own_goal(redirect.blue, v.y) < -200.
                && arena.free_flight_enters_goal(
                    !redirect.blue,
                    [p.x, p.y, p.z].into(),
                    [v.x, v.y, v.z].into(),
                    2.,
                );
        }
        let goals = view.current_frame_goal_events();
        self.goals += goals.len();
        if let [goal] = goals
            && let Some(redirect) = &self.redirect
            && redirect.goal_bound
            && let Some(&(time, velocity_y)) = self.ball_history.back()
            && scored_redirect(
                redirect.blue,
                redirect.time,
                goal.scoring_team_is_team_0,
                goal.time,
                time,
                velocity_y,
            )
        {
            self.own_goals += 1;
        }

        let velocity_y = ball
            .as_ref()
            .and_then(|body| body.linear_velocity.as_ref())
            .map(|v| v.y)
            .filter(|v| v.is_finite());
        let active = graph.state::<LivePlayState>()?.is_live_play
            && velocity_y.is_some()
            && view.get_normalized_player_rigid_body(owner).is_ok();
        if !active || !goals.is_empty() {
            self.redirect = None;
            self.ball_history.clear();
            self.last_active = None;
            return Some(());
        }
        let dt = self.last_active.map(|prior| t - prior).unwrap_or(0.);
        if (0.0..=0.15).contains(&dt) {
            self.observed += dt;
            if view.get_dodge_active(owner).is_ok() {
                self.observed_controls += dt;
            }
        } else {
            self.redirect = None;
            self.ball_history.clear();
        }
        self.last_active = Some(t);
        self.ball_history.retain(|(time, _)| t - time <= 0.45);
        if let Some(y) = velocity_y {
            self.ball_history.push_back((t, y));
        }
        Some(())
    }

    pub(super) fn counts(self, graph: &AnalysisGraph, owner: &RemoteId) -> Option<Value> {
        if self.observed < 15. {
            return None;
        }
        let mut counts = Map::new();
        if self.saw_touch {
            let air = graph
                .state::<AirDribbleCalculator>()?
                .events()
                .iter()
                .filter(|e| &e.player_id == owner)
                .count();
            counts.insert("AirDribble".into(), json!(air));
            counts.insert(
                "DoubleTouch".into(),
                json!(
                    graph
                        .state::<DoubleTapCalculator>()?
                        .events()
                        .iter()
                        .filter(|e| &e.player == owner)
                        .count()
                ),
            );
            // The flick detector looks for the carrier's dodge. A missing dodge
            // channel can still support other contact metrics but cannot rule out a flick.
            let flicks = graph
                .state::<FlickCalculator>()?
                .events()
                .iter()
                .filter(|e| &e.player == owner)
                .count();
            if flicks > 0 || self.observed_controls >= 15. {
                counts.insert("Flick".into(), json!(flicks));
            }
            counts.insert(
                "Whiff".into(),
                json!(
                    graph
                        .state::<WhiffCalculator>()?
                        .events()
                        .iter()
                        .filter(|e| &e.player == owner && e.kind == WhiffEventKind::Whiff)
                        .count()
                ),
            );
            if graph.arena_geometry().goal_mouth().is_some()
                && (self.expected_goals == Some(self.goals)
                    || (self.expected_goals.is_none() && self.goals > 0))
            {
                counts.insert("OwnGoal".into(), json!(self.own_goals));
            }
        }
        if self.observed_controls >= 15. {
            counts.insert(
                "Wavedash".into(),
                json!(
                    graph
                        .state::<WavedashCalculator>()?
                        .events()
                        .iter()
                        .filter(|e| &e.player == owner)
                        .count()
                ),
            );
            counts.insert(
                "HalfFlip".into(),
                json!(
                    graph
                        .state::<HalfFlipCalculator>()?
                        .events()
                        .iter()
                        .filter(|e| &e.player == owner)
                        .count()
                ),
            );
            counts.insert(
                "SpeedFlip".into(),
                json!(
                    graph
                        .state::<SpeedFlipCalculator>()?
                        .events()
                        .iter()
                        .filter(|e| &e.player == owner)
                        .count()
                ),
            );
            if self.saw_touch && self.has_reset_channel {
                counts.insert(
                    "FlipReset".into(),
                    json!(
                        graph
                            .state::<DodgeResetCalculator>()?
                            .confirmed_flip_reset_events()
                            .iter()
                            .filter(|e| &e.player == owner)
                            .count()
                    ),
                );
            }
        }
        (!counts.is_empty()).then_some(Value::Object(counts))
    }
}

fn away_from_own_goal(blue: bool, velocity_y: f32) -> f32 {
    if blue { velocity_y } else { -velocity_y }
}

fn scored_redirect(
    blue: bool,
    touch: f32,
    scorer_blue: bool,
    goal: f32,
    last: f32,
    velocity_y: f32,
) -> bool {
    scorer_blue != blue
        && (0.0..=2.0).contains(&(goal - touch))
        && last >= touch
        && (0.0..=0.15).contains(&(goal - last))
        && away_from_own_goal(blue, velocity_y) < -200.
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_replays_do_not_emit_measured_zeroes() {
        let owner = RemoteId::Steam(76561198012345678);
        let build = || Mechanics::new(false, Some(0)).unwrap();
        let mut coaching = crate::coaching::Coaching::default();
        assert!(build().finish(&owner, &mut coaching).is_none());
        let mut sparse = build();
        sparse.player.observed = 14.9;
        sparse.player.saw_touch = true;
        assert!(sparse.finish(&owner, &mut coaching).is_none());
        let mut physics_only = build();
        physics_only.player.observed = 90.;
        assert!(physics_only.finish(&owner, &mut coaching).is_none());
        let mut contacts = build();
        contacts.player.observed = 90.;
        contacts.player.saw_touch = true;
        contacts.player.goals = 1; // Header and decoded goal stream disagree.
        let counts = contacts.finish(&owner, &mut coaching).unwrap();
        assert_eq!(counts["AirDribble"], 0);
        assert_eq!(counts["Whiff"], 0);
        assert!(counts.get("Flick").is_none());
        assert!(counts.get("OwnGoal").is_none());
        assert!(counts.get("HalfFlip").is_none());
        assert!(counts.get("FlipReset").is_none());
    }

    #[test]
    fn own_goal_needs_a_recent_opposing_score_and_goalmouth_approach_on_the_correct_side() {
        for blue in [false, true] {
            let speed = if blue { -700. } else { 700. };
            assert!(scored_redirect(blue, 3., !blue, 4., 3.96, speed));
            assert!(!scored_redirect(blue, 3., blue, 4., 3.96, speed));
            assert!(!scored_redirect(blue, 3., !blue, 4., 3.96, -speed));
            assert!(!scored_redirect(blue, 1., !blue, 4., 3.96, speed));
            assert!(!scored_redirect(blue, 3., !blue, 4., 3.4, speed));
            assert!(away_from_own_goal(blue, -speed) > 0.);
        }
    }
}
