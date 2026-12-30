//! Standalone local training reader. One .replay on stdin, anonymous little-endian
//! f32 rows on stdout. Each row has 16 shared fields and 21 fields per car, blue
//! seats first. Only controls may be missing (NaN). No resampling or extrapolation.
use boxcars::{RemoteId, Vector3f};
use std::{
    collections::HashSet,
    io::{self, IsTerminal, Read, Write},
};
use subtr_actor::{
    ProcessorView, ReplayProcessor, TimeAdvance,
    stats::{FrameEventsState, GameplayState, LivePlayTracker},
};

const MAX_BYTES: u64 = 32 * 1024 * 1024;
const SHARED: usize = 16;
const CAR: usize = 21;

fn axis(value: Option<u8>) -> f32 {
    value.map_or(f32::NAN, |n| {
        (n as f32 - 128.) / if n < 128 { 128. } else { 127. }
    })
}

fn active(value: Option<u8>) -> f32 {
    value.map_or(f32::NAN, |n| (n & 1) as f32)
}

fn vector(v: &Vector3f, limit: f32) -> Option<[f32; 3]> {
    let values = [v.x, v.y, v.z];
    values.iter().all(|n| n.abs() <= limit).then_some(values)
}

fn motion(v: Option<&Vector3f>, sleeping: bool, limit: f32) -> Option<[f32; 3]> {
    // Sleeping bodies omit velocity by definition.
    if sleeping {
        Some([0.; 3])
    } else {
        vector(v?, limit)
    }
}

fn physics(row: &mut Vec<f32>, body: boxcars::RigidBody, car: bool) -> Option<()> {
    row.extend(vector(&body.location, 6500.)?);
    row.extend(motion(
        body.linear_velocity.as_ref(),
        body.sleeping,
        if car { 2600. } else { 6010. },
    )?);
    if car {
        let q = body.rotation;
        let q = [q.x, q.y, q.z, q.w];
        let norm = q.iter().map(|x| x * x).sum::<f32>().sqrt();
        if !(0.99..=1.01).contains(&norm) {
            return None;
        }
        row.extend(q.map(|x| x / norm));
    }
    // Normalized bodies still express angular velocity in centiradians/s.
    row.extend(motion(body.angular_velocity.as_ref(), body.sleeping, 610.)?.map(|x| x * 0.01));
    Some(())
}

fn sample(
    row: &mut Vec<f32>,
    v: &dyn ProcessorView,
    roster: &[RemoteId],
    time: f32,
    kickoff: bool,
    (blue, orange): (i32, i32),
) -> Option<()> {
    let size = roster.len() / 2;
    row.extend([
        time,
        size as f32,
        0.,
        v.get_seconds_remaining().ok()? as f32,
        blue as f32,
        orange as f32,
        kickoff as u8 as f32,
    ]);
    physics(row, v.get_normalized_ball_rigid_body().ok()?, false)?;
    for (seat, p) in roster.iter().enumerate() {
        if v.get_player_is_team_0(p).ok()? != (seat < size) {
            return None;
        }
        physics(row, v.get_normalized_player_rigid_body(p).ok()?, true)?;
        let boost = v.get_player_boost_percentage(p).ok()?;
        if !(0.0..=100.01).contains(&boost) {
            return None;
        }
        // These are replicated properties, not raw gamepad commands.
        row.extend([
            boost.min(100.),
            axis(v.get_throttle(p).ok()),
            axis(v.get_steer(p).ok()),
            active(v.get_jump_active(p).ok()),
            active(v.get_boost_active(p).ok()),
            active(v.get_powerslide_active(p).ok().map(u8::from)),
            active(v.get_double_jump_active(p).ok()),
            active(v.get_dodge_active(p).ok()),
        ]);
    }
    Some(())
}

fn continuous(last: &[f32], row: &[f32]) -> bool {
    if last.is_empty() {
        return false;
    }
    let dt = row[0] - last[0];
    if dt <= 0. || dt > 0.125 || last[4..6] != row[4..6] || row[6] > last[6] {
        return false;
    }
    // Cut through teleports (notably demolition respawns) even when the
    // replay has no explicit event. Allow for network quantization and lag.
    let moved = |i: usize, limit: f32| {
        (i..i + 3).map(|j| (row[j] - last[j]).powi(2)).sum::<f32>() > (limit * dt + 180.).powi(2)
    };
    !moved(7, 6010.) && !(SHARED..row.len()).step_by(CAR).any(|i| moved(i, 2600.))
}

fn decode(bytes: &[u8]) -> Result<Vec<u8>, &'static str> {
    let mut replay = boxcars::ParserBuilder::new(bytes)
        .always_check_crc()
        .must_parse_network_data()
        .parse()
        .map_err(|_| "Invalid replay")?;
    if !replay.game_type.ends_with("Replay_Soccar_TA") {
        return Err("Expected Soccar");
    }
    let frames = &mut replay
        .network_frames
        .as_mut()
        .ok_or("Missing frames")?
        .frames;
    let origin = frames.first().ok_or("Empty recording")?.time;
    if frames.len() > 100_000 {
        return Err("Too many frames");
    }
    let mut previous = 0.;
    for frame in frames.iter_mut() {
        frame.time -= origin;
        if !(previous..=21600.).contains(&frame.time) {
            return Err("Invalid timing");
        }
        previous = frame.time;
    }
    let count = frames.len();
    let mut processor = ReplayProcessor::new(&replay).map_err(|_| "Invalid player seats")?;
    let size = processor.team_zero.len();
    if !(1..=3).contains(&size) || processor.team_one.len() != size {
        return Err("Unsupported teams");
    }
    let roster: Vec<_> = processor.iter_player_ids_in_order().cloned().collect();
    if roster.len() != 2 * size || roster.iter().collect::<HashSet<_>>().len() != 2 * size {
        return Err("Ambiguous seats");
    }
    let mut tracker = LivePlayTracker::default();
    let mut goal_cursor = 0;
    let width = SHARED + roster.len() * CAR;
    let mut row = Vec::with_capacity(width);
    let mut last: Vec<f32> = Vec::with_capacity(width);
    let mut out = Vec::with_capacity(count * width * 4);
    let mut segment = 0u32;
    let mut goal_count = (0, 0);
    let mut respawn_at = 0.;
    let mut ended = false;
    let mut cut = true;
    let mut collect = |v: &dyn ProcessorView, f: &boxcars::Frame, _: usize, _: f32| {
        let next = Ok(TimeAdvance::NextFrame);
        if ended {
            return next;
        }
        // Feed the library's live-play tracker only its phase inputs. The
        // generic graph also interpolates every car and collects unrelated
        // controls, stats and events before we read the native packets.
        let team_scores = v.get_team_scores().ok();
        let gameplay = GameplayState {
            game_state: v.get_game_state(),
            ball_has_been_hit: v.get_ball_has_been_hit().ok(),
            kickoff_countdown_time: v.get_replicated_game_state_time_remaining().ok(),
            team_zero_score: team_scores.map(|s| s.0),
            team_one_score: team_scores.map(|s| s.1),
            ..Default::default()
        };
        let goals = v.goal_events();
        let events = FrameEventsState {
            goal_events: goals[goal_cursor.min(goals.len())..].to_vec(),
            ..Default::default()
        };
        goal_cursor = goals.len();
        let live = tracker.state_parts(&gameplay, &events);
        // Team score properties can be absent even in full competitive games.
        for goal in v.current_frame_goal_events() {
            if goal.scoring_team_is_team_0 {
                goal_count.0 += 1;
            } else {
                goal_count.1 += 1;
            }
        }
        let scores = team_scores
            .map(|(blue, orange)| (goal_count.0.max(blue), goal_count.1.max(orange)))
            .unwrap_or(goal_count);
        // Demolished cars replicate a stationary placeholder until respawn.
        // No complete all-seat state exists during that interval.
        if !v.current_frame_demolish_events().is_empty() {
            respawn_at = f.time + 3.;
        }
        let state = v
            .get_replicated_state_name()
            .ok()
            .and_then(|n| replay.names.get(n as usize))
            .map(String::as_str);
        ended = matches!(
            state,
            Some("MatchEnded" | "PostMatch" | "GameOver" | "Ended")
        );
        row.clear();
        if ended
            || !live.counts_toward_player_motion()
            || !v.current_frame_goal_events().is_empty()
            || f.time < respawn_at
            || v.current_in_game_team_player_counts() != [size, size]
            || v.player_count() != roster.len()
            || last.first().is_some_and(|t| f.time <= *t)
            || sample(&mut row, v, &roster, f.time, !live.is_live_play, scores).is_none()
        {
            cut = true;
            return next;
        }
        if cut || !continuous(&last, &row) {
            segment += 1;
        }
        cut = false;
        row[2] = segment as f32;
        assert_eq!(row.len(), width);
        for n in &row {
            out.extend_from_slice(&n.to_le_bytes());
        }
        std::mem::swap(&mut last, &mut row);
        next
    };
    processor
        .process(&mut collect)
        .map_err(|_| "Replay traversal failed")?;
    if out.is_empty() {
        return Err("No complete live frames");
    }
    Ok(out)
}

// Requests and replies are prefixed by a u32 little-endian byte count.
// A zero response denotes a rejected replay, never a partial matrix.
fn stream(mut input: impl Read, mut output: impl Write) -> io::Result<()> {
    let mut bytes = Vec::new();
    loop {
        let mut len = [0; 4];
        if input.read(&mut len[..1])? == 0 {
            return Ok(());
        }
        input.read_exact(&mut len[1..])?;
        let size = u32::from_le_bytes(len) as usize;
        if size as u64 > MAX_BYTES {
            return Err(io::ErrorKind::InvalidData.into());
        }
        bytes.resize(size, 0);
        input.read_exact(&mut bytes)?;
        let decoded = decode(&bytes).unwrap_or_default();
        output.write_all(&(decoded.len() as u32).to_le_bytes())?;
        output.write_all(&decoded)?;
        output.flush()?;
    }
}

fn run() -> Result<(), &'static str> {
    if io::stdin().is_terminal() || io::stdout().is_terminal() {
        return Err("Pipe a replay in and capture binary stdout");
    }
    if std::env::args_os()
        .nth(1)
        .is_some_and(|arg| arg == "--stream")
    {
        return stream(io::stdin().lock(), io::stdout().lock()).map_err(|_| "Replay stream failed");
    }
    let mut bytes = Vec::new();
    io::stdin()
        .lock()
        .take(MAX_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| "Read failed")?;
    if bytes.is_empty() || bytes.len() as u64 > MAX_BYTES {
        return Err("Invalid length");
    }
    io::stdout()
        .lock()
        .write_all(&decode(&bytes)?)
        .map_err(|_| "Write failed")
}

fn main() -> std::process::ExitCode {
    std::panic::set_hook(Box::new(|_| eprintln!("Replay processing failed")));
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("{msg}");
            std::process::ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_rejects_bad_replays_without_losing_framing() {
        let mut output = Vec::new();
        let mut input = vec![3, 0, 0, 0, 1, 2, 3, 2, 0, 0, 0, 4, 5];
        stream(&input[..], &mut output).unwrap();
        assert_eq!(output, [0; 8]);
        input.pop();
        assert!(stream(&input[..], &mut Vec::new()).is_err());
        assert!(stream(&u32::MAX.to_le_bytes()[..], &mut Vec::new()).is_err());
    }

    #[test]
    fn controls_preserve_absence_and_signed_edges() {
        assert!(axis(None).is_nan() && active(None).is_nan());
        assert_eq!([0, 128, 255].map(|n| axis(Some(n))), [-1., 0., 1.]);
        assert_eq!([2, 3].map(|n| active(Some(n))), [0., 1.]);
    }

    #[test]
    fn missing_velocity_is_only_zero_on_sleeping_bodies() {
        assert_eq!(motion(None, true, 610.), Some([0.; 3]));
        assert_eq!(motion(None, false, 610.), None);
    }

    #[test]
    fn never_bridge_invalid_intervals_scores_kickoffs_or_teleports() {
        let last = [0.; SHARED + 2 * CAR];
        let mut now = last;
        now[0] = 1. / 30.;
        assert!(continuous(&last, &now));
        for (index, value) in [
            (0, 0.),
            (0, 0.14),
            (4, 1.),
            (5, 1.),
            (6, 1.),
            (7, 1500.),
            (SHARED + CAR, 3000.),
        ] {
            let mut changed = now;
            changed[index] = value;
            assert!(!continuous(&last, &changed));
        }
    }
}
