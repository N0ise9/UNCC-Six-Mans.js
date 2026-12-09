use boxcars::{Attribute, HeaderProp, RemoteId, RigidBody, Vector3f};
use serde_json::{Value, json};
use std::{
    env,
    fs::File,
    io::{self, Read, Write},
};
use subtr_actor::{ProcessorView, ReplayProcessor, TimeAdvance};

const UNSUPPORTED: u8 = 4;
const NO_OWNER: u8 = 3;
const MAX_POINTS: usize = 20_000;

fn linked(raw: &str, id: &RemoteId) -> bool {
    let mut fields = raw.trim().split('|');
    match (
        fields.next(),
        fields.next(),
        fields.next(),
        fields.next(),
        id,
    ) {
        (Some("Steam"), Some(s), Some("0"), None, RemoteId::Steam(n)) => {
            s.len() == 17 && s.parse::<u64>() == Ok(*n)
        }
        (Some("Epic"), Some(s), Some("0"), None, RemoteId::Epic(e)) => {
            s.len() == 32 && s.bytes().all(|b| b.is_ascii_hexdigit()) && s.eq_ignore_ascii_case(e)
        }
        _ => false,
    }
}

fn header<'a>(replay: &'a boxcars::Replay, key: &str) -> Option<&'a HeaderProp> {
    replay
        .properties
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case(key))
        .map(|(_, v)| v)
}

fn string_header<'a>(r: &'a boxcars::Replay, key: &str) -> Option<&'a str> {
    match header(r, key)? {
        HeaderProp::Name(s) | HeaderProp::Str(s) => Some(s.trim()),
        _ => None,
    }
}

fn guid(s: &str) -> Option<String> {
    let id: String = s.chars().filter(|&c| c != '-').collect();
    (id.len() == 32 && id.bytes().all(|b| b.is_ascii_hexdigit()) && !id.bytes().all(|b| b == b'0'))
        .then(|| id.to_ascii_lowercase())
}

fn xyz(x: f32, y: f32, z: f32) -> Option<Value> {
    if [x, y, z]
        .iter()
        .any(|v| !v.is_finite() || v.abs() > 1_000_000.)
    {
        return None;
    }
    let round = |v: f32| (f64::from(v) * 100.).round() / 100.;
    Some(json!({"X":round(x),"Y":round(y),"Z":round(z)}))
}

fn vec(v: &Vector3f) -> Option<Value> {
    xyz(v.x, v.y, v.z)
}

fn physics(point: &mut Value, body: &RigidBody, ball: bool) {
    let keys = if ball {
        ["BallVelocity", "BallAngularVelocity", "BallRotation"]
    } else {
        ["Velocity", "AngularVelocity", "Rotation"]
    };
    if let Some(v) = body.linear_velocity.as_ref().and_then(vec) {
        point[keys[0]] = v;
    }
    if let Some(v) = body.angular_velocity.as_ref().and_then(vec) {
        point[keys[1]] = v;
    }
    let q = &body.rotation;
    if [q.x, q.y, q.z, q.w]
        .iter()
        .all(|v| v.is_finite() && v.abs() <= 1.00001)
    {
        let r = |v: f32| (f64::from(v.clamp(-1., 1.)) * 10000.).round() / 10000.;
        point[keys[2]] = json!({"X":r(q.x),"Y":r(q.y),"Z":r(q.z),"W":r(q.w)});
    }
}

fn run() -> Result<(), u8> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if args.len() != 1 {
        return Err(UNSUPPORTED);
    }
    let mut owner = String::new();
    io::stdin()
        .take(128)
        .read_to_string(&mut owner)
        .map_err(|_| NO_OWNER)?;
    let mut bytes = Vec::new();
    let limit = 32 * 1024 * 1024;
    File::open(&args[0])
        .and_then(|f| f.take(limit + 1).read_to_end(&mut bytes))
        .map_err(|_| UNSUPPORTED)?;
    if bytes.len() as u64 > limit {
        return Err(UNSUPPORTED);
    }
    let replay = boxcars::ParserBuilder::new(&bytes)
        .always_check_crc()
        .must_parse_network_data()
        .parse()
        .map_err(|_| UNSUPPORTED)?;
    let frames = &replay.network_frames.as_ref().ok_or(UNSUPPORTED)?.frames;
    let mut paired = None;
    for update in frames.iter().flat_map(|f| &f.updated_actors) {
        let identity = match &update.attribute {
            Attribute::UniqueId(id) => id.as_ref(),
            Attribute::Reservation(r) => &r.unique_id,
            _ => continue,
        };
        if linked(&owner, &identity.remote_id) {
            if identity.local_id != 0 {
                return Err(NO_OWNER);
            }
            paired = Some(identity.remote_id.clone());
        }
    }
    let player = paired.ok_or(NO_OWNER)?;
    let match_id = ["MatchGUID", "Id"]
        .iter()
        .find_map(|k| string_header(&replay, k).and_then(guid))
        .ok_or(UNSUPPORTED)?;
    let arena = string_header(&replay, "MapName")
        .filter(|s| {
            s.len() <= 66
                && s.to_ascii_lowercase().ends_with("_p")
                && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
        })
        .unwrap_or("Unknown");
    let date = string_header(&replay, "Date")
        .filter(|s| {
            s.len() == 19
                && s.bytes()
                    .all(|b| b.is_ascii_digit() || b" :-/".contains(&b))
        })
        .unwrap_or("");
    let epoch = match header(&replay, "MatchStartEpoch") {
        Some(HeaderProp::QWord(n)) => Some(*n),
        Some(HeaderProp::Int(n)) => u64::try_from(*n).ok(),
        _ => None,
    }
    .filter(|n| (1_420_070_400..4_102_444_800).contains(n));
    if date.is_empty() && epoch.is_none() {
        return Err(UNSUPPORTED);
    }
    let mut points = Vec::new();
    let mut last: Option<(i64, bool, Vector3f)> = None;
    let mut segment = 0;
    let mut too_long = false;
    let mut sample = |v: &dyn ProcessorView, frame: &boxcars::Frame, _: usize, _: f32| {
        let next = Ok(TimeAdvance::NextFrame);
        if too_long {
            return next;
        }
        let time = frame.time;
        if !time.is_finite() || time < 0. || time > 21600. {
            last = None;
            return next;
        }
        let after_match = v
            .get_replicated_state_name()
            .ok()
            .and_then(|index| usize::try_from(index).ok())
            .and_then(|index| replay.names.get(index))
            .is_some_and(|name| {
                matches!(
                    name.as_str(),
                    "MatchEnded" | "PostMatch" | "GameOver" | "Ended"
                )
            });
        if after_match
            || v.get_game_state().is_some()
            || matches!(v.get_ball_has_been_hit(), Ok(false))
            || v.current_frame_demolish_events()
                .iter()
                .any(|d| d.victim == player)
        {
            last = None;
            return next;
        }
        let ms = (time * 1000.).round() as i64;
        if last
            .as_ref()
            .is_some_and(|(prior, _, _)| ms >= *prior && ms - prior < 250)
        {
            return next;
        }
        let (Ok(body), Ok(blue)) = (
            v.get_normalized_player_rigid_body(&player),
            v.get_player_is_team_0(&player),
        ) else {
            last = None;
            return next;
        };
        let Some(location) = vec(&body.location) else {
            last = None;
            return next;
        };
        if last.as_ref().is_none_or(|(t, team, pos)| {
            let dt = ms - t;
            let p = body.location;
            let dist =
                ((pos.x - p.x).powi(2) + (pos.y - p.y).powi(2) + (pos.z - p.z).powi(2)).sqrt();
            dt <= 0 || dt > 1500 || blue != *team || dist > 350. + 2.8 * dt as f32
        }) {
            segment += 1;
        }
        let mut point =
            json!({"ms":ms,"segment":segment,"TeamNum":if blue {0} else {1},"Location":location});
        physics(&mut point, &body, false);
        if let Ok(ball) = v.get_normalized_ball_rigid_body() {
            if let Some(location) = vec(&ball.location) {
                point["BallLocation"] = location;
            }
            physics(&mut point, &ball, true);
        }
        let [blue_count, orange_count] = v.current_in_game_team_player_counts();
        if (1..=8).contains(&blue_count) && (1..=8).contains(&orange_count) {
            point["BlueCount"] = json!(blue_count);
            point["OrangeCount"] = json!(orange_count);
        }
        for (key, value) in [
            ("Throttle", v.get_throttle(&player)),
            ("Steer", v.get_steer(&player)),
            ("CameraPitch", v.get_camera_pitch(&player)),
            ("CameraYaw", v.get_camera_yaw(&player)),
        ] {
            if let Ok(n) = value {
                point[key] = json!(n);
            }
        }
        for (key, value) in [
            ("Jump", v.get_jump_active(&player)),
            ("DoubleJump", v.get_double_jump_active(&player)),
            ("Dodge", v.get_dodge_active(&player)),
        ] {
            if let Ok(n) = value {
                point[key] = json!(n & 1 != 0);
            }
        }
        for (key, value) in [
            ("DodgeImpulse", v.get_dodge_impulse(&player)),
            ("DodgeTorque", v.get_dodge_torque(&player)),
        ] {
            if let Some(value) = value.ok().and_then(|(x, y, z)| xyz(x, y, z)) {
                point[key] = value;
            }
        }
        last = Some((ms, blue, body.location));
        points.push(point);
        too_long = points.len() > MAX_POINTS;
        next
    };
    ReplayProcessor::new(&replay)
        .and_then(|mut p| p.process(&mut sample))
        .map_err(|_| UNSUPPORTED)?;
    if points.is_empty() || too_long {
        return Err(UNSUPPORTED);
    }
    let duration = frames
        .last()
        .map(|f| (f.time * 1000.).round() as i64)
        .ok_or(UNSUPPORTED)?;
    if !(0..=21_600_000).contains(&duration) {
        return Err(UNSUPPORTED);
    }
    let output = serde_json::to_vec(&json!({"id":match_id,"date":date,"startEpoch":epoch,"durationMs":duration,"arena":arena,"points":points})).map_err(|_| UNSUPPORTED)?;
    if output.len() > 16 * 1024 * 1024 {
        return Err(UNSUPPORTED);
    }
    io::stdout()
        .lock()
        .write_all(&output)
        .map_err(|_| UNSUPPORTED)
}

fn main() -> std::process::ExitCode {
    std::process::ExitCode::from(run().err().unwrap_or(0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_only_the_paired_primary_platform_account() {
        let epic = RemoteId::Epic("AABB00112233445566778899CCDDEEFF".to_owned());
        assert!(linked("Epic|aabb00112233445566778899ccddeeff|0", &epic));
        assert!(!linked("Epic|aabb00112233445566778899ccddeeff|1", &epic));
        assert!(!linked("Epic|aabb00112233445566778899ccddee00|0", &epic));
        let steam = RemoteId::Steam(76561198000000000);
        assert!(linked("Steam|76561198000000000|0", &steam));
        assert!(!linked("Steam|76561198000000000|0", &epic));
    }
}
