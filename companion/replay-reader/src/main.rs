mod boost;
mod coaching;
mod context;
mod mechanics;
mod series;
#[cfg(feature = "pro-training")]
mod training;

use boxcars::{Attribute, HeaderProp, RemoteId, RigidBody, Vector3f};
use serde_json::{Value, json};
use std::{
    env,
    fs::File,
    io::{self, Read, Seek, Write},
};
use subtr_actor::{ArenaGeometry, ProcessorView, ReplayProcessor, TimeAdvance};

const UNSUPPORTED: u8 = 4;
const NO_OWNER: u8 = 3;
const LIMIT: u8 = 5;
const NO_METADATA: u8 = 6;
const NO_PLAYER_DATA: u8 = 7;
const MAX_POINTS: usize = 20_000;
const MAX_BODY_FILE: u64 = 32 * 1024 * 1024;
const COUNTERS: [&str; 5] = ["Score", "Goals", "Shots", "Assists", "Saves"];

fn parse_replay(bytes: &[u8]) -> Option<boxcars::Replay> {
    boxcars::ParserBuilder::new(bytes)
        .always_check_crc()
        .ignore_network_data_on_error()
        .parse()
        .ok()
}

fn read_replay(
    mut file: impl Read + Seek,
    source_size: u64,
) -> Result<(boxcars::Replay, bool), u8> {
    const MAX_HEADER: usize = 2 * 1024 * 1024;
    let mut oversized = source_size > MAX_BODY_FILE;
    if !oversized {
        let mut bytes = Vec::new();
        (&mut file)
            .take(MAX_BODY_FILE + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| UNSUPPORTED)?;
        oversized = bytes.len() as u64 > MAX_BODY_FILE;
        if !oversized {
            if let Some(replay) = parse_replay(&bytes) {
                return Ok((replay, false));
            }
        }
        file.rewind().map_err(|_| UNSUPPORTED)?;
    }
    // The header is an independently framed, checksummed section. The public parser also
    // expects a body, so pass ten empty lists for its body fields and disable network parsing.
    // Keep the original header length, CRC and bytes; a corrupt header still fails validation.
    let mut prefix = [0u8; 8];
    file.read_exact(&mut prefix).map_err(|_| UNSUPPORTED)?;
    let size = u32::from_le_bytes(prefix[..4].try_into().unwrap()) as usize;
    if size > MAX_HEADER {
        return Err(LIMIT);
    }
    let mut section = prefix.to_vec();
    section.resize(8 + size, 0);
    file.read_exact(&mut section[8..])
        .map_err(|_| UNSUPPORTED)?;
    let empty_body = [0u8; 40];
    section.extend_from_slice(&(empty_body.len() as u32).to_le_bytes());
    section.extend_from_slice(&boxcars::crc::calc_crc(&empty_body).to_le_bytes());
    section.extend_from_slice(&empty_body);
    let replay = boxcars::ParserBuilder::new(&section)
        .always_check_crc()
        .never_parse_network_data()
        .parse()
        .map_err(|_| UNSUPPORTED)?;
    Ok((replay, oversized))
}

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

fn prop<'a>(row: &'a [(String, HeaderProp)], key: &str) -> Option<&'a HeaderProp> {
    row.iter().find(|(k, _)| k == key).map(|(_, value)| value)
}

// Some older files still have a complete scoreboard even when the network stream cannot
// be decoded. Only an exact, unambiguous platform account is sufficient without that stream.
fn own_header<'a>(
    owner: &str,
    rows: &'a [Vec<(String, HeaderProp)>],
) -> Option<&'a [(String, HeaderProp)]> {
    let mut found = rows.iter().filter(|row| {
        let Some(HeaderProp::Byte {
            value: Some(platform),
            ..
        }) = prop(row, "Platform")
        else {
            return false;
        };
        match (platform.as_str(), prop(row, "OnlineID")) {
            ("OnlinePlatform_Steam", Some(HeaderProp::QWord(id))) => {
                linked(owner, &RemoteId::Steam(*id))
            }
            ("OnlinePlatform_Epic", Some(HeaderProp::Str(id))) => {
                linked(owner, &RemoteId::Epic(id.clone()))
            }
            _ => false,
        }
    });
    let row = found.next()?;
    if found.next().is_some()
        || matches!(prop(row, "bBot"), Some(HeaderProp::Bool(true)))
        || ["LocalId", "LocalID", "SplitscreenID"].iter().any(|key| {
            prop(row, key).is_some_and(|v| !matches!(v, HeaderProp::Int(0) | HeaderProp::QWord(0)))
        })
    {
        return None;
    }
    Some(row)
}

fn merge_header_score(summary: &mut Value, row: &[(String, HeaderProp)]) {
    for key in COUNTERS {
        if let Some(HeaderProp::Int(value @ 0..=10_000_000)) = prop(row, key) {
            summary[key] = json!(value);
        }
    }
    if let Some(HeaderProp::Int(team @ 0..=1)) = prop(row, "Team") {
        summary["TeamNum"] = json!(team);
    }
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

// Frame.time is the engine clock, which can already be many minutes into a server
// session at kickoff. All processors, UTC timestamps and window checks need the
// same elapsed clock, including the events computed by subtr-actor.
fn normalize_clock(frames: &mut [boxcars::Frame]) {
    if let Some(origin) = frames
        .first()
        .map(|f| f.time)
        .filter(|v| v.is_finite() && *v >= 0.)
    {
        for f in frames {
            f.time -= origin;
        }
    }
}

fn replay_duration(replay: &boxcars::Replay) -> Option<i64> {
    replay
        .network_frames
        .as_ref()
        .and_then(|n| n.frames.last())
        .map(|f| f.time)
        .or_else(
            || match (header(replay, "NumFrames"), header(replay, "RecordFPS")) {
                (Some(HeaderProp::Int(n)), Some(HeaderProp::Float(fps)))
                    if *n >= 0 && *fps > 0. =>
                {
                    Some(*n as f32 / fps)
                }
                _ => None,
            },
        )
        .filter(|s| s.is_finite() && *s >= 0.)
        .map(|s| (s * 1000.).round() as i64)
}

fn run() -> Result<(), u8> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if args.len() != 1 {
        return Err(UNSUPPORTED);
    }
    #[cfg(feature = "pro-training")]
    if args[0] == "--training-stdin" {
        return training::export(&training::read_body(io::stdin().lock())?);
    }
    let mut owner = String::new();
    io::stdin()
        .take(32768)
        .read_to_string(&mut owner)
        .map_err(|_| NO_OWNER)?;
    let file = File::open(&args[0]).map_err(|_| UNSUPPORTED)?;
    let size = file.metadata().map_err(|_| UNSUPPORTED)?.len();
    let (mut replay, oversized) = read_replay(file, size)?;
    if let Some(network) = &mut replay.network_frames {
        normalize_clock(&mut network.frames);
    }
    if owner.starts_with('{') {
        let input: Value = serde_json::from_str(&owner).map_err(|_| UNSUPPORTED)?;
        #[cfg(feature = "pro-training")]
        if input == json!({"training": true}) {
            return training::export(&replay);
        }
        let capture = input["capture"].as_str().filter(|s| {
            s.len() == 36
                && s.bytes().enumerate().all(|(i, b)| {
                    if [8, 13, 18, 23].contains(&i) {
                        b == b'-'
                    } else {
                        b.is_ascii_digit() || (b'a'..=b'f').contains(&b)
                    }
                })
                && guid(s).is_some()
        });
        if let Some(paired) = input["contextScoreboard"].as_str() {
            return context::export_header(&replay, paired, capture);
        }
        if let Some(paired) = input["context"].as_str() {
            return context::export(&replay, paired, capture);
        }
        return series::export(&replay, &owner);
    }
    let frames = replay
        .network_frames
        .as_ref()
        .map(|n| n.frames.as_slice())
        .unwrap_or_default();
    let header_row = match header(&replay, "PlayerStats") {
        Some(HeaderProp::Array(rows)) => own_header(&owner, rows),
        _ => None,
    };
    let header_guid = string_header(&replay, "MatchGUID").and_then(guid);
    let mut game_guid = header_guid.clone();
    let mut ambiguous_guid = false;
    let mut paired = None;
    for update in frames.iter().flat_map(|f| &f.updated_actors) {
        let identity = match &update.attribute {
            Attribute::UniqueId(id) => id.as_ref(),
            Attribute::Reservation(r) => &r.unique_id,
            Attribute::String(value) => {
                if replay
                    .objects
                    .get(usize::from(update.object_id))
                    .is_some_and(|key| key.eq_ignore_ascii_case("ProjectX.GRI_X:MatchGUID"))
                {
                    if let Some(id) = guid(value) {
                        if game_guid.as_ref().is_some_and(|prev| prev != &id) {
                            ambiguous_guid = true;
                        }
                        game_guid = Some(id);
                    }
                }
                continue;
            }
            _ => continue,
        };
        if linked(&owner, &identity.remote_id) {
            if identity.local_id != 0 {
                return Err(NO_OWNER);
            }
            paired = Some(identity.remote_id.clone());
        }
    }
    if paired.is_none() && header_row.is_none() {
        return Err(if oversized {
            LIMIT
        } else if replay.network_frames.is_none() {
            UNSUPPORTED
        } else {
            NO_OWNER
        });
    }
    // The archive identity must continue to match receipts produced by older companions.
    let match_id = header_guid
        .or_else(|| string_header(&replay, "Id").and_then(guid))
        .ok_or(NO_METADATA)?;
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
        return Err(NO_METADATA);
    }
    let mut points = Vec::new();
    let mut summary = json!({});
    let mut team_sizes = [[0usize; 9]; 9];
    let mut last: Option<(i64, bool, Vector3f)> = None;
    let mut segment = 0;
    let mut too_long = false;
    let expected_goals = match header(&replay, "Goals") {
        Some(HeaderProp::Array(rows)) => Some(rows.len()),
        _ => None,
    };
    let geometry = ArenaGeometry::for_replay_headers(&replay.properties);
    let mut boosts = boost::ReplayBoost::new(geometry.as_ref());
    let mut coaching = coaching::Coaching::default();
    let overtime_key = replay
        .objects
        .iter()
        .position(|s| s == "TAGame.GameEvent_Soccar_TA:bOverTime");
    let mut overtime = None;
    let mut traversed = false;
    // Skip expensive inference on exceptionally long or non-soccar recordings.
    // Their positions and scoreboards still follow the ordinary import path.
    let mut mechanics = (paired.is_some()
        && replay.game_type.ends_with("Replay_Soccar_TA")
        && !frames.is_empty()
        && frames.len() <= 100_000)
        .then(|| {
            mechanics::Mechanics::new(
                replay
                    .objects
                    .iter()
                    .any(|key| key == "TAGame.Car_TA:DodgesRefreshedCounter"),
                expected_goals,
            )
        })
        .flatten();
    let mut sample = |v: &dyn ProcessorView, frame: &boxcars::Frame, index: usize, _: f32| {
        let next = Ok(TimeAdvance::NextFrame);
        let Some(player) = paired.as_ref() else {
            return next;
        };
        let time = frame.time;
        if !time.is_finite() || time < 0. || time > 21600. {
            mechanics = None;
            last = None;
            return next;
        }
        if let Some(detector) = &mut mechanics
            && detector.frame(v, frame, index, player).is_none()
        {
            mechanics = None;
        }
        for (key, value) in [
            ("Score", v.get_player_match_score(player)),
            ("Goals", v.get_player_match_goals(player)),
            ("Shots", v.get_player_match_shots(player)),
            ("Assists", v.get_player_match_assists(player)),
            ("Saves", v.get_player_match_saves(player)),
        ] {
            if let Ok(n @ 0..=10_000_000) = value {
                summary[key] = json!(n);
            }
        }
        if let Ok(blue) = v.get_player_is_team_0(player) {
            summary["TeamNum"] = json!(if blue { 0 } else { 1 });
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
        let active = !after_match
            && v.get_game_state().is_none()
            && !matches!(v.get_ball_has_been_hit(), Ok(false));
        let touches = mechanics.as_ref().map(|m| m.touches()).unwrap_or_default();
        if let Some((actor, _)) = overtime
            && frame.deleted_actors.contains(&actor)
        {
            overtime = None;
        }
        for change in &frame.updated_actors {
            if Some(usize::from(change.object_id)) == overtime_key
                && let Attribute::Boolean(value) = change.attribute
            {
                overtime = Some((change.actor_id, value));
            }
        }
        coaching.frame(
            v,
            player,
            time,
            active,
            touches,
            overtime.map(|(_, value)| value),
        );
        if !after_match
            && v.get_game_state().is_none()
            && !v.current_frame_boost_pad_events().is_empty()
        {
            let team = v.get_player_is_team_0(player).ok();
            let has_car = v.get_normalized_player_rigid_body(player).is_ok();
            for event in v.current_frame_boost_pad_events() {
                boosts.observe(event, player, team, has_car);
                if active
                    && has_car
                    && let Some(blue) = team
                    && let Some((x, y, big)) = boosts.located_pickup(event, player)
                {
                    coaching.pickup(event.time, blue, x, y, big);
                }
            }
        }
        if too_long
            || after_match
            || v.get_game_state().is_some()
            || matches!(v.get_ball_has_been_hit(), Ok(false))
            || v.current_frame_demolish_events()
                .iter()
                .any(|d| &d.victim == player)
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
            team_sizes[blue_count][orange_count] += 1;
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
    if paired.is_some() {
        traversed = ReplayProcessor::new(&replay)
            .and_then(|mut p| p.process(&mut sample))
            .is_ok();
    }
    if !traversed {
        // A partial network traversal can leave stale counters and positions. Use only the
        // independently attributable header when the processor did not finish.
        points.clear();
        summary = json!({});
        mechanics = None;
        team_sizes = [[0; 9]; 9];
    }
    if let Some(row) = header_row {
        merge_header_score(&mut summary, row);
    }
    let has_score = COUNTERS.iter().any(|key| summary.get(key).is_some());
    let boost = traversed.then(|| boosts.finish()).flatten();
    let counts = mechanics.and_then(|detector| detector.finish(paired.as_ref()?, &mut coaching));
    let coaching = (traversed && !too_long && replay.game_type.ends_with("Replay_Soccar_TA"))
        .then(|| coaching.finish(expected_goals))
        .flatten();
    if too_long {
        points.clear();
    }
    if points.is_empty() && !has_score && counts.is_none() && boost.is_none() {
        return Err(if too_long || oversized {
            LIMIT
        } else {
            NO_PLAYER_DATA
        });
    }
    let duration = replay_duration(&replay);
    if duration.is_some_and(|ms| ms > 21_600_000) {
        return Err(LIMIT);
    }
    if epoch.is_none() && duration.is_none() {
        return Err(NO_METADATA);
    }
    let mut output = json!({"id":match_id,"date":date,"startEpoch":epoch,"durationMs":duration,"arena":arena,"points":points,
        "summary": summary, "matchGuid": if ambiguous_guid {None} else {game_guid}});
    if let Some(counts) = counts {
        output["mechanics"] = counts;
    }
    if let Some(boost) = boost {
        output["boost"] = boost;
    }
    if let Some(rows) = coaching {
        output["coaching"] = json!(rows);
    }
    if let Some((_, blue, orange)) = team_sizes
        .iter()
        .enumerate()
        .flat_map(|(blue, row)| {
            row.iter()
                .enumerate()
                .map(move |(orange, n)| (*n, blue, orange))
        })
        .filter(|(n, _, _)| *n > 0)
        .max()
    {
        output["BlueCount"] = json!(blue);
        output["OrangeCount"] = json!(orange);
    }
    let mut bytes = serde_json::to_vec(&output).map_err(|_| UNSUPPORTED)?;
    if bytes.len() > 16 * 1024 * 1024 {
        output.as_object_mut().unwrap().remove("coaching");
        bytes = serde_json::to_vec(&output).map_err(|_| UNSUPPORTED)?;
    }
    if bytes.len() > 16 * 1024 * 1024 {
        if !has_score && output.get("boost").is_none() && output.get("mechanics").is_none() {
            return Err(LIMIT);
        }
        output["points"] = json!([]);
        bytes = serde_json::to_vec(&output).map_err(|_| UNSUPPORTED)?;
    }
    io::stdout()
        .lock()
        .write_all(&bytes)
        .map_err(|_| UNSUPPORTED)
}

fn main() -> std::process::ExitCode {
    std::process::ExitCode::from(run().err().unwrap_or(0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn server_clock_offset_is_removed_from_all_replay_paths() {
        let frame = |time| boxcars::Frame {
            time,
            delta: 0.04,
            new_actors: vec![],
            deleted_actors: vec![],
            updated_actors: vec![],
        };
        let mut frames = [frame(1463.0), frame(1463.5), frame(1885.0)];
        normalize_clock(&mut frames);
        assert_eq!(frames.map(|f| f.time), [0., 0.5, 422.]);
    }

    #[test]
    fn recovers_only_crc_valid_bounded_headers_when_body_is_missing_or_oversized() {
        let mut header = Vec::new();
        header.extend_from_slice(&864_i32.to_le_bytes());
        header.extend_from_slice(&17_i32.to_le_bytes());
        for name in [b"Replay_Soccar_TA\0".as_slice(), b"None\0"] {
            header.extend_from_slice(&(name.len() as i32).to_le_bytes());
            header.extend_from_slice(name);
        }
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as i32).to_le_bytes());
        bytes.extend_from_slice(&boxcars::crc::calc_crc(&header).to_le_bytes());
        bytes.extend_from_slice(&header);
        for size in [bytes.len() as u64, 1_000_000_000] {
            let (replay, oversized) = read_replay(io::Cursor::new(&bytes), size).unwrap();
            assert_eq!(replay.game_type, "Replay_Soccar_TA");
            assert!(replay.network_frames.is_none());
            assert_eq!(oversized, size == 1_000_000_000);
        }
        bytes[4] ^= 1;
        assert_eq!(
            read_replay(io::Cursor::new(&bytes), 32).unwrap_err(),
            UNSUPPORTED
        );
        bytes[..4].copy_from_slice(&3_000_000_i32.to_le_bytes());
        assert_eq!(
            read_replay(io::Cursor::new(&bytes), 1_000_000_000).unwrap_err(),
            LIMIT
        );
    }

    #[test]
    fn headers_require_unique_platform_identity_and_copy_only_measured_fields() {
        let steam = 76561198000000000;
        let owner = "Steam|76561198000000000|0";
        let row = vec![
            (
                "Platform".into(),
                HeaderProp::Byte {
                    kind: "OnlinePlatform".into(),
                    value: Some("OnlinePlatform_Steam".into()),
                },
            ),
            ("OnlineID".into(), HeaderProp::QWord(steam)),
            ("Name".into(), HeaderProp::Str(owner.into())),
            ("Score".into(), HeaderProp::Int(141)),
            ("Shots".into(), HeaderProp::Int(0)),
            ("Saves".into(), HeaderProp::Int(-1)),
            ("Team".into(), HeaderProp::Int(1)),
        ];
        let rows = vec![row.clone()];
        let mut score = json!({});
        merge_header_score(&mut score, own_header(owner, &rows).unwrap());
        assert_eq!(score, json!({"Score":141,"Shots":0,"TeamNum":1}));
        assert!(own_header("Steam|76561198000000001|0", &rows).is_none());
        assert!(own_header("Steam|76561198000000000|1", &rows).is_none());
        assert!(own_header(owner, &[row.clone(), row.clone()]).is_none());
        let mut guest = row;
        guest.push(("LocalId".into(), HeaderProp::Int(1)));
        assert!(own_header(owner, &[guest]).is_none());
    }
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
