//! Opt-in local analysis of recorded Soccar play. Only file-local seats
//! cross the process boundary. This module is absent from the Companion.
use super::*;
use std::collections::HashMap;
use subtr_actor::{
    Collector, PlayerStatEventKind, ReplayGameMode, ReplayGameType, ReplayGameTypeDetails,
    stats::{
        LivePlayState, TouchState,
        analysis_graph::{AnalysisNodeCollector, graph_with_builtin_analysis_nodes},
    },
};

const BAD_ROSTER: u8 = 21;
const MISSING_ROSTER: u8 = 22;
const INVALID_MAP: u8 = 23;
const BOT_OR_SPLIT: u8 = 24;
const ROSTER_CONFLICT: u8 = 27;
const NO_CLOCK_PROGRESS: u8 = 28;
const UNSUPPORTED_MODE: u8 = 29;
const TOO_FEW_SAMPLES: u8 = 30;
const TOO_MANY_EVENTS: u8 = 31;
const GOAL_MISMATCH: u8 = 33;

fn fixed_size(playlist: Option<i32>) -> Option<usize> {
    match playlist {
        Some(1 | 10) => Some(1),
        Some(2 | 11) => Some(2),
        Some(3 | 12 | 13) => Some(3),
        Some(4) => Some(4),
        _ => None,
    }
}

fn soccar(details: &ReplayGameTypeDetails, size: usize) -> bool {
    // Older variants can reuse GameInfo_Soccar. Check the ball separately
    // because the game-info class takes precedence in the combined result.
    let ball_mode = ReplayGameTypeDetails::default()
        .with_game_mode_signals(None, details.ball_archetype.clone())
        .game_mode;
    if details.game_mode != ReplayGameMode::Soccar
        || !matches!(ball_mode, ReplayGameMode::Unknown | ReplayGameMode::Soccar)
        || !matches!(
            details.game_type,
            ReplayGameType::Ranked
                | ReplayGameType::Casual
                | ReplayGameType::Private
                | ReplayGameType::Lan
                | ReplayGameType::Tournament
        )
    {
        return false;
    }
    match details.playlist_id {
        // RLCS LAN recordings can use playlist 24. Do not infer Soccar
        // or LAN from that number alone.
        Some(24) => details.game_type == ReplayGameType::Lan,
        // Tournament and private/LAN games have no fixed slot count.
        Some(6 | 22 | 34) | None => true,
        Some(0) => matches!(
            details.game_type,
            ReplayGameType::Lan | ReplayGameType::Private | ReplayGameType::Tournament
        ),
        other => fixed_size(other) == Some(size),
    }
}

type StatRow = Vec<(String, HeaderProp)>;

fn spectator(row: &[(String, HeaderProp)]) -> bool {
    matches!(prop(row, "Team"), Some(HeaderProp::Int(-1)))
}

// subtr-actor discovers teams from the first ~10s of network actors. The
// scoreboard can be absent, partial, or missing its Team fields. Use these
// counts only to know when to look for a complete, balanced live roster.
fn lineup(rows: &[StatRow], network: [usize; 2], playlist: Option<i32>) -> Result<usize, u8> {
    if network.iter().any(|n| *n > 4) {
        return Err(BAD_ROSTER);
    }
    let mut slots = 0usize;
    let mut counts = [0, 0];
    for row in rows {
        if matches!(prop(row, "bBot"), Some(HeaderProp::Bool(true)))
            || ["LocalId", "LocalID", "SplitscreenID"].iter().any(|key| {
                prop(row, key)
                    .is_some_and(|v| !matches!(v, HeaderProp::Int(0) | HeaderProp::QWord(0)))
            })
        {
            return Err(BOT_OR_SPLIT);
        }
        // Broadcast replays can include observers in PlayerStats. Only
        // an explicit -1 is a spectator. Missing Team still needs a seat.
        if spectator(row) {
            continue;
        }
        slots += 1;
        match prop(row, "Team") {
            Some(HeaderProp::Int(side @ 0..=1)) => counts[*side as usize] += 1,
            None => {}
            _ => return Err(BAD_ROSTER),
        }
    }
    let size =
        fixed_size(playlist).unwrap_or_else(|| network[0].max(network[1]).max(slots.div_ceil(2)));
    if size == 0 {
        return Err(MISSING_ROSTER);
    }
    if size > 4 || slots > 2 * size || counts.iter().any(|&n| n > size) {
        return Err(BAD_ROSTER);
    }
    if network.iter().any(|&n| n > size) {
        return Err(ROSTER_CONFLICT);
    }
    Ok(size)
}

// The live actors, never row order or display names, determine the seats.
// Check all usable scoreboard evidence against those actors before sampling.
fn corroborates_roster(rows: &[StatRow], roster: &[RemoteId], size: usize) -> bool {
    if !(1..=4).contains(&size) || roster.len() != size * 2 {
        return false;
    }
    let mut teams = HashMap::new();
    for (i, id) in roster.iter().enumerate() {
        if matches!(id, RemoteId::Epic(s) if s.bytes().all(|b| b == b'0')) {
            return false;
        }
        let Some(key) = series::guest_key(id) else {
            return false;
        };
        if teams.insert(key, i / size).is_some() {
            return false;
        }
    }
    // Check observers first, while every active identity is still present.
    if rows
        .iter()
        .filter(|row| spectator(row))
        .any(|row| context::header_key(row).is_some_and(|key| teams.contains_key(&key)))
    {
        return false;
    }
    let mut counts = [0, 0];
    for row in rows.iter().filter(|row| !spectator(row)) {
        let side = match prop(row, "Team") {
            Some(HeaderProp::Int(n @ 0..=1)) => Some(*n as usize),
            _ => None,
        };
        if let Some(key) = context::header_key(row) {
            let Some(team) = teams.remove(&key) else {
                return false;
            };
            if side.is_some_and(|s| s != team) {
                return false;
            }
            counts[team] += 1;
        } else if let Some(team) = side {
            counts[team] += 1;
        }
    }
    counts.iter().all(|&n| n <= size)
}

fn identity(
    objects: &[String],
    header_guid: Option<&str>,
    frames: &[boxcars::Frame],
) -> Result<Option<String>, u8> {
    // The header Id identifies a file. Only MatchGUID identifies the same
    // match across different players' recordings.
    let mut shared = header_guid.and_then(guid);
    let mut playlist = None;
    let field = |name: &str| objects.iter().position(|s| s.eq_ignore_ascii_case(name));
    let guid_key = field("ProjectX.GRI_X:MatchGUID");
    let bot_key = field("Engine.PlayerReplicationInfo:bBot");
    let playlist_key = field("ProjectX.GRI_X:ReplicatedGamePlaylist");
    for update in frames.iter().flat_map(|f| &f.updated_actors) {
        let key = Some(usize::from(update.object_id));
        match &update.attribute {
            Attribute::UniqueId(u) if u.local_id != 0 => return Err(BOT_OR_SPLIT),
            Attribute::Reservation(r) if r.unique_id.local_id != 0 => return Err(BOT_OR_SPLIT),
            Attribute::Boolean(true) if key == bot_key => return Err(BOT_OR_SPLIT),
            Attribute::Int(value) if key == playlist_key => {
                if playlist.replace(*value).is_some_and(|n| n != *value) {
                    return Err(UNSUPPORTED_MODE);
                }
            }
            Attribute::String(value) if key == guid_key => {
                if let Some(id) = guid(value) {
                    if shared.as_ref().is_some_and(|prev| *prev != id) {
                        return Err(ROSTER_CONFLICT);
                    }
                    shared = Some(id);
                }
            }
            _ => {}
        }
    }
    Ok(shared)
}

fn point(p: &Vector3f) -> Option<[i32; 3]> {
    let xyz = [p.x, p.y, p.z];
    xyz.iter()
        .all(|n| n.is_finite() && n.abs() <= 30000.)
        .then(|| xyz.map(|n| n.round() as i32))
}

fn car(view: &dyn ProcessorView, remote: &RemoteId, seat: &str) -> Option<Value> {
    let body = view.get_normalized_player_rigid_body(remote).ok()?;
    let mut row = json!({"id":seat,"p":point(&body.location)?});
    if let Ok(boost) = view.get_player_boost_percentage(remote)
        && (0.0..=100.).contains(&boost)
    {
        row["boost"] = json!(boost.round() as u8);
    }
    if let Some(v) = body.linear_velocity
        && v.x.hypot(v.y).hypot(v.z) <= 2600.
    {
        row["v"] = json!(point(&v)?);
    }
    let q = body.rotation;
    let length = q.x.hypot(q.y).hypot(q.z).hypot(q.w);
    let dx = 1. - 2. * (q.y * q.y + q.z * q.z);
    let dy = 2. * (q.x * q.y + q.w * q.z);
    let flat = dx.hypot(dy);
    if (length - 1.).abs() < 0.01 && flat >= 0.7 {
        let round = |x: f32| (f64::from(x / flat) * 10000.).round() / 10000.;
        row["facing"] = json!([round(dx), round(dy)]);
    }
    Some(row)
}

fn ms(time: f32) -> i64 {
    (time * 1000.).round() as i64
}

fn sample_tick(time: f32, previous: i64) -> Option<i64> {
    // Keep the measurement close to its timestamp. Resuming at 2.95s
    // must never turn a 50ms step into an apparent second of driving.
    let tick = time.floor() as i64 * 1000;
    (tick > previous && ms(time) - tick <= 100).then_some(tick)
}

fn corroborated_score(scores: [Option<&HeaderProp>; 2], goals: [usize; 2]) -> bool {
    scores
        .into_iter()
        .zip(goals)
        .all(|(score, goals)| match score {
            // Zero-valued Unreal properties are often omitted.
            None => goals == 0,
            Some(HeaderProp::Int(n)) => usize::try_from(*n) == Ok(goals),
            _ => false,
        })
}

fn decode(replay: &boxcars::Replay) -> Result<Value, u8> {
    let frames = &replay.network_frames.as_ref().ok_or(UNSUPPORTED)?.frames;
    if frames.is_empty() {
        return Err(UNSUPPORTED);
    }
    if !replay.game_type.ends_with("Replay_Soccar_TA") {
        return Err(UNSUPPORTED_MODE);
    }
    if frames.len() > 100_000 || frames.iter().any(|f| !(0.0..=21600.).contains(&f.time)) {
        return Err(LIMIT);
    }
    let rows: &[StatRow] = match header(replay, "PlayerStats") {
        Some(HeaderProp::Array(stats)) => stats,
        None => &[],
        _ => return Err(BAD_ROSTER),
    };
    let shared = identity(&replay.objects, string_header(replay, "MatchGUID"), frames)?;
    let arena = string_header(replay, "MapName")
        .filter(|s| {
            s.len() <= 66
                && s.to_ascii_lowercase().ends_with("_p")
                && s.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
        })
        .ok_or(INVALID_MAP)?;
    let mut processor = ReplayProcessor::new(replay).map_err(|_| UNSUPPORTED)?;
    let size = lineup(
        rows,
        [processor.team_zero.len(), processor.team_one.len()],
        processor.get_replay_game_type_details().playlist_id,
    )?;
    let date = string_header(replay, "Date")
        .filter(|s| {
            s.len() == 19
                && s.bytes()
                    .all(|c| c.is_ascii_digit() || b" :-/".contains(&c))
        })
        .unwrap_or("");
    let epoch = match header(replay, "MatchStartEpoch") {
        Some(HeaderProp::QWord(n)) => Some(*n),
        Some(HeaderProp::Int(n)) => u64::try_from(*n).ok(),
        _ => None,
    }
    .filter(|n| (1_420_070_400..4_102_444_800).contains(n))
    .map(|n| n * 1000);
    let seats: Vec<_> = (0..size * 2)
        .map(|i| format!("{}{}", if i < size { 'b' } else { 'o' }, i % size))
        .collect();
    let players: Vec<_> = seats
        .iter()
        .enumerate()
        .map(|(i, id)| json!({"id":id,"team":i/size}))
        .collect();
    let mut roster: Vec<RemoteId> = Vec::new();
    let mut observed = HashMap::new();
    let mut samples = Vec::new();
    let mut events = Vec::new();
    let mut conflict = false;
    let mut ended = false;
    let mut last_tick = -1000;
    let mut previous = 0.;
    let mut cut = true;
    let mut goals = [0usize, 0];
    let mut clock = None;
    let mut expired = false;
    let mut advanced = false;
    let mut graph = AnalysisNodeCollector::new(
        graph_with_builtin_analysis_nodes(["touch_state"]).map_err(|_| UNSUPPORTED)?,
    );
    let mut collect = |v: &dyn ProcessorView, f: &boxcars::Frame, i: usize, _: f32| {
        let next = Ok(TimeAdvance::NextFrame);
        if conflict || ended || events.len() > 16_000 {
            return next;
        }
        graph.process_frame(v, f, i, f.time)?;
        let state = v
            .get_replicated_state_name()
            .ok()
            .and_then(|n| replay.names.get(n as usize))
            .map(String::as_str);
        ended = matches!(
            state,
            Some("MatchEnded" | "PostMatch" | "GameOver" | "Ended")
        );
        cut |= !(0.0..=0.25).contains(&(f.time - previous));
        previous = f.time;
        // Track substitutions and side changes even between active plays.
        // A missing actor breaks the sample run until the same team returns.
        let mut complete = v.player_count() == size * 2;
        for id in v.iter_player_ids_in_order() {
            let Ok(blue) = v.get_player_is_team_0(id) else {
                complete = false;
                continue;
            };
            match observed.get(id) {
                Some(&prior) if prior != blue => {
                    conflict = true;
                    return next;
                }
                Some(_) => {}
                None => {
                    observed.insert(id.clone(), blue);
                }
            }
        }
        if observed.len() > size * 2 || v.player_count() > size * 2 {
            conflict = true;
            return next;
        }
        if roster.is_empty() && complete && v.current_in_game_team_player_counts() == [size, size] {
            for blue in [true, false] {
                for p in v
                    .iter_player_ids_in_order()
                    .filter(|p| observed.get(*p) == Some(&blue))
                {
                    roster.push(p.clone());
                }
                if blue && roster.len() != size {
                    conflict = true;
                    return next;
                }
            }
            if roster.len() != size * 2 || !corroborates_roster(rows, &roster, size) {
                conflict = true;
                return next;
            }
        }
        let seat = |id: &RemoteId, blue: bool| {
            roster
                .iter()
                .position(|p| p == id)
                .filter(|index| (*index < size) == blue)
                .map(|index| &seats[index])
        };
        let scored = v.current_frame_goal_events();
        if let [goal] = scored {
            let blue = goal.scoring_team_is_team_0;
            let mut marker =
                json!({"t":ms(goal.time),"label":if blue {"Blue goal"} else {"Orange goal"}});
            if let Some(id) = goal.player.as_ref().and_then(|p| seat(p, blue)) {
                marker["playerId"] = json!(id);
            }
            goals[usize::from(!blue)] += 1;
            events.push(marker);
        }
        let active = state == Some("Active")
            && !matches!(v.get_ball_has_been_hit(), Ok(false))
            && graph
                .graph()
                .state::<LivePlayState>()
                .is_some_and(|s| s.is_live_play);
        if active || !scored.is_empty() {
            for stat in v.current_frame_player_stat_events() {
                if stat.kind == PlayerStatEventKind::Shot
                    && let Some(id) = seat(&stat.player, stat.is_team_0)
                {
                    events.push(json!({"t":ms(stat.time),"label":"Shot","playerId":id}));
                }
            }
        }
        if !active
            || !complete
            || roster.len() != size * 2
            || v.current_in_game_team_player_counts() != [size, size]
        {
            cut = true;
            return next;
        }
        if let Ok(seconds) = v.get_seconds_remaining() {
            advanced |= clock.is_some_and(|n| n != seconds);
            expired |= advanced && seconds == 0;
            clock = Some(seconds);
        }
        for demo in v.current_frame_demolish_events() {
            cut = true;
            if let Some(index) = roster.iter().position(|p| *p == demo.attacker)
                && roster.contains(&demo.victim)
            {
                events
                    .push(json!({"t":ms(demo.time),"label":"Demolition","playerId":seats[index]}));
            }
        }
        if let Some(touches) = graph.graph().state::<TouchState>()
            && let [touch] = touches.touch_events.as_slice()
            && touch.closest_approach_distance.is_some_and(|d| d <= 15.)
            && touch.contact_world_hitbox_point.is_some()
            && v.current_frame_touch_events()
                .iter()
                .all(|e| e.team_is_team_0 == touch.team_is_team_0)
            && let Some(id) = touch
                .player
                .as_ref()
                .and_then(|p| seat(p, touch.team_is_team_0))
        {
            events.push(json!({"t":ms(touch.time),"label":"Touch","playerId":id}));
        }
        // Use the first actual observation of each elapsed second. Never
        // interpolate through a goal, missing roster, demo or camera replay.
        let Some(tick) = sample_tick(f.time, last_tick) else {
            return next;
        };
        if !v.current_frame_demolish_events().is_empty() {
            return next;
        }
        let Some(ball) = v
            .get_normalized_ball_rigid_body()
            .ok()
            .and_then(|body| point(&body.location))
        else {
            cut = true;
            return next;
        };
        let Some(cars) = roster
            .iter()
            .zip(&seats)
            .map(|(p, id)| car(v, p, id))
            .collect::<Option<Vec<_>>>()
        else {
            cut = true;
            return next;
        };
        let mut sample = json!({"t":tick,"ball":ball,"cars":cars});
        if cut || tick - last_tick != 1000 {
            sample["cut"] = json!(true);
        }
        samples.push(sample);
        cut = false;
        last_tick = tick;
        next
    };
    processor.process(&mut collect).map_err(|_| UNSUPPORTED)?;
    if conflict {
        return Err(ROSTER_CONFLICT);
    }
    if roster.len() != size * 2 {
        return Err(MISSING_ROSTER);
    }
    let details = processor.get_replay_game_type_details();
    if !soccar(&details, size) {
        return Err(UNSUPPORTED_MODE);
    }
    if !advanced {
        return Err(NO_CLOCK_PROGRESS);
    }
    if samples.len() < 31 {
        return Err(TOO_FEW_SAMPLES);
    }
    if events.len() > 16_000 {
        return Err(TOO_MANY_EVENTS);
    }
    // A missing finish is not an outcome. Keep measured play, but still
    // reject a recording that contradicts its own list of goals.
    let official = match header(replay, "Goals") {
        Some(HeaderProp::Array(g)) => Some(g.len()),
        _ => None,
    };
    if official.is_some_and(|total| total != goals[0] + goals[1]) {
        return Err(GOAL_MISMATCH);
    }
    let score_matches = corroborated_score(
        [header(replay, "Team0Score"), header(replay, "Team1Score")],
        goals,
    );
    let decided = expired && goals[0] != goals[1] && score_matches;
    let partial = !decided
        && !ended
        && !matches!(header(replay, "WinningTeam"), Some(HeaderProp::Int(0 | 1)));
    events.sort_by_key(|e| e["t"].as_i64());
    events.dedup();
    Ok(
        json!({"version":1,"matchId":shared,"startedAt":epoch,"date":date,"arena":arena,
        "ranked":details.game_type == ReplayGameType::Ranked,"partial":partial,
        "size":size,"players":players,"frames":samples,"events":events}),
    )
}

// A ZIP member is already a complete raw replay. Keep it in memory only,
// and enforce the limit on bytes actually delivered by the decompressor.
pub(super) fn read_body(input: impl Read) -> Result<boxcars::Replay, u8> {
    let mut bytes = Vec::new();
    input
        .take(MAX_BODY_FILE + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| UNSUPPORTED)?;
    if bytes.len() as u64 > MAX_BODY_FILE {
        return Err(LIMIT);
    }
    // A header-only recovery cannot provide the positions needed to train.
    let mut replay = parse_replay(&bytes).ok_or(UNSUPPORTED)?;
    let network = replay.network_frames.as_mut().ok_or(UNSUPPORTED)?;
    normalize_clock(&mut network.frames);
    Ok(replay)
}

pub(super) fn export(replay: &boxcars::Replay) -> Result<(), u8> {
    let bytes = serde_json::to_vec(&decode(replay)?).map_err(|_| UNSUPPORTED)?;
    if bytes.len() > 16 * 1024 * 1024 {
        return Err(LIMIT);
    }
    io::stdout()
        .lock()
        .write_all(&bytes)
        .map_err(|_| UNSUPPORTED)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_input_rejects_truncation_preambles_and_oversized_streams() {
        assert_eq!(read_body(io::empty()).unwrap_err(), UNSUPPORTED);
        assert_eq!(
            read_body(br#"{"training":true}"#.as_slice()).unwrap_err(),
            UNSUPPORTED
        );
        assert_eq!(read_body(io::repeat(0)).unwrap_err(), LIMIT);
    }

    #[test]
    fn public_slots_follow_the_playlist_and_private_games_can_vary() {
        for (playlist, size) in [(1, 1), (11, 2), (13, 3), (4, 4)] {
            let details = ReplayGameTypeDetails::from_signals(None, Some(playlist), None);
            assert!(soccar(&details, size));
            assert!(!soccar(&details, size % 4 + 1));
        }
        for (style, playlist) in [("Private", 6), ("Tournament", 22), ("LAN", 6)] {
            let details =
                ReplayGameTypeDetails::from_signals(Some(style.into()), Some(playlist), None)
                    .with_game_mode_signals(Some("GameInfo_Soccar".into()), None);
            assert!(soccar(&details, 2));
            assert!(soccar(&details, 3));
        }
        let lan = ReplayGameTypeDetails::from_signals(Some("LAN".into()), Some(24), None);
        assert!(!soccar(&lan, 3));
        assert!(soccar(
            &lan.with_game_mode_signals(Some("GameInfo_Soccar".into()), None),
            3
        ));
        assert!(!soccar(
            &lan.with_game_mode_signals(Some("GameInfo_Basketball".into()), None),
            3
        ));
    }

    #[test]
    fn practice_extra_and_unknown_modes_are_not_training_evidence() {
        for playlist in [8, 9, 17, 18, 24, 27, 38, 73, 999] {
            let details =
                ReplayGameTypeDetails::from_signals(Some("Casual".into()), Some(playlist), None)
                    .with_game_mode_signals(Some("GameInfo_Soccar".into()), None);
            assert!(!soccar(&details, 2));
        }
        assert!(!soccar(&ReplayGameTypeDetails::default(), 1));
        let puck = ReplayGameTypeDetails::from_signals(Some("LAN".into()), Some(24), None)
            .with_game_mode_signals(Some("GameInfo_Soccar".into()), Some("Ball_Puck".into()));
        assert!(!soccar(&puck, 3));
    }

    #[test]
    fn network_flags_and_conflicting_evidence_block_training_without_player_stats() {
        let objects = [
            "ProjectX.GRI_X:MatchGUID".into(),
            "Engine.PlayerReplicationInfo:bBot".into(),
            "ProjectX.GRI_X:ReplicatedGamePlaylist".into(),
        ];
        let update = |key, attribute| boxcars::UpdatedAttribute {
            actor_id: boxcars::ActorId(1),
            stream_id: boxcars::StreamId(1),
            object_id: boxcars::ObjectId(key),
            attribute,
        };
        let guid = "1234567890abcdef1234567890abcdef";
        let check = |updated_actors| {
            let frame = boxcars::Frame {
                time: 1.,
                delta: 0.03,
                new_actors: vec![],
                deleted_actors: vec![],
                updated_actors,
            };
            identity(&objects, Some(guid), &[frame])
        };
        assert_eq!(
            check(vec![update(
                0,
                Attribute::String(guid.to_ascii_uppercase())
            )]),
            Ok(Some(guid.into()))
        );
        assert_eq!(
            check(vec![update(0, Attribute::String("a".repeat(32)))]),
            Err(ROSTER_CONFLICT)
        );
        assert_eq!(
            check(vec![update(1, Attribute::Boolean(true))]),
            Err(BOT_OR_SPLIT)
        );
        let split = boxcars::UniqueId {
            system_id: 1,
            remote_id: RemoteId::Steam(1),
            local_id: 1,
        };
        assert_eq!(
            check(vec![update(3, Attribute::UniqueId(Box::new(split)))]),
            Err(BOT_OR_SPLIT)
        );
        assert_eq!(
            check(vec![
                update(2, Attribute::Int(10)),
                update(2, Attribute::Int(11))
            ]),
            Err(UNSUPPORTED_MODE)
        );
    }

    #[test]
    fn network_teams_can_supply_missing_player_stats_rows_or_teams() {
        let row = |team| vec![("Team".into(), HeaderProp::Int(team))];
        for size in 1..=4 {
            let rows: Vec<_> = (0..2 * size).map(|n| row((n % 2) as i32)).collect();
            assert_eq!(lineup(&rows, [size; 2], None), Ok(size));
            assert_eq!(lineup(&rows[1..], [size; 2], None), Ok(size));
            assert_eq!(lineup(&[], [size; 2], None), Ok(size));
        }
        assert_eq!(lineup(&[vec![], row(1)], [1, 1], None), Ok(1));
        // Wait for all the playlist's seats even when an actor is late.
        assert_eq!(lineup(&[], [1, 1], Some(11)), Ok(2));
        assert_eq!(lineup(&[], [0, 0], None), Err(MISSING_ROSTER));
        assert_eq!(lineup(&[], [5, 5], None), Err(BAD_ROSTER));
        assert_eq!(lineup(&[], [2, 2], Some(10)), Err(ROSTER_CONFLICT));
        for invalid in [row(0), row(2)] {
            assert_eq!(lineup(&[row(0), invalid], [1, 1], None), Err(BAD_ROSTER));
        }
        for flag in [
            ("bBot".into(), HeaderProp::Bool(true)),
            ("SplitscreenID".into(), HeaderProp::Int(1)),
            ("LocalID".into(), HeaderProp::QWord(2)),
        ] {
            let mut seat = row(1);
            seat.push(flag);
            assert_eq!(lineup(&[row(0), seat], [1, 1], None), Err(BOT_OR_SPLIT));
        }
    }

    fn row(id: u64, team: Option<i32>) -> StatRow {
        let mut row = vec![
            (
                "Platform".into(),
                HeaderProp::Byte {
                    kind: "OnlinePlatform".into(),
                    value: Some("OnlinePlatform_Steam".into()),
                },
            ),
            ("OnlineID".into(), HeaderProp::QWord(id)),
        ];
        if let Some(n) = team {
            row.push(("Team".into(), HeaderProp::Int(n)));
        }
        row
    }

    #[test]
    fn broadcast_observers_are_never_seats_or_active_identities() {
        let roster: Vec<_> = (1..=6).map(RemoteId::Steam).collect();
        let mut rows: Vec<_> = (1..=6).map(|id| row(id, Some(i32::from(id > 3)))).collect();
        for id in 7..=10 {
            rows.push(row(id, Some(-1)));
            assert_eq!(lineup(&rows, [3, 3], Some(24)), Ok(3));
            assert!(corroborates_roster(&rows, &roster, 3));
        }
        rows[9] = row(1, Some(-1));
        assert!(!corroborates_roster(&rows, &roster, 3));
        rows.reverse();
        assert!(!corroborates_roster(&rows, &roster, 3));
        let unclassified: Vec<_> = (1..=9).map(|id| row(id, None)).collect();
        assert_eq!(lineup(&unclassified, [3, 3], None), Err(BAD_ROSTER));
    }

    #[test]
    fn known_header_ids_must_agree_with_network_teams_regardless_of_row_order() {
        let blue = RemoteId::Steam(1);
        let orange = RemoteId::Steam(2);
        let roster = [blue.clone(), orange.clone()];
        let check = |rows: &[StatRow]| corroborates_roster(rows, &roster, 1);
        assert!(check(&[]));
        assert!(check(&[row(2, None), row(1, Some(0))]));
        assert!(check(&[row(1, None)]));
        assert!(!check(&[row(2, Some(0)), row(1, Some(1))]));
        assert!(!check(&[row(2, None), row(2, None)]));
        assert!(!check(&[row(3, None)]));
        assert!(!check(&[
            row(1, None),
            vec![("Team".into(), HeaderProp::Int(0))]
        ]));
        for invalid in [
            blue.clone(),
            RemoteId::Steam(0),
            RemoteId::SplitScreen(1),
            RemoteId::Epic("0".repeat(32)),
        ] {
            assert!(!corroborates_roster(&[], &[blue.clone(), invalid], 1));
        }
    }

    #[test]
    fn final_scores_require_the_right_side_and_count() {
        let two = HeaderProp::Int(2);
        assert!(corroborated_score([Some(&two), None], [2, 0]));
        assert!(!corroborated_score([Some(&two), None], [0, 2]));
        assert!(!corroborated_score([Some(&two), None], [2, 1]));
    }

    #[test]
    fn late_resumes_and_duplicate_ticks_cannot_shorten_observation_windows() {
        assert_eq!(sample_tick(2.95, 1000), None);
        assert_eq!(sample_tick(3.02, 1000), Some(3000));
        assert_eq!(sample_tick(3.04, 3000), None);
        assert_eq!(sample_tick(4.04, 3000), Some(4000));
    }
}
