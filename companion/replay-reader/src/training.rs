//! Opt-in local analysis of full Soccar matches. Only file-local seats
//! cross the process boundary. This module is absent from the Companion.
use super::*;
use std::collections::HashSet;
use subtr_actor::{
    Collector, PlayerStatEventKind, ReplayGameMode, ReplayGameType, ReplayGameTypeDetails,
    stats::{
        LivePlayState, TouchState,
        analysis_graph::{AnalysisNodeCollector, graph_with_builtin_analysis_nodes},
    },
};

fn soccar(details: &ReplayGameTypeDetails, size: usize) -> bool {
    if details.game_mode != ReplayGameMode::Soccar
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
        Some(1 | 10) => size == 1,
        Some(2 | 11) => size == 2,
        Some(3 | 12 | 13) => size == 3,
        Some(4) => size == 4,
        // Tournament and private/LAN games have no fixed slot count.
        Some(6 | 22 | 34) | None => true,
        Some(0) => matches!(
            details.game_type,
            ReplayGameType::Lan | ReplayGameType::Private | ReplayGameType::Tournament
        ),
        _ => false,
    }
}

fn lineup(rows: &[Vec<(String, HeaderProp)>]) -> Option<usize> {
    let mut counts = [0, 0];
    for row in rows {
        let Some(HeaderProp::Int(side @ 0..=1)) = prop(row, "Team") else {
            return None;
        };
        if matches!(prop(row, "bBot"), Some(HeaderProp::Bool(true)))
            || ["LocalId", "LocalID", "SplitscreenID"].iter().any(|key| {
                prop(row, key)
                    .is_some_and(|v| !matches!(v, HeaderProp::Int(0) | HeaderProp::QWord(0)))
            })
        {
            return None;
        }
        counts[*side as usize] += 1;
    }
    (counts[0] == counts[1] && (1..=4).contains(&counts[0])).then_some(counts[0])
}

fn identity(replay: &boxcars::Replay, frames: &[boxcars::Frame]) -> Result<Option<String>, u8> {
    // The header Id identifies a file. Only MatchGUID identifies the same
    // match across different players' recordings.
    let mut shared = string_header(replay, "MatchGUID").and_then(guid);
    let mut conflict = false;
    let field = |name: &str| {
        replay
            .objects
            .iter()
            .position(|s| s.eq_ignore_ascii_case(name))
    };
    let guid_key = field("ProjectX.GRI_X:MatchGUID");
    let bot_key = field("Engine.PlayerReplicationInfo:bBot");
    for update in frames.iter().flat_map(|f| &f.updated_actors) {
        let key = Some(usize::from(update.object_id));
        match &update.attribute {
            Attribute::UniqueId(u) if u.local_id != 0 => return Err(NO_PLAYER_DATA),
            Attribute::Reservation(r) if r.unique_id.local_id != 0 => return Err(NO_PLAYER_DATA),
            Attribute::Boolean(true) if key == bot_key => return Err(NO_PLAYER_DATA),
            Attribute::String(value) if key == guid_key => {
                if let Some(id) = guid(value) {
                    conflict |= shared.as_ref().is_some_and(|prev| *prev != id);
                    shared = Some(id);
                }
            }
            _ => {}
        }
    }
    Ok(if conflict { None } else { shared })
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
    if frames.is_empty() || !replay.game_type.ends_with("Replay_Soccar_TA") {
        return Err(UNSUPPORTED);
    }
    if frames.len() > 100_000 || frames.iter().any(|f| !(0.0..=21600.).contains(&f.time)) {
        return Err(LIMIT);
    }
    let size = match header(replay, "PlayerStats") {
        Some(HeaderProp::Array(stats)) => lineup(stats).ok_or(NO_PLAYER_DATA)?,
        _ => return Err(NO_METADATA),
    };
    let shared = identity(replay, frames)?;
    let arena = string_header(replay, "MapName")
        .filter(|s| {
            s.len() <= 66
                && s.to_ascii_lowercase().ends_with("_p")
                && s.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
        })
        .ok_or(NO_METADATA)?;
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
    let mut observed = HashSet::new();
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
    let mut processor = ReplayProcessor::new(replay).map_err(|_| UNSUPPORTED)?;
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
        for id in v.iter_player_ids_in_order() {
            if !observed.contains(id) {
                observed.insert(id.clone());
            }
        }
        if observed.len() > size * 2 {
            conflict = true;
            return next;
        }
        if roster.is_empty()
            && v.current_in_game_team_player_counts() == [size, size]
            && v.player_count() == size * 2
        {
            let mut seen = HashSet::new();
            for blue in [true, false] {
                for p in v
                    .iter_player_ids_in_order()
                    .filter(|p| v.get_player_is_team_0(p).ok() == Some(blue))
                {
                    if !series::guest_key(p).is_some_and(|key| seen.insert(key)) {
                        conflict = true;
                        return next;
                    }
                    roster.push(p.clone());
                }
            }
            if roster.len() != size * 2 {
                roster.clear();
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
        for (index, p) in roster.iter().enumerate() {
            let Ok(blue) = v.get_player_is_team_0(p) else {
                cut = true;
                return next;
            };
            if blue != (index < size) {
                conflict = true;
                return next;
            }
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
    // Standard files often stop before the post-match state. In that case
    // require an expired clock and a decided, independently verified score.
    let official = match header(replay, "Goals") {
        Some(HeaderProp::Array(g)) => Some(g.len()),
        _ => None,
    };
    let score_matches = corroborated_score(
        [header(replay, "Team0Score"), header(replay, "Team1Score")],
        goals,
    );
    let decided = expired && goals[0] != goals[1] && score_matches;
    let details = processor.get_replay_game_type_details();
    if conflict
        || !advanced
        || !soccar(&details, size)
        || samples.len() < 15
        || events.len() > 16_000
        || (!decided
            && !ended
            && !matches!(header(replay, "WinningTeam"), Some(HeaderProp::Int(0 | 1))))
        || official.is_some_and(|total| total != goals[0] + goals[1])
    {
        return Err(NO_PLAYER_DATA);
    }
    events.sort_by_key(|e| e["t"].as_i64());
    events.dedup();
    Ok(
        json!({"version":1,"matchId":shared,"startedAt":epoch,"date":date,"arena":arena,
        "ranked":details.game_type == ReplayGameType::Ranked,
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
    }

    #[test]
    fn practice_extra_and_unknown_modes_are_not_training_evidence() {
        for playlist in [8, 9, 17, 18, 27, 38, 73, 999] {
            let details =
                ReplayGameTypeDetails::from_signals(Some("Casual".into()), Some(playlist), None)
                    .with_game_mode_signals(Some("GameInfo_Soccar".into()), None);
            assert!(!soccar(&details, 2));
        }
        assert!(!soccar(&ReplayGameTypeDetails::default(), 1));
    }

    #[test]
    fn balanced_human_rosters_only() {
        let row = |team| vec![("Team".into(), HeaderProp::Int(team))];
        for size in 1..=4 {
            let rows: Vec<_> = (0..2 * size).map(|n| row((n % 2) as i32)).collect();
            assert_eq!(lineup(&rows), Some(size));
            assert_eq!(lineup(&rows[1..]), None);
        }
        assert_eq!(lineup(&[]), None);
        assert_eq!(lineup(&[row(0), row(2)]), None);
        for flag in [
            ("bBot".into(), HeaderProp::Bool(true)),
            ("SplitscreenID".into(), HeaderProp::Int(1)),
            ("LocalID".into(), HeaderProp::QWord(2)),
        ] {
            let mut seat = row(1);
            seat.push(flag);
            assert_eq!(lineup(&[row(0), seat]), None);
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
