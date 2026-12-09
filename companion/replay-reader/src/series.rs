use super::*;
use subtr_actor::Collector;

// Console identities may appear in an authorized mixed-platform lineup. A numeric
// stable network ID can corroborate a scope. Display names and guest seats cannot.
fn series_linked(raw: &str, id: &RemoteId) -> bool {
    if linked(raw, id) {
        return true;
    }
    let mut fields = raw.split('|');
    let platform = fields.next();
    let identity = fields.next();
    if fields.next() != Some("0") || fields.next().is_some() {
        return false;
    }
    let numeric = match (platform, id) {
        (Some("Xbox" | "XboxOne"), RemoteId::Xbox(n)) => *n,
        (Some("PS4" | "PS5" | "PSN"), RemoteId::PlayStation(p)) => p.online_id,
        (Some("Switch"), RemoteId::Switch(p)) => p.online_id,
        (Some("PsyNet"), RemoteId::PsyNet(p)) => p.online_id,
        (Some("QQ"), RemoteId::QQ(n)) => *n,
        _ => return false,
    };
    numeric != 0 && identity.is_some_and(|s| s == numeric.to_string())
}

// The parent process supplies only one authorized series, already restricted to
// the replay's start time. Do not emit player identifiers, names or raw headers.
pub(super) fn export(replay: &boxcars::Replay, request: &str) -> Result<(), u8> {
    let input: Value = serde_json::from_str(request).map_err(|_| UNSUPPORTED)?;
    let teams = input["teams"].as_array().ok_or(UNSUPPORTED)?;
    let max_ms = input["maxMs"]
        .as_i64()
        .filter(|v| (0..=21_600_000).contains(v))
        .ok_or(UNSUPPORTED)?;
    let duration = input["duration"]
        .as_i64()
        .filter(|v| (0..=21_600_000).contains(v))
        .ok_or(UNSUPPORTED)?;
    if teams.len() != 2 {
        return Err(UNSUPPORTED);
    }
    let size = teams[0].as_array().ok_or(UNSUPPORTED)?.len();
    if !(1..=8).contains(&size) || teams[1].as_array().ok_or(UNSUPPORTED)?.len() != size {
        return Err(UNSUPPORTED);
    }
    let ids: Vec<&str> = teams
        .iter()
        .flat_map(|s| s.as_array().unwrap())
        .map(|id| id.as_str().ok_or(UNSUPPORTED))
        .collect::<Result<_, _>>()?;
    if ids.iter().enumerate().any(|(i, id)| ids[..i].contains(id)) {
        return Err(UNSUPPORTED);
    }
    let frames = replay
        .network_frames
        .as_ref()
        .map(|n| n.frames.as_slice())
        .unwrap_or_default();
    for update in frames.iter().flat_map(|f| &f.updated_actors) {
        let uid = match &update.attribute {
            Attribute::UniqueId(id) => id.as_ref(),
            Attribute::Reservation(r) => &r.unique_id,
            _ => continue,
        };
        if uid.local_id != 0 && ids.iter().any(|id| series_linked(id, &uid.remote_id)) {
            return Err(NO_OWNER);
        }
    }
    let mut rows = Vec::new();
    let mut retained_bytes = 0;
    let mut spacing = 1000;
    let mut previous = -1000;
    let mut final_seen = false;
    let mut network_roster_conflict = false;
    let geometry = ArenaGeometry::for_replay_headers(&replay.properties);
    let expected_goals = match header(replay, "Goals") {
        Some(HeaderProp::Array(g)) => Some(g.len()),
        _ => None,
    };
    let has_reset = replay
        .objects
        .iter()
        .any(|s| s == "TAGame.Car_TA:DodgesRefreshedCounter");
    let mut graph = (frames.len() <= 100000 && replay.game_type.ends_with("Replay_Soccar_TA"))
        .then(mechanics::Mechanics::graph)
        .flatten();
    let mut detectors: Vec<_> = ids
        .iter()
        .map(|_| Some(mechanics::PlayerMechanics::new(has_reset, expected_goals)))
        .collect();
    let mut boosts: Vec<_> = ids
        .iter()
        .map(|_| boost::ReplayBoost::new(geometry.as_ref()))
        .collect();
    let mut owners = Vec::new();
    let team_classes = ["Archetypes.Teams.Team0", "Archetypes.Teams.Team1"]
        .map(|class| replay.objects.iter().position(|name| name == class));
    let team_score_field = replay
        .objects
        .iter()
        .position(|name| name == "Engine.TeamInfo:Score");
    let mut team_actors = [None; 2];
    let mut team_scores = [None; 2];
    let mut collect = |v: &dyn ProcessorView, frame: &boxcars::Frame, index: usize, _: f32| {
        let next = Ok(TimeAdvance::NextFrame);
        let ms = (frame.time * 1000.).round() as i64;
        if !frame.time.is_finite() || ms < 0 || ms > max_ms {
            return next;
        }
        for side in 0..2 {
            if team_actors[side].is_some_and(|id| frame.deleted_actors.contains(&id)) {
                team_actors[side] = None;
                team_scores[side] = None;
            }
            for actor in &frame.new_actors {
                if team_classes[side] == Some(usize::from(actor.object_id)) {
                    team_actors[side] = Some(actor.actor_id);
                    team_scores[side] = None;
                }
            }
            for change in &frame.updated_actors {
                if team_actors[side] == Some(change.actor_id)
                    && team_score_field == Some(usize::from(change.object_id))
                    && let Attribute::Int(value @ 0..=100000) = change.attribute
                {
                    team_scores[side] = Some(value);
                }
            }
        }
        let complete = v
            .get_replicated_state_name()
            .ok()
            .and_then(|idx| usize::try_from(idx).ok())
            .and_then(|i| replay.names.get(i))
            .is_some_and(|name| {
                matches!(
                    name.as_str(),
                    "MatchEnded" | "PostMatch" | "GameOver" | "Ended"
                )
            });
        let roster: Vec<_> = v.iter_player_ids_in_order().collect();
        if roster
            .iter()
            .any(|player| !ids.iter().any(|id| series_linked(id, player)))
        {
            network_roster_conflict = true;
            return next;
        }
        if final_seen {
            return next;
        }
        if v.current_in_game_team_player_counts() != [size, size] {
            return next;
        }
        if roster.len() != ids.len() {
            return next;
        }
        let mut first = false;
        let mut ordered = Vec::new();
        for (slot, expected) in ids.iter().enumerate() {
            let Some(&player) = roster.iter().find(|p| series_linked(expected, p)) else {
                return next;
            };
            if ordered.iter().any(|(seen, _)| *seen == player) {
                return next;
            }
            let Ok(blue) = v.get_player_is_team_0(player) else {
                return next;
            };
            if slot == 0 {
                first = blue;
            }
            if blue != (if slot < size { first } else { !first }) {
                network_roster_conflict = true;
                return next;
            }
            ordered.push((player, blue));
        }
        if let Some(g) = &mut graph
            && g.process_frame(v, frame, index, frame.time).is_err()
        {
            graph = None;
        }
        if owners.is_empty() {
            owners = ordered.iter().map(|(id, _)| (*id).clone()).collect();
        }
        for (slot, (player, blue)) in ordered.iter().enumerate() {
            if let (Some(g), Some(d)) = (&graph, &mut detectors[slot])
                && d.frame(g.graph(), v, frame.time, player).is_none()
            {
                detectors[slot] = None;
            }
            if !complete && v.get_game_state().is_none() {
                for event in v.current_frame_boost_pad_events() {
                    boosts[slot].observe(
                        event,
                        player,
                        Some(*blue),
                        v.get_normalized_player_rigid_body(player).is_ok(),
                    );
                }
            }
        }
        if ms <= previous || (!complete && ms - previous < spacing) {
            return next;
        }
        let mut players = Vec::new();
        for (player, blue) in ordered {
            let mut car = json!({"TeamNum": if blue {0} else {1}});
            for (key, val) in [
                ("Score", v.get_player_match_score(player)),
                ("Goals", v.get_player_match_goals(player)),
                ("Assists", v.get_player_match_assists(player)),
                ("Saves", v.get_player_match_saves(player)),
                ("Shots", v.get_player_match_shots(player)),
            ] {
                if let Ok(n @ 0..=10_000_000) = val {
                    car[key] = json!(n);
                }
            }
            if let Ok(n) = v.get_player_boost_percentage(player)
                && (0.0..=100.).contains(&n)
            {
                car["Boost"] = json!(n.round() as u8);
            }
            if let Ok(body) = v.get_normalized_player_rigid_body(player) {
                if let Some(p) = vec(&body.location) {
                    car["Location"] = p;
                }
                physics(&mut car, &body, false);
                if let Some(u) = &body.linear_velocity {
                    let kmh = u.x.hypot(u.y).hypot(u.z) * 0.036;
                    if kmh.is_finite() && kmh <= 1000. {
                        car["Speed"] = json!((kmh * 100.).round() / 100.);
                    }
                }
            }
            for (key, val) in [
                ("Throttle", v.get_throttle(player)),
                ("Steer", v.get_steer(player)),
                ("CameraPitch", v.get_camera_pitch(player)),
                ("CameraYaw", v.get_camera_yaw(player)),
            ] {
                if let Ok(n) = val {
                    car[key] = json!(n);
                }
            }
            for (key, val) in [
                ("Jump", v.get_jump_active(player)),
                ("DoubleJump", v.get_double_jump_active(player)),
                ("Dodge", v.get_dodge_active(player)),
            ] {
                if let Ok(n) = val {
                    car[key] = json!(n & 1 != 0);
                }
            }
            for (key, val) in [
                ("DodgeImpulse", v.get_dodge_impulse(player)),
                ("DodgeTorque", v.get_dodge_torque(player)),
            ] {
                if let Some(vector) = val.ok().and_then(|(x, y, z)| xyz(x, y, z)) {
                    car[key] = vector;
                }
            }
            players.push(car);
        }
        let mut game = json!({});
        if let Ok((blue @ 0..=100000, orange @ 0..=100000)) = v.get_team_scores() {
            game["blueScore"] = json!(blue);
            game["orangeScore"] = json!(orange);
        } else {
            for (side, key) in ["blueScore", "orangeScore"].iter().enumerate() {
                if let Some(value) = team_scores[side] {
                    game[*key] = json!(value);
                }
            }
        }
        if let Ok(seconds @ 0..=86400) = v.get_seconds_remaining() {
            game["TimeSeconds"] = json!(seconds);
        }
        if let Ok(ball) = v.get_normalized_ball_rigid_body() {
            if let Some(pos) = vec(&ball.location) {
                game["BallLocation"] = pos;
            }
            if let Some(velocity) = ball.linear_velocity.as_ref().and_then(vec) {
                game["BallVelocity"] = velocity;
            }
        }
        let row = json!({"ms":ms,"players":players,"game":game,"complete":complete});
        // Bound intermediate memory as well as the wire payload on unusually long replays.
        // Keep the entire timeline represented and always preserve the final scoreboard.
        retained_bytes += row.to_string().len() + 1;
        if retained_bytes > 12 * 1024 * 1024 {
            rows = std::mem::take(&mut rows)
                .into_iter()
                .step_by(2)
                .collect::<Vec<Value>>();
            retained_bytes = rows.iter().map(|v| v.to_string().len() + 1).sum::<usize>()
                + row.to_string().len()
                + 1;
            spacing *= 2;
        }
        rows.push(row);
        previous = ms;
        final_seen = complete;
        next
    };
    let traversed = !frames.is_empty()
        && ReplayProcessor::new(replay)
            .and_then(|mut p| p.process(&mut collect))
            .is_ok();
    if network_roster_conflict {
        return Err(NO_OWNER);
    }
    if !traversed {
        rows.clear();
    } else if let Some(last) = rows.last_mut() {
        if let Some(g) = &mut graph
            && g.graph_mut().finish().is_err()
        {
            graph = None;
        }
        for (i, (boost, detector)) in boosts.into_iter().zip(detectors).enumerate() {
            let car = &mut last["players"][i];
            if let Some(pads) = boost.finish() {
                car["boostPickups"] = pads["pickups"].clone();
            }
            if let (Some(g), Some(d)) = (&graph, detector)
                && let Some(counts) = d.counts(g.graph(), &owners[i])
            {
                car["mechanics"] = counts;
            }
        }
    }
    // A complete, uniquely identified header can still supply the recorded scoreboard.
    // Its save time must also be inside the series observation window.
    if duration <= max_ms
        && let Some(HeaderProp::Array(scores)) = header(replay, "PlayerStats")
    {
        let players = header_players(scores, &ids, size).ok();
        let mut final_game = json!({});
        for (header_name, key) in [("Team0Score", "blueScore"), ("Team1Score", "orangeScore")] {
            if let Some(HeaderProp::Int(value @ 0..=100000)) = header(replay, header_name) {
                final_game[key] = json!(value);
            }
        }
        // The header can contain explicit final counters omitted by the network stream.
        // A last scoreboard by itself is still insufficient to prove a match finished.
        if let Some(last) = rows.last_mut() {
            // Some Epic headers redact every OnlineID. The anonymous team score can still
            // be attributed to the two observed teams when the entire network roster agrees.
            // Never assign anonymous header rows to individual players by name or ordering.
            if traversed && scores.len() == ids.len() {
                last["game"]
                    .as_object_mut()
                    .unwrap()
                    .extend(final_game.as_object().unwrap().clone());
            }
            if let Some(players) = players
                && last["players"][0]["TeamNum"] == players[0]["TeamNum"]
            {
                for (i, car) in players.iter().enumerate() {
                    for key in COUNTERS {
                        if let Some(value) = car.get(key) {
                            last["players"][i][key] = value.clone();
                        }
                    }
                }
            }
        } else if let Some(players) = players {
            rows.push(json!({"ms":duration,"players":players,"game":final_game}));
        }
    }
    if rows.is_empty() {
        return Err(NO_OWNER);
    }
    let bytes = serde_json::to_vec(&rows).map_err(|_| UNSUPPORTED)?;
    if bytes.len() > 16 * 1024 * 1024 {
        return Err(LIMIT);
    }
    io::stdout()
        .lock()
        .write_all(&bytes)
        .map_err(|_| UNSUPPORTED)
}

fn header_players(
    scores: &[Vec<(String, HeaderProp)>],
    ids: &[&str],
    size: usize,
) -> Result<Vec<Value>, u8> {
    if scores.len() != ids.len() {
        return Err(NO_OWNER);
    }
    let mut players = Vec::new();
    let mut first = 0;
    for (slot, id) in ids.iter().enumerate() {
        let row = own_header(id, scores).ok_or(NO_OWNER)?;
        let mut car = json!({});
        merge_header_score(&mut car, row);
        let side = car["TeamNum"].as_i64().ok_or(NO_OWNER)?;
        if slot == 0 {
            first = side;
        }
        if side != (if slot < size { first } else { 1 - first }) {
            return Err(NO_OWNER);
        }
        players.push(car);
    }
    Ok(players)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numeric_console_ids_require_the_right_platform_identity_and_primary_seat() {
        let player = RemoteId::Xbox(12345);
        assert!(series_linked("XboxOne|12345|0", &player));
        for wrong in [
            "XboxOne|12345|1",
            "PS4|12345|0",
            "XboxOne|Gamertag|0",
            "12345",
            "XboxOne|0|0",
        ] {
            assert!(!series_linked(wrong, &player));
        }
    }

    #[test]
    fn exact_header_roster_allows_color_swap_and_reordering_but_refuses_substitutes_guests_and_extras()
     {
        let ids = [
            "Steam|76561198000000000|0",
            "Steam|76561198000000001|0",
            "Steam|76561198000000002|0",
            "Steam|76561198000000003|0",
        ];
        let row = |suffix: u64, side| {
            vec![
                (
                    "Platform".into(),
                    HeaderProp::Byte {
                        kind: "OnlinePlatform".into(),
                        value: Some("OnlinePlatform_Steam".into()),
                    },
                ),
                (
                    "OnlineID".into(),
                    HeaderProp::QWord(76561198000000000 + suffix),
                ),
                ("Name".into(), HeaderProp::Str("private name".into())),
                ("Team".into(), HeaderProp::Int(side)),
                ("Score".into(), HeaderProp::Int(10 * suffix as i32)),
            ]
        };
        let rows = vec![row(3, 0), row(1, 1), row(2, 0), row(0, 1)];
        let cars = header_players(&rows, &ids, 2).unwrap();
        assert_eq!(cars[0], json!({"Score":0,"TeamNum":1}));
        assert_eq!(cars[3], json!({"Score":30,"TeamNum":0}));
        let mut wrong = rows.clone();
        wrong[1] = row(7, 1);
        assert!(header_players(&wrong, &ids, 2).is_err());
        wrong[1] = row(1, 0);
        assert!(header_players(&wrong, &ids, 2).is_err());
        wrong[1] = row(1, 1);
        wrong[1].push(("LocalID".into(), HeaderProp::Int(1)));
        assert!(header_players(&wrong, &ids, 2).is_err());
        wrong = rows.clone();
        wrong.push(row(7, 0));
        assert!(header_players(&wrong, &ids, 2).is_err());
    }
}
