use super::*;

fn location(v: &Vector3f) -> Option<Value> {
    if [v.x, v.y, v.z]
        .iter()
        .any(|n| !n.is_finite() || n.abs() > 30000.)
    {
        return None;
    }
    vec(v)
}

fn car_sample(v: &dyn ProcessorView, player: &RemoteId) -> Option<Value> {
    let body = v.get_normalized_player_rigid_body(player).ok();
    let mut point = body
        .as_ref()
        .and_then(|b| location(&b.location))
        .unwrap_or_else(|| json!({}));
    let car = series::car_evidence(v, player, body.as_ref());
    if car.as_object().is_some_and(|object| !object.is_empty()) {
        point["car"] = car;
    }
    (!point.as_object()?.is_empty()).then_some(point)
}

// Issue at most eight distinct seats per side for this recording. Never reuse a
// departed player's seat for a substitute, or transmit the local lookup key.
fn guest_slot(seats: &mut [Option<[u8; 32]>; 8], rank: [u8; 32]) -> Option<usize> {
    if let Some(index) = seats.iter().position(|&r| r == Some(rank)) {
        return Some(index);
    }
    let index = (0..8)
        .map(|i| (usize::from(rank[0]) + i) % 8)
        .find(|&i| seats[i].is_none())?;
    seats[index] = Some(rank);
    Some(index)
}

// Return positions relative to the paired player's team. The native reader never
// emits another account, name, actor handle, jersey number or persistent seat.
pub(super) fn export(replay: &boxcars::Replay, owner: &str) -> Result<(), u8> {
    let frames = replay
        .network_frames
        .as_ref()
        .map(|n| n.frames.as_slice())
        .unwrap_or_default();
    let mut paired = None;
    for update in frames.iter().flat_map(|frame| &frame.updated_actors) {
        let id = match &update.attribute {
            Attribute::UniqueId(id) => id.as_ref(),
            Attribute::Reservation(r) => &r.unique_id,
            _ => continue,
        };
        if linked(owner, &id.remote_id) {
            if id.local_id != 0 {
                return Err(NO_OWNER);
            }
            paired = Some(&id.remote_id);
        }
    }
    let Some(paired) = paired else {
        return export_header(replay, owner);
    };
    let salt = string_header(replay, "Id")
        .and_then(guid)
        .or_else(|| string_header(replay, "MatchGUID").and_then(guid));
    let mut seats = [[None; 8]; 2];
    let mut rows = Vec::new();
    let mut last_second = None;
    let mut stride = 1;
    let mut bytes = 0usize;
    let mut sample = |v: &dyn ProcessorView, frame: &boxcars::Frame, _: usize, _: f32| {
        let next = Ok(TimeAdvance::NextFrame);
        if !frame.time.is_finite() || !(0.0..=21600.).contains(&frame.time) {
            return next;
        }
        let second = frame.time.floor() as u32;
        if last_second == Some(second)
            || second % stride != 0
            || v.get_game_state().is_some()
            || matches!(v.get_ball_has_been_hit(), Ok(false))
        {
            return next;
        }
        if v.get_replicated_state_name()
            .ok()
            .and_then(|i| usize::try_from(i).ok())
            .and_then(|i| replay.names.get(i))
            .is_some_and(|s| {
                matches!(
                    s.as_str(),
                    "MatchEnded" | "PostMatch" | "GameOver" | "Ended"
                )
            })
        {
            return next;
        }
        let Ok(blue) = v.get_player_is_team_0(paired) else {
            return next;
        };
        let Some(own) = car_sample(v, paired) else {
            return next;
        };
        let [b, o] = v.current_in_game_team_player_counts();
        let (n, m) = if blue { (b, o) } else { (o, b) };
        if !(1..=8).contains(&n) || !(1..=8).contains(&m) {
            return next;
        }
        let mut mates = Vec::new();
        let mut opps = Vec::new();
        for other in v.iter_player_ids_in_order().filter(|id| *id != paired) {
            let Ok(team) = v.get_player_is_team_0(other) else {
                continue;
            };
            if let Some(mut pos) = car_sample(v, other) {
                if let Some(slot) = salt
                    .as_deref()
                    .and_then(|salt| series::guest_rank(salt, other))
                    .and_then(|rank| guest_slot(&mut seats[usize::from(!team)], rank))
                {
                    pos["slot"] = json!(slot);
                }
                if blue == team {
                    mates.push(pos);
                } else {
                    opps.push(pos);
                }
            }
        }
        if mates.len() >= n || opps.len() > m || mates.is_empty() && opps.is_empty() {
            return next;
        }
        // A canonical geometric order prevents actor array position acting as a tracking label.
        let order = |a: &Value, b: &Value| {
            ["X", "Y", "Z"]
                .iter()
                .map(|&key| {
                    a[key]
                        .as_f64()
                        .unwrap_or_default()
                        .total_cmp(&b[key].as_f64().unwrap_or_default())
                })
                .find(|order| !order.is_eq())
                .unwrap_or(std::cmp::Ordering::Equal)
        };
        mates.sort_unstable_by(order);
        opps.sort_unstable_by(order);
        let mut row = json!({"second":second,"selfTeam":if blue {0} else {1},"self":own,
            "teamSize":n,"opponentSize":m,"teammates":mates,"opponents":opps});
        if let Some(ball) = v
            .get_normalized_ball_rigid_body()
            .ok()
            .and_then(|body| location(&body.location))
        {
            row["ball"] = ball;
        }
        last_second = Some(second);
        bytes += row.to_string().len() + 1;
        rows.push(row);
        if bytes > 12 * 1024 * 1024 {
            stride *= 2;
            rows.retain(|r| r["second"].as_u64().unwrap_or_default() % stride as u64 == 0);
            bytes = rows.iter().map(|r| r.to_string().len() + 1).sum();
        }
        next
    };
    if ReplayProcessor::new(replay)
        .and_then(|mut p| p.process(&mut sample))
        .is_err()
        || rows.is_empty()
    {
        return export_header(replay, owner);
    }
    if let Some(final_row) = final_frame(replay, owner) {
        if let Some(last) = rows
            .last_mut()
            .filter(|v| v["second"] == final_row["second"])
        {
            last["finalScoreboard"] = final_row["finalScoreboard"].clone();
        } else {
            rows.push(final_row);
        }
    }
    serde_json::to_writer(io::stdout().lock(), &rows).map_err(|_| UNSUPPORTED)
}

// Older files may only expose the checksummed scoreboard. All other players
// remain anonymous; a single final observation needs no persistent seat.
pub(super) fn export_header(replay: &boxcars::Replay, owner: &str) -> Result<(), u8> {
    let row = final_frame(replay, owner).ok_or(NO_OWNER)?;
    serde_json::to_writer(io::stdout().lock(), &[row]).map_err(|_| UNSUPPORTED)
}

fn final_frame(replay: &boxcars::Replay, owner: &str) -> Option<Value> {
    let Some(HeaderProp::Array(scores)) = header(replay, "PlayerStats") else {
        return None;
    };
    let second = replay_duration(replay).filter(|ms| (1..=21600000).contains(ms))? / 1000;
    header_context(scores, owner, second)
}

fn header_context(scores: &[Vec<(String, HeaderProp)>], owner: &str, second: i64) -> Option<Value> {
    if !(2..=16).contains(&scores.len()) {
        return None;
    }
    let own = own_header(owner, scores)?;
    let Some(HeaderProp::Int(team @ 0..=1)) = prop(own, "Team") else {
        return None;
    };
    let mut mine = None;
    let mut sides = [Vec::new(), Vec::new()];
    let mut counts = [0usize; 2];
    for row in scores {
        let Some(HeaderProp::Int(side @ 0..=1)) = prop(row, "Team") else {
            return None;
        };
        let index = usize::from(side != team);
        counts[index] += 1;
        let mut car = json!({});
        merge_header_score(&mut car, row);
        car.as_object_mut()?.remove("TeamNum");
        if car.as_object()?.is_empty() {
            continue;
        }
        let observation = json!({"car":car});
        if std::ptr::eq(own, row.as_slice()) {
            mine = Some(observation);
        } else {
            sides[index].push(observation);
        }
    }
    if !(1..=8).contains(&counts[0]) || counts[1] > 8 || sides.iter().all(Vec::is_empty) {
        return None;
    }
    let [mates, opponents] = sides;
    let mine = mine?;
    let counters = |cars: &[Value]| cars.iter().map(|c| &c["car"]).cloned().collect::<Vec<_>>();
    let final_board = json!({"self":mine["car"], "selfTeam":team, "teamSize":counts[0],"opponentSize":counts[1],
        "teammates":counters(&mates),"opponents":counters(&opponents)});
    let mut row = json!({"second":second,"self":mine,"selfTeam":team,"teamSize":counts[0],"opponentSize":counts[1],
        "teammates":mates,"opponents":opponents,"finalScoreboard":final_board});
    // Leavers can disappear from the saved scoreboard. The remaining rows still identify
    // our side, but an absent opposing roster says nothing about the number of opponents.
    if counts[1] == 0 {
        row.as_object_mut()?.remove("opponentSize");
        row["finalScoreboard"]
            .as_object_mut()?
            .remove("opponentSize");
    }
    Some(row)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn header_only_context_keeps_measured_scoreboard_without_coordinates_or_identities() {
        let mut own = vec![
            (
                "Platform".into(),
                HeaderProp::Byte {
                    kind: "OnlinePlatform".into(),
                    value: Some("OnlinePlatform_Steam".into()),
                },
            ),
            ("OnlineID".into(), HeaderProp::QWord(76561198000000001)),
            ("Team".into(), HeaderProp::Int(1)),
            ("Score".into(), HeaderProp::Int(120)),
        ];
        let other = vec![
            (
                "Name".into(),
                HeaderProp::Str("redacted scoreboard name".into()),
            ),
            ("Team".into(), HeaderProp::Int(0)),
            ("Goals".into(), HeaderProp::Int(2)),
        ];
        let owner = "Steam|76561198000000001|0";
        assert_eq!(
            header_context(&[other.clone(), own.clone()], owner, 187).unwrap(),
            json!({
                "self":{"car":{"Score":120}},"selfTeam":1,"second":187,"teamSize":1,"opponentSize":1,
                "teammates":[],"opponents":[{"car":{"Goals":2}}],
                "finalScoreboard":{"self":{"Score":120},"selfTeam":1,"teamSize":1,"opponentSize":1,
                    "teammates":[],"opponents":[{"Goals":2}]}
            })
        );
        let mate = vec![
            ("Team".into(), HeaderProp::Int(1)),
            ("Score".into(), HeaderProp::Int(0)),
        ];
        let partial = header_context(&[own.clone(), mate.clone()], owner, 187).unwrap();
        assert!(
            partial.get("opponentSize").is_none()
                && partial["finalScoreboard"].get("opponentSize").is_none()
        );
        assert_eq!(
            partial["finalScoreboard"]["teammates"],
            json!([{"Score":0}])
        );
        assert!(header_context(&[mate, other.clone()], owner, 187).is_none());
        assert!(header_context(&[own.clone()], owner, 187).is_none());
        own.push(("LocalID".into(), HeaderProp::Int(1)));
        assert!(header_context(&[other, own], owner, 187).is_none());
    }
    #[test]
    fn guest_seats_are_stable_only_for_an_observed_recording_and_never_reused() {
        let mut seats = [None; 8];
        let a = guest_slot(&mut seats, [0; 32]).unwrap();
        let mut collision = [0u8; 32];
        collision[15] = 255;
        let b = guest_slot(&mut seats, collision).unwrap();
        assert_ne!(a, b);
        assert_eq!(guest_slot(&mut seats, collision), Some(b));
        for id in 2..8 {
            assert!(guest_slot(&mut seats, [id; 32]).is_some());
        }
        assert!(guest_slot(&mut seats, [17; 32]).is_none());
    }
}
