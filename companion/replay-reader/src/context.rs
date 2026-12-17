use super::*;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};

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

// Put a directly witnessed demolition between two observations of its attacker.
// Existing companions and hosts understand Demos as a cumulative scoreboard counter.
// Emitting just the two endpoints lets a rescan send only newly measured seconds.
#[derive(Default)]
struct ReplayDemos {
    pending: [u32; 17],
    totals: [u32; 17],
}
impl ReplayDemos {
    const OWNER: usize = 16;

    fn car(row: &mut Value, seat: usize) -> Option<&mut Value> {
        if seat == Self::OWNER {
            return row.get_mut("self");
        }
        let own = row["selfTeam"].as_u64()? as usize == seat / 8;
        row[if own { "teammates" } else { "opponents" }]
            .as_array_mut()?
            .iter_mut()
            .find(|p| p["slot"].as_u64() == Some((seat % 8) as u64))
    }

    fn bracket(&mut self, before: Option<&mut Value>, after: &mut Value) {
        let pending = std::mem::take(&mut self.pending);
        let Some(before) = before else { return };
        for (seat, n) in pending.into_iter().enumerate().filter(|(_, n)| *n > 0) {
            if let (Some(a), Some(b)) = (Self::car(before, seat), Self::car(after, seat)) {
                a["car"]["Demos"] = json!(self.totals[seat]);
                self.totals[seat] += n;
                b["car"]["Demos"] = json!(self.totals[seat]);
            }
        }
    }
}

// Return positions relative to the paired player's team. The native reader never
// emits another account, name, actor handle, jersey number or persistent seat.
pub(super) fn export(
    replay: &boxcars::Replay,
    owner: &str,
    capture: Option<&str>,
) -> Result<(), u8> {
    let frames = replay
        .network_frames
        .as_ref()
        .map(|n| n.frames.as_slice())
        .unwrap_or_default();
    let mut paired = None;
    let mut primary = HashSet::new();
    let mut ambiguous = HashSet::new();
    if let Some(HeaderProp::Array(scores)) = header(replay, "PlayerStats") {
        block_ambiguous_header(scores, &mut ambiguous);
    }
    let bot_property = replay
        .objects
        .iter()
        .position(|key| key == "Engine.PlayerReplicationInfo:bBot");
    let bot_actors: HashSet<_> = frames
        .iter()
        .flat_map(|f| &f.updated_actors)
        .filter(|u| {
            Some(usize::from(u.object_id)) == bot_property
                && matches!(u.attribute, Attribute::Boolean(true))
        })
        .map(|u| u.actor_id)
        .collect();
    for update in frames.iter().flat_map(|frame| &frame.updated_actors) {
        let id = match &update.attribute {
            Attribute::UniqueId(id) => id.as_ref(),
            Attribute::Reservation(r) => &r.unique_id,
            _ => continue,
        };
        if let Some(key) = series::guest_key(&id.remote_id) {
            if id.local_id != 0 || bot_actors.contains(&update.actor_id) {
                ambiguous.insert(key);
            } else {
                primary.insert(key);
            }
        }
        if linked(owner, &id.remote_id) {
            if id.local_id != 0 || bot_actors.contains(&update.actor_id) {
                return Err(NO_OWNER);
            }
            paired = Some(&id.remote_id);
        }
    }
    let salt = string_header(replay, "Id")
        .and_then(guid)
        .or_else(|| string_header(replay, "MatchGUID").and_then(guid));
    let mut roster = WalkthroughRoster::new(capture, salt.as_deref(), ambiguous);
    let Some(paired) = paired else {
        return write_header(replay, owner, &mut roster);
    };
    let mut rows: Vec<Value> = Vec::new();
    let mut last_second = None;
    let mut last_sample = None;
    let mut demos = ReplayDemos::default();
    let mut stride = 1;
    let mut bytes = 0usize;
    let mut sample = |v: &dyn ProcessorView, frame: &boxcars::Frame, _: usize, _: f32| {
        let next = Ok(TimeAdvance::NextFrame);
        if !frame.time.is_finite() || !(0.0..=21600.).contains(&frame.time) {
            return next;
        }
        let second = frame.time.floor() as u32;
        if v.get_game_state().is_some() || matches!(v.get_ball_has_been_hit(), Ok(false)) {
            demos.pending.fill(0);
            last_sample = None;
            return next;
        }
        for event in v.current_frame_demolish_events() {
            let seat = if &event.attacker == paired {
                Some(ReplayDemos::OWNER)
            } else {
                v.get_player_is_team_0(&event.attacker)
                    .ok()
                    .and_then(|blue| {
                        let side = usize::from(!blue);
                        let key = series::guest_key(&event.attacker)?;
                        let rank = series::rank_key(roster.salt?, &key);
                        roster.seats[side]
                            .iter()
                            .position(|s| *s == Some(rank))
                            .map(|i| side * 8 + i)
                    })
            };
            if let Some(seat) = seat {
                demos.pending[seat] += 1;
            }
        }
        if last_second == Some(second) || second % stride != 0 {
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
        let mut duplicates = HashSet::new();
        let mut seen = HashSet::new();
        for key in v.iter_player_ids_in_order().filter_map(series::guest_key) {
            if !seen.insert(key.clone()) {
                duplicates.insert(key);
            }
        }
        for other in v.iter_player_ids_in_order().filter(|id| *id != paired) {
            let Ok(team) = v.get_player_is_team_0(other) else {
                continue;
            };
            if let Some(mut pos) = car_sample(v, other) {
                if let Some(key) = series::guest_key(other).filter(|k| !duplicates.contains(k)) {
                    roster.observe(&mut pos, usize::from(!team), &key, primary.contains(&key));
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
        let before = rows.last_mut().filter(|r| {
            last_sample.is_some_and(|at: f32| (0.0..=2.2).contains(&(frame.time - at)))
                && last_second.is_some_and(|prior| second.saturating_sub(prior) <= 2)
                && r["second"].as_u64() == last_second.map(u64::from)
        });
        demos.bracket(before, &mut row);
        last_second = Some(second);
        last_sample = Some(frame.time);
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
        return write_header(replay, owner, &mut roster);
    }
    if let Some(final_row) = final_frame(replay, owner, &mut roster) {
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

// Older files may only expose the checksummed scoreboard.
pub(super) fn export_header(
    replay: &boxcars::Replay,
    owner: &str,
    capture: Option<&str>,
) -> Result<(), u8> {
    write_header(
        replay,
        owner,
        &mut WalkthroughRoster::new(capture, None, HashSet::new()),
    )
}
fn write_header(
    replay: &boxcars::Replay,
    owner: &str,
    roster: &mut WalkthroughRoster,
) -> Result<(), u8> {
    let row = final_frame(replay, owner, roster).ok_or(NO_OWNER)?;
    serde_json::to_writer(io::stdout().lock(), &[row]).map_err(|_| UNSUPPORTED)
}

fn final_frame(
    replay: &boxcars::Replay,
    owner: &str,
    roster: &mut WalkthroughRoster,
) -> Option<Value> {
    let Some(HeaderProp::Array(scores)) = header(replay, "PlayerStats") else {
        return None;
    };
    let second = replay_duration(replay).filter(|ms| (1..=21600000).contains(ms))? / 1000;
    header_context_with_roster(scores, owner, second, roster)
}

struct WalkthroughRoster<'a> {
    capture: Option<&'a str>,
    salt: Option<&'a str>,
    seats: [[Option<[u8; 32]>; 8]; 2],
    blocked: HashSet<String>,
    tags: HashMap<String, String>,
}
impl<'a> WalkthroughRoster<'a> {
    fn new(capture: Option<&'a str>, salt: Option<&'a str>, blocked: HashSet<String>) -> Self {
        Self {
            capture,
            salt: salt.or(capture),
            seats: [[None; 8]; 2],
            blocked,
            tags: HashMap::new(),
        }
    }
    fn observe(&mut self, point: &mut Value, side: usize, key: &str, verified: bool) {
        if self.blocked.contains(key) {
            return;
        }
        let Some(rank) = self.salt.map(|s| series::rank_key(s, key)) else {
            return;
        };
        if self.seats[1 - side].contains(&Some(rank)) {
            return;
        }
        let Some(slot) = guest_slot(&mut self.seats[side], rank) else {
            return;
        };
        point["slot"] = json!(slot);
        let Some(capture) = self.capture else {
            return;
        };
        let Some((platform, id)) = key.split_once('|') else {
            return;
        };
        if !verified || id.bytes().all(|b| b == b'0') || (platform == "Steam" && id.len() != 17) {
            return;
        }
        let tag = self.tags.entry(key.to_owned()).or_insert_with(|| {
            format!(
                "{:x}",
                Sha256::digest(
                    format!("norm-walkthrough-player-v1\n{capture}\n{key}|0").as_bytes()
                )
            )
        });
        point["walkthroughTag"] = json!(tag);
    }
}

pub(super) fn header_key(row: &[(String, HeaderProp)]) -> Option<String> {
    let Some(HeaderProp::Byte { value: Some(p), .. }) = prop(row, "Platform") else {
        return None;
    };
    let value = prop(row, "OnlineID")?;
    let platform = match p.as_str() {
        "OnlinePlatform_Steam" => "Steam",
        "OnlinePlatform_Epic" => {
            let HeaderProp::Str(id) = value else {
                return None;
            };
            return series::guest_key(&RemoteId::Epic(id.clone()));
        }
        "OnlinePlatform_Dingo" | "OnlinePlatform_XboxOne" | "OnlinePlatform_Xbox" => "Xbox",
        "OnlinePlatform_PS4" | "OnlinePlatform_PS5" | "OnlinePlatform_PSN" => "PSN",
        "OnlinePlatform_Switch" | "OnlinePlatform_NNX" => "Switch",
        "OnlinePlatform_PsyNet" => "PsyNet",
        "OnlinePlatform_QQ" => "QQ",
        _ => return None,
    };
    match value {
        HeaderProp::QWord(n) if *n > 0 => Some(format!("{platform}|{n}")),
        _ => None,
    }
}

#[cfg(test)]
fn header_context(scores: &[Vec<(String, HeaderProp)>], owner: &str, second: i64) -> Option<Value> {
    header_context_with_roster(
        scores,
        owner,
        second,
        &mut WalkthroughRoster::new(None, None, HashSet::new()),
    )
}
fn header_context_with_roster(
    scores: &[Vec<(String, HeaderProp)>],
    owner: &str,
    second: i64,
    roster: &mut WalkthroughRoster,
) -> Option<Value> {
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
    block_ambiguous_header(scores, &mut roster.blocked);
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
        let mut observation = json!({"car":car});
        if std::ptr::eq(own, row.as_slice()) {
            mine = Some(observation);
        } else {
            if roster.capture.is_some()
                && let Some(key) = header_key(row)
            {
                roster.observe(&mut observation, *side as usize, &key, true);
            }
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

fn block_ambiguous_header(scores: &[Vec<(String, HeaderProp)>], blocked: &mut HashSet<String>) {
    let mut seen = HashSet::new();
    for row in scores {
        if let Some(key) = header_key(row)
            && (!seen.insert(key.clone())
                || ["bBot", "bIsBot", "bIsGuest"]
                    .iter()
                    .any(|k| matches!(prop(row, k), Some(HeaderProp::Bool(true))))
                || ["LocalId", "LocalID", "SplitscreenID"].iter().any(|k| {
                    prop(row, k)
                        .is_some_and(|v| !matches!(v, HeaderProp::Int(0) | HeaderProp::QWord(0)))
                }))
        {
            blocked.insert(key);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observed_demos_enrich_only_bracketing_samples_of_the_same_recording_seat() {
        let row = || {
            json!({"selfTeam":0,"self":{"X":0},"teammates":[{"slot":0}],
            "opponents":[{"slot":0},{"slot":2}]})
        };
        let mut before = row();
        let mut after = row();
        after["opponents"].as_array_mut().unwrap().reverse();
        let mut demos = ReplayDemos::default();
        demos.pending[8] = 2;
        demos.pending[ReplayDemos::OWNER] = 1;
        demos.bracket(Some(&mut before), &mut after);
        assert_eq!(before["opponents"][0]["car"]["Demos"], 0);
        assert_eq!(after["opponents"][1]["car"]["Demos"], 2);
        assert_eq!(after["self"]["car"]["Demos"], 1);
        assert!(after["teammates"][0].get("car").is_none());
        assert!(after["opponents"][0].get("car").is_none());
        let mut next = row();
        demos.bracket(Some(&mut after), &mut next);
        assert_eq!(next, row());
        demos.pending[8] = 1;
        demos.bracket(None, &mut next);
        assert_eq!(next, row());
        assert_eq!(demos.pending[8], 0);
        demos.pending[8] = 1;
        let mut missing = row();
        missing["opponents"] = json!([]);
        demos.bracket(Some(&mut missing), &mut next);
        assert_eq!(next, row());
        demos.pending[8] = 1;
        let mut later = row();
        demos.bracket(Some(&mut next), &mut later);
        assert_eq!(next["opponents"][0]["car"]["Demos"], 2);
        assert_eq!(later["opponents"][0]["car"]["Demos"], 3);
    }
    #[test]
    fn roster_tags_are_per_capture_exact_and_unavailable_to_guest_or_ambiguous_seats() {
        let capture = "abcd1234-abcd-1234-abcd-1234abcd1234";
        let mut roster = WalkthroughRoster::new(
            Some(capture),
            Some("replay"),
            HashSet::from(["PSN|789".into()]),
        );
        let mut xbox = json!({});
        roster.observe(&mut xbox, 1, "Xbox|123", true);
        assert_eq!(
            xbox["walkthroughTag"],
            "2f6e71d7dd42e855609588595ffc38f38a179691453123143c8df443dc4be6b3"
        );
        let mut same = json!({});
        roster.observe(&mut same, 1, "Xbox|123", true);
        assert_eq!(xbox, same);
        let mut switched = json!({});
        roster.observe(&mut switched, 0, "Xbox|123", true);
        assert_eq!(switched, json!({}));
        for (key, verified, expected) in [
            (
                "Epic|00112233445566778899aabbccddeeff",
                true,
                Some("8acee61f35d54c0dfd402bcaf27c2a2853f7c06fa6be9e4f9460c18d205e4521"),
            ),
            (
                "Steam|76561198000000001",
                true,
                Some("874a7839f0e6743e209e60b4c19875e62de64bcf6137bfb731a7fe2057f972fd"),
            ),
            (
                "PSN|456",
                true,
                Some("ca9ead313d5c932c56226867eb831a38fca8f7da2550ec03db078f23532e0b65"),
            ),
            ("PSN|789", true, None),
            ("QQ|789", false, None),
            ("Steam|1", true, None),
        ] {
            let mut car = json!({});
            roster.observe(&mut car, 0, key, verified);
            assert_eq!(car["walkthroughTag"].as_str(), expected);
        }
        let mut next = WalkthroughRoster::new(
            Some("00000000-abcd-1234-abcd-1234abcd1234"),
            Some("replay"),
            HashSet::new(),
        );
        let mut other = json!({});
        next.observe(&mut other, 1, "Xbox|123", true);
        assert_ne!(xbox["walkthroughTag"], other["walkthroughTag"]);
        let platform = |p: &str, id: u64| {
            vec![
                (
                    "Platform".into(),
                    HeaderProp::Byte {
                        kind: "OnlinePlatform".into(),
                        value: Some(p.into()),
                    },
                ),
                ("OnlineID".into(), HeaderProp::QWord(id)),
            ]
        };
        let mut split = platform("OnlinePlatform_PS4", 456);
        split.push(("LocalID".into(), HeaderProp::Int(1)));
        let mut bot = platform("OnlinePlatform_Steam", 76561198000000001);
        bot.push(("bBot".into(), HeaderProp::Bool(true)));
        let mut blocked = HashSet::new();
        block_ambiguous_header(
            &[
                split,
                bot,
                platform("OnlinePlatform_Dingo", 123),
                platform("OnlinePlatform_XboxOne", 123),
            ],
            &mut blocked,
        );
        assert_eq!(
            blocked,
            HashSet::from([
                "PSN|456".into(),
                "Steam|76561198000000001".into(),
                "Xbox|123".into()
            ])
        );
    }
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
