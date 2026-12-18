//! Local, post-match diagnostic. Takes one saved .replay path and an optional
//! selected player on stdin. Only anonymous, replay-local seats leave the reader.
//! --study <path> adds aggregate native-frame observations for the selected car.
//! --anonymous-stdin reads raw replay bytes only, with no selected player.
//! --training-stdin also returns each anonymous seat's replicated controls.
//! This example is independent of the Companion and training import policies.
use boxcars::{Attribute, HeaderProp, RemoteId, Vector3f};
use serde_json::{Value, json};
use std::{
    collections::HashSet,
    env,
    fs::File,
    io::{self, IsTerminal, Read},
    path::PathBuf,
};
use subtr_actor::{
    Collector, PlayerStatEventKind, ProcessorView, ReplayProcessor, TimeAdvance,
    stats::{
        LivePlayState, TouchState,
        analysis_graph::{AnalysisNodeCollector, graph_with_builtin_analysis_nodes},
    },
};

const STEP: i64 = 125;
pub(crate) const MAX_BYTES: u64 = 32 * 1024 * 1024;
const MAX_SAMPLES: usize = 24_000;
const MAX_EVENTS: usize = 16_000;

fn ms(seconds: f32) -> i64 {
    (f64::from(seconds) * 1000.).round() as i64
}

fn matches_owner(owner: &str, id: &RemoteId) -> bool {
    let mut fields = owner.trim().split('|');
    match (
        fields.next(),
        fields.next(),
        fields.next(),
        fields.next(),
        id,
    ) {
        (Some("Steam"), Some(s), Some("0"), None, RemoteId::Steam(n)) => {
            s.len() == 17 && *n != 0 && s.parse::<u64>() == Ok(*n)
        }
        (Some("Epic"), Some(s), Some("0"), None, RemoteId::Epic(n)) => {
            s.len() == 32
                && s.bytes().all(|b| b.is_ascii_hexdigit())
                && !s.bytes().all(|b| b == b'0')
                && s.eq_ignore_ascii_case(n)
        }
        _ => false,
    }
}

fn vector(v: &Vector3f, cap: f32) -> Option<[f64; 3]> {
    let a = [v.x, v.y, v.z];
    (a.iter().all(|x| x.is_finite()) && v.x.hypot(v.y).hypot(v.z) <= cap)
        .then(|| a.map(|x| (f64::from(x) * 100.).round() / 100.))
}

fn attitude(q: [f32; 4]) -> Option<[f64; 4]> {
    let q = q.map(f64::from);
    let norm = q.iter().map(|x| x * x).sum::<f64>().sqrt();
    ((norm - 1.).abs() < 0.01).then(|| q.map(|x| (x / norm * 1e6).round() / 1e6))
}

fn angular_rate(v: &Vector3f) -> Option<[f64; 3]> {
    // Rigid bodies carry centiradians/s. Allow a small margin over 5.5 rad/s.
    vector(v, 600.).map(|a| a.map(|x| x / 100.))
}

const CHANNELS: [&str; 7] = [
    "Steer",
    "Throttle",
    "Jump",
    "DoubleJump",
    "Dodge",
    "Boosting",
    "Powerslide",
];
const JUMP: usize = 2;
const DOUBLE: usize = 3;
const DODGE: usize = 4;
type Inputs = [Option<u8>; CHANNELS.len()];

// Replicated properties can lag contact and are not raw hardware commands.
fn controls(view: &dyn ProcessorView, player: &RemoteId) -> Inputs {
    [
        view.get_steer(player).ok(),
        view.get_throttle(player).ok(),
        view.get_jump_active(player).ok().map(|n| n & 1),
        view.get_double_jump_active(player).ok().map(|n| n & 1),
        view.get_dodge_active(player).ok().map(|n| n & 1),
        view.get_boost_active(player).ok().map(|n| n & 1),
        view.get_powerslide_active(player).ok().map(u8::from),
    ]
}

// Project world angular velocity onto the car's forward axis. A spin can
// come from contact, so this measures body roll, not an air-roll input.
fn airborne_roll(p: [f64; 3], q: [f64; 4], omega: [f64; 3]) -> Option<f64> {
    let [x, y, z] = p;
    if !(300.0..=1850.0).contains(&z)
        || x.abs() >= 3650.
        || y.abs() >= 4650.
        || x.abs() + y.abs() >= 7420.
    {
        return None;
    }
    let [x, y, z, w] = q;
    Some(
        (1. - 2. * (y * y + z * z)) * omega[0]
            + 2. * (x * y + w * z) * omega[1]
            + 2. * (x * z - w * y) * omega[2],
    )
}

struct Observation {
    at: i64,
    p: [f64; 3],
    values: Inputs,
    roll: Option<f64>,
}

impl Observation {
    fn read(view: &dyn ProcessorView, player: &RemoteId, at: i64) -> Option<Self> {
        let body = view.get_normalized_player_rigid_body(player).ok()?;
        let p = vector(&body.location, 10_000.)?;
        let q = body.rotation;
        let roll = attitude([q.x, q.y, q.z, q.w])
            .zip(body.angular_velocity.as_ref().and_then(angular_rate))
            .and_then(|(q, omega)| airborne_roll(p, q, omega));
        Some(Self {
            at,
            p,
            values: controls(view, player),
            roll,
        })
    }
}

#[derive(Default)]
struct Channel {
    observed: usize,
    known_ms: i64,
    changes: usize,
    starts: usize,
    held_ms: i64,
}

#[derive(Default)]
struct Study {
    previous: Option<Observation>,
    frames: usize,
    intervals: usize,
    active_ms: i64,
    changed: usize,
    channels: [Channel; CHANNELS.len()],
    air_ms: i64,
    roll_ms: i64,
    jump_at: Option<i64>,
    dodge_lags: Vec<i64>,
    double_lags: Vec<i64>,
}

impl Study {
    fn cut(&mut self) {
        self.previous = None;
        self.jump_at = None;
    }

    fn observe(&mut self, frame: Option<Observation>) {
        let Some(b) = frame else {
            self.cut();
            return;
        };
        self.frames += 1;
        let a = self.previous.take();
        if let Some(a) = a {
            let dt = b.at - a.at;
            let displacement = (a.p[0] - b.p[0])
                .hypot(a.p[1] - b.p[1])
                .hypot(a.p[2] - b.p[2]);
            // No interpolation across sparse samples, duplicate ticks or respawns.
            if (1..=85).contains(&dt) && displacement <= 80. + 2.6 * dt as f64 {
                self.pair(&a, &b, dt);
            } else {
                self.cut();
            }
        }
        self.previous = Some(b);
    }

    fn pair(&mut self, a: &Observation, b: &Observation, dt: i64) {
        self.intervals += 1;
        self.active_ms += dt;
        let mut any = false;
        let mut starts = [false; CHANNELS.len()];
        let mut timing_known = true;
        for (i, c) in self.channels.iter_mut().enumerate() {
            let (Some(from), Some(to)) = (a.values[i], b.values[i]) else {
                if (JUMP..=DODGE).contains(&i) {
                    timing_known = false;
                }
                continue;
            };
            c.observed += 1;
            c.known_ms += dt;
            if from != to {
                any = true;
                c.changes += 1;
            }
            if i >= JUMP && to == 1 {
                if from == 1 {
                    c.held_ms += dt;
                } else {
                    starts[i] = true;
                    c.starts += 1;
                }
            }
        }
        self.changed += usize::from(any);
        if let (Some(r), Some(s)) = (a.roll, b.roll) {
            self.air_ms += dt;
            if r.abs() >= 1. && s.abs() >= 1. && r.signum() == s.signum() {
                self.roll_ms += dt;
            }
        }
        // Pair only clearly ordered rising edges in the same observed run.
        // A landing, missing property or simultaneous follow-ups break the pair.
        if !timing_known || (a.p[2] > 50. && b.p[2] <= 50.) || starts[DOUBLE] && starts[DODGE] {
            self.jump_at = None;
        } else if starts[JUMP] {
            self.jump_at =
                (b.values[DODGE] == Some(0) && b.values[DOUBLE] == Some(0)).then_some(b.at);
        } else if (starts[DOUBLE] || starts[DODGE])
            && let Some(at) = self.jump_at.take()
            && b.at - at <= 1500
        {
            if starts[DOUBLE] {
                self.double_lags.push(b.at - at);
            } else {
                self.dodge_lags.push(b.at - at);
            }
        }
    }

    fn summary(mut self) -> Value {
        fn timing(values: &mut [i64]) -> Value {
            values.sort_unstable();
            let n = values.len();
            let median = (n != 0).then(|| (values[(n - 1) / 2] + values[n / 2] + 1) / 2);
            json!({"count":n,"totalMs":values.iter().sum::<i64>(),"medianMs":median})
        }
        let mut channels = json!({});
        for (key, c) in CHANNELS.into_iter().zip(self.channels) {
            channels[key] = json!({"observed":c.observed,"knownMs":c.known_ms,
                "changes":c.changes,"starts":c.starts,"heldMs":c.held_ms});
        }
        json!({"frames":self.frames,"intervals":self.intervals,"activeMs":self.active_ms,
            "intervalsChanged":self.changed,"controls":channels,"airMs":self.air_ms,
            "rollMs":self.roll_ms,"jumpToDodge":timing(&mut self.dodge_lags),
            "jumpToDoubleJump":timing(&mut self.double_lags)})
    }
}

// For synthetic offline players, subtr-actor 3.1.0 encodes MAX - actor as
// a SplitScreen ID. A synthetic ID alone cannot distinguish a local player
// from a built-in bot. Require the game's explicit bBot flag on a single
// actor lifetime with no conflicting identity or false update.
fn native_bot(frames: &[boxcars::Frame], bot_prop: Option<usize>, id: &RemoteId) -> bool {
    let (Some(prop), RemoteId::SplitScreen(seat)) = (bot_prop, id) else {
        return false;
    };
    let Ok(index) = i32::try_from(u32::MAX - seat) else {
        return false;
    };
    let actor = boxcars::ActorId(index);
    if frames
        .iter()
        .flat_map(|f| &f.new_actors)
        .filter(|a| a.actor_id == actor)
        .count()
        != 1
    {
        return false;
    }
    let mut flagged = false;
    for update in frames.iter().flat_map(|f| &f.updated_actors) {
        if let Attribute::UniqueId(u) = &update.attribute
            && (u.remote_id == *id || update.actor_id == actor)
        {
            return false;
        }
        if update.actor_id == actor && usize::from(update.object_id) == prop {
            if !matches!(update.attribute, Attribute::Boolean(true)) {
                return false;
            }
            flagged = true;
        }
    }
    flagged
}

fn car(view: &dyn ProcessorView, player: &RemoteId, seat: &str, selected: bool) -> Option<Value> {
    let body = view.get_normalized_player_rigid_body(player).ok()?;
    let mut item = json!({"id":seat,"p":vector(&body.location, 10_000.)?});
    if let Some(v) = body.linear_velocity.as_ref().and_then(|x| vector(x, 2600.)) {
        item["v"] = json!(v);
    }
    if let Ok(b) = view.get_player_boost_percentage(player)
        && (0.0..=100.).contains(&b)
    {
        item["boost"] = json!(b.round() as u8);
    }
    let q = body.rotation;
    // Keep the full attitude even when the nose is too vertical for a
    // useful ground heading. Missing measurements stay absent.
    if let Some(unit) = attitude([q.x, q.y, q.z, q.w]) {
        item["q"] = json!(unit);
    }
    if let Some(omega) = body.angular_velocity.as_ref().and_then(angular_rate) {
        item["omega"] = json!(omega);
    }
    let dx = 1. - 2. * (q.y * q.y + q.z * q.z);
    let dy = 2. * (q.x * q.y + q.z * q.w);
    let length = dx.hypot(dy);
    if (q.x.hypot(q.y).hypot(q.z).hypot(q.w) - 1.).abs() < 0.01 && length >= 0.7 {
        item["facing"] = json!([dx, dy].map(|x| (f64::from(x / length) * 10000.).round() / 10000.));
    }
    if selected {
        let mut inputs = serde_json::Map::new();
        for (i, value) in controls(view, player).into_iter().enumerate() {
            if let Some(n) = value {
                inputs.insert(
                    CHANNELS[i].to_owned(),
                    if i < JUMP { json!(n) } else { json!(n != 0) },
                );
            }
        }
        if !inputs.is_empty() {
            item["controls"] = Value::Object(inputs);
        }
    }
    Some(item)
}

fn decode(
    replay: &boxcars::Replay,
    owner: Option<&str>,
    study: bool,
    training: bool,
) -> Result<Value, &'static str> {
    let anonymous = owner.is_none();
    let owner = owner.unwrap_or_default();
    let frames = &replay
        .network_frames
        .as_ref()
        .ok_or("Missing game frames")?
        .frames;
    let end = ms(frames.last().ok_or("Empty recording")?.time);
    let epoch = replay
        .properties
        .iter()
        .find_map(|(k, v)| {
            if k != "MatchStartEpoch" {
                return None;
            }
            match v {
                HeaderProp::QWord(n) => Some(*n),
                HeaderProp::Int(n) => u64::try_from(*n).ok(),
                _ => None,
            }
        })
        .filter(|n| (1_420_070_400..4_102_444_800).contains(n))
        .map(|n| n * 1000);
    let mut processor = ReplayProcessor::new(replay).map_err(|_| "Cannot decode player seats")?;
    let size = processor.team_zero.len();
    if !(1..=4).contains(&size) || processor.team_one.len() != size {
        return Err("Replay lacks a stable, balanced roster");
    }
    // The processor also gives native bots synthetic replay-local IDs. Freeze
    // the initial order, and never reassign an absent player's seat by proximity.
    let roster: Vec<_> = processor.iter_player_ids_in_order().cloned().collect();
    if roster.iter().collect::<HashSet<_>>().len() != 2 * size {
        return Err("Ambiguous seats");
    }
    let bot_prop = replay
        .objects
        .iter()
        .position(|s| s == "Engine.PlayerReplicationInfo:bBot");
    let bot_actors: HashSet<_> = frames
        .iter()
        .flat_map(|f| &f.updated_actors)
        .filter(|u| {
            Some(usize::from(u.object_id)) == bot_prop
                && matches!(u.attribute, Attribute::Boolean(true))
        })
        .map(|u| u.actor_id)
        .collect();
    let mut confirmed = false;
    let mut ambiguous = false;
    for update in frames.iter().flat_map(|f| &f.updated_actors) {
        let unique = match &update.attribute {
            Attribute::UniqueId(id) => id.as_ref(),
            Attribute::Reservation(r) => &r.unique_id,
            _ => continue,
        };
        if matches_owner(owner, &unique.remote_id) {
            confirmed = true;
            ambiguous |= unique.local_id != 0 || bot_actors.contains(&update.actor_id);
        }
    }
    let link = !anonymous
        && confirmed
        && !ambiguous
        && roster.iter().filter(|p| matches_owner(owner, p)).count() == 1;
    let mut native = if study {
        let id = roster
            .iter()
            .find(|p| link && matches_owner(owner, p))
            .ok_or("Could not uniquely match the selected player")?;
        Some((id, Study::default()))
    } else {
        None
    };
    let seats: Vec<_> = (0..2 * size)
        .map(|i| format!("{}{}", if i < size { "b" } else { "o" }, i % size))
        .collect();
    let players: Vec<_> = roster
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let mut row =
                json!({"id":seats[i],"team":i/size,"linked":link && matches_owner(owner,p)});
            if native_bot(frames, bot_prop, p) {
                row["nativeBot"] = json!(true);
            }
            row
        })
        .collect();
    let seat = |p: &RemoteId, blue: bool| {
        roster
            .iter()
            .position(|r| r == p)
            .filter(|i| (*i < size) == blue)
            .map(|i| &seats[i])
    };

    let mut events = Vec::new();
    let mut samples: Vec<Value> = Vec::new();
    let mut prior_tick = -STEP;
    let mut cut = true;
    let mut ended = false;
    let mut previous = 0;
    let mut graph = AnalysisNodeCollector::new(
        graph_with_builtin_analysis_nodes(["touch_state"])
            .map_err(|_| "Cannot initialize touch analysis")?,
    );
    let mut collect = |v: &dyn ProcessorView, f: &boxcars::Frame, i: usize, _: f32| {
        let next = Ok(TimeAdvance::NextFrame);
        if ended || samples.len() > MAX_SAMPLES || events.len() > MAX_EVENTS {
            return next;
        }
        graph.process_frame(v, f, i, f.time)?;
        let now = ms(f.time);
        // Discard a pending observation whose nominal time has not arrived.
        // A boundary inside the same 125ms bucket can invalidate it.
        if now <= prior_tick
            && let Some(last) = samples.pop()
        {
            cut |= last["cut"] == true;
            prior_tick = samples
                .last()
                .and_then(|s| s["t"].as_i64())
                .unwrap_or(-STEP);
        }
        cut |= !(0..=STEP).contains(&(now - previous));
        previous = now;
        let state = v
            .get_replicated_state_name()
            .ok()
            .and_then(|n| replay.names.get(n as usize))
            .map(String::as_str);
        ended = matches!(
            state,
            Some("MatchEnded" | "PostMatch" | "GameOver" | "Ended")
        );
        let scored = v.current_frame_goal_events();
        for goal in scored {
            let blue = goal.scoring_team_is_team_0;
            let mut e = json!({"t":ms(goal.time),"label":if blue{"Blue goal"}else{"Orange goal"}});
            if let Some(id) = goal.player.as_ref().and_then(|p| seat(p, blue)) {
                e["playerId"] = json!(id);
            }
            events.push(e);
        }
        let active = !ended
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
                    events.push(json!({"t":ms(stat.time),"playerId":id,"label":"Shot"}));
                }
            }
        }
        if !active || !scored.is_empty() {
            if let Some((_, study)) = &mut native {
                study.cut();
            }
            cut = true;
            return next;
        }
        for demo in v.current_frame_demolish_events() {
            let mut e = json!({"t":ms(demo.time),"label":"Demolition"});
            if let Some(j) = roster.iter().position(|p| p == &demo.attacker) {
                e["playerId"] = json!(seats[j]);
            }
            events.push(e);
        }
        // Raw team touches still break prediction even when contact geometry
        // cannot identify a single car. Assign a seat only on corroboration.
        let assigned = graph.graph().state::<TouchState>().and_then(|s| {
            let [hit] = s.touch_events.as_slice() else {
                return None;
            };
            if !hit.closest_approach_distance.is_some_and(|d| d <= 15.)
                || hit.contact_world_hitbox_point.is_none()
                || !v
                    .current_frame_touch_events()
                    .iter()
                    .all(|e| e.team_is_team_0 == hit.team_is_team_0)
            {
                return None;
            }
            Some((
                seat(hit.player.as_ref()?, hit.team_is_team_0)?,
                ms(hit.time),
            ))
        });
        if let Some((id, t)) = assigned {
            events.push(json!({"t":t,"label":"Touch","playerId":id}));
        } else {
            for hit in v.current_frame_touch_events() {
                events.push(json!({"t":ms(hit.time),"label":"Touch"}));
            }
        }
        if !v.current_frame_demolish_events().is_empty()
            || v.current_in_game_team_player_counts() != [size, size]
            || v.player_count() != size * 2
            || roster
                .iter()
                .enumerate()
                .any(|(j, p)| v.get_player_is_team_0(p).ok() != Some(j < size))
        {
            if let Some((_, study)) = &mut native {
                study.cut();
            }
            cut = true;
            return next;
        }
        // This stream concerns the selected car alone. It is independent of
        // ball and other car samples and never changes the coaching grid.
        if let Some((player, study)) = &mut native {
            study.observe(Observation::read(v, player, now));
        }
        // Save the most recent actual observation at or before each grid tick.
        // Never interpolate through a goal, inactive state or missing body.
        let tick = (now + STEP - 1) / STEP * STEP;
        if tick > end || tick - now > STEP / 2 {
            return next;
        }
        let Ok(body) = v.get_normalized_ball_rigid_body() else {
            cut = true;
            return next;
        };
        let Some(ball) = vector(&body.location, 10_000.) else {
            cut = true;
            return next;
        };
        let Some(cars) = roster
            .iter()
            .zip(&seats)
            .enumerate()
            .map(|(j, (p, id))| car(v, p, id, training || players[j]["linked"] == true))
            .collect::<Option<Vec<_>>>()
        else {
            cut = true;
            return next;
        };
        let mut row = json!({"t":tick,"observedMs":now,"ball":ball});
        row["cars"] = Value::Array(cars);
        if let Some(vel) = body.linear_velocity.as_ref().and_then(|x| vector(x, 6010.)) {
            row["ballVelocity"] = json!(vel);
        }
        // Normalized replay bodies still carry angular velocity in centiradians/s.
        if let Some(spin) = body.angular_velocity.as_ref().and_then(|x| vector(x, 610.)) {
            row["ballSpin"] = json!(spin.map(|x| x / 100.));
        }
        if let Ok(s @ 0..=86400) = v.get_seconds_remaining() {
            row["clock"] = json!(s);
        }
        if let Ok((b, o)) = v.get_team_scores() {
            row["blueScore"] = json!(b);
            row["orangeScore"] = json!(o);
        }
        cut |= tick - prior_tick != STEP;
        if cut {
            row["cut"] = json!(true);
        }
        samples.push(row);
        prior_tick = tick;
        cut = false;
        next
    };
    processor
        .process(&mut collect)
        .map_err(|_| "Replay traversal failed")?;
    if samples.is_empty() {
        return Err("No complete live-play samples");
    }
    if samples.len() > MAX_SAMPLES || events.len() > MAX_EVENTS {
        return Err("Review exceeds output limit");
    }
    events.sort_by_key(|e| e["t"].as_i64());
    events.dedup();
    // Move whole frames rather than recursively cloning every car a second time.
    let mut report = json!({"size":size,"sampleMs":STEP,"durationMs":end});
    report["players"] = Value::Array(players);
    report["frames"] = Value::Array(samples);
    report["events"] = Value::Array(events);
    if anonymous {
        report["ended"] = json!(ended);
    } else {
        report["startedAt"] = json!(epoch);
    }
    if let Some((_, study)) = native {
        report["study"] = study.summary();
        // Many saves finish without the terminal state. False means
        // unconfirmed, not proof that the player left early.
        report["study"]["ended"] = json!(ended);
    }
    Ok(report)
}

fn run() -> Result<(), &'static str> {
    let mut args = env::args_os().skip(1);
    let first = args.next().ok_or("Expected a saved .replay path")?;
    let training = first == "--training-stdin";
    let anonymous = training || first == "--anonymous-stdin";
    let study = first == "--study";
    let path = PathBuf::from(if study {
        args.next().ok_or("Expected a saved .replay path")?
    } else {
        first
    });
    if args.next().is_some()
        || (!anonymous
            && !path
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("replay")))
    {
        return Err("Expected one saved .replay path");
    }
    let mut owner = String::new();
    if !anonymous && !io::stdin().is_terminal() {
        io::stdin()
            .take(256)
            .read_to_string(&mut owner)
            .map_err(|_| "Invalid selection")?;
    }
    let input: Box<dyn Read> = if anonymous {
        if io::stdin().is_terminal() {
            return Err("Expected piped replay bytes");
        }
        Box::new(io::stdin().lock())
    } else {
        Box::new(File::open(path).map_err(|_| "Cannot read replay")?)
    };
    let mut bytes = Vec::new();
    input
        .take(MAX_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| "Read failed")?;
    if bytes.len() as u64 > MAX_BYTES {
        return Err("Replay exceeds file limit");
    }
    let summary = review_bytes(
        &bytes,
        (!anonymous).then_some(owner.as_str()),
        study,
        training,
    )?;
    serde_json::to_writer(io::stdout().lock(), &summary).map_err(|_| "Output failed")
}

pub(crate) fn review_bytes(
    bytes: &[u8],
    owner: Option<&str>,
    study: bool,
    training: bool,
) -> Result<Value, &'static str> {
    let mut replay = boxcars::ParserBuilder::new(bytes)
        .always_check_crc()
        .must_parse_network_data()
        .parse()
        .map_err(|_| "Invalid or unsupported replay")?;
    if !replay.game_type.ends_with("Replay_Soccar_TA") {
        return Err("Expected a Soccar recording");
    }
    let frames = &mut replay
        .network_frames
        .as_mut()
        .ok_or("No game frames")?
        .frames;
    let origin = frames.first().ok_or("Empty recording")?.time;
    if frames.len() > 100_000 {
        return Err("Too many frames");
    }
    let mut previous = 0.;
    for frame in frames {
        frame.time -= origin;
        if !(previous..=21600.).contains(&frame.time) {
            return Err("Invalid replay timestamps");
        }
        previous = frame.time;
    }
    decode(&replay, owner, study, training)
}

fn main() -> std::process::ExitCode {
    // Parser errors must not echo raw replay metadata or account identifiers.
    std::panic::set_hook(Box::new(|_| eprintln!("Replay processing failed")));
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            std::process::ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(at: i64, values: Inputs) -> Option<Observation> {
        Some(Observation {
            at,
            p: [0., 0., 17.],
            values,
            roll: None,
        })
    }

    #[test]
    fn sample_edges_require_both_ends_and_count_one_interval_for_multiple_changes() {
        let mut s = Study::default();
        let mut values = [Some(0); 7];
        s.observe(sample(0, values));
        values[0] = Some(128);
        values[5] = Some(1);
        s.observe(sample(33, values));
        s.observe(sample(67, values));
        values[5] = None;
        s.observe(sample(100, values));
        values[5] = Some(0);
        s.observe(sample(134, values));
        let report = s.summary();
        assert_eq!(report["frames"], 5);
        assert_eq!(report["activeMs"], 134);
        assert_eq!(report["intervalsChanged"], 1);
        assert_eq!(
            report["controls"]["Steer"],
            json!({
                "observed":4,"changes":1,"starts":0,"heldMs":0,"knownMs":134
            })
        );
        assert_eq!(
            report["controls"]["Boosting"],
            json!({
                "observed":2,"changes":1,"starts":1,"heldMs":34,"knownMs":67
            })
        );
        assert_eq!(report["jumpToDodge"]["medianMs"], Value::Null);
    }

    #[test]
    fn no_edges_across_inactive_missing_displaced_or_sparse_state() {
        let mut s = Study::default();
        s.observe(sample(0, [Some(0); 7]));
        s.cut();
        s.observe(sample(33, [Some(1); 7]));
        s.observe(None);
        s.observe(sample(66, [Some(0); 7]));
        s.observe(sample(166, [Some(1); 7]));
        s.observe(sample(166, [Some(0); 7]));
        let mut moved = sample(199, [Some(1); 7]).unwrap();
        moved.p[0] = 1700.;
        s.observe(Some(moved));
        assert_eq!(s.frames, 6);
        assert_eq!(s.intervals, 0);
        assert_eq!(s.changed, 0);
    }

    #[test]
    fn only_pairs_an_unambiguous_jump_followed_by_one_known_action() {
        let mut s = Study::default();
        for (i, next) in [DODGE, DOUBLE, DODGE, DOUBLE, DODGE]
            .into_iter()
            .enumerate()
        {
            s.cut();
            let mut values = [Some(0); 7];
            s.observe(sample(0, values));
            values[JUMP] = Some(1);
            s.observe(sample(33, values));
            values[JUMP] = Some(0);
            if i == 2 {
                values[DOUBLE] = None;
            }
            s.observe(sample(66, values));
            if i == 3 {
                s.cut();
            }
            values[next] = Some(1);
            if i == 4 {
                values[DOUBLE] = Some(1);
            }
            s.observe(sample(100, values));
            values[DOUBLE] = Some(1);
            s.observe(sample(133, values));
        }
        let report = s.summary();
        for key in ["jumpToDoubleJump", "jumpToDodge"] {
            assert_eq!(report[key], json!({"count":1,"totalMs":67,"medianMs":67}));
        }
    }

    #[test]
    fn body_roll_uses_the_nose_axis_only_above_the_pitch_and_excludes_reversals() {
        let high = [0., 0., 500.];
        let q = attitude([0., 0., 0.707, 0.707]).unwrap();
        assert!(airborne_roll(high, q, [0., 2., 0.]).unwrap() > 1.99);
        assert!(airborne_roll(high, q, [2., 0., 0.]).unwrap().abs() < 0.001);
        assert_eq!(airborne_roll([0., 0., 17.], q, [0., 2., 0.]), None);
        assert_eq!(airborne_roll([4000., 0., 500.], q, [0., 2., 0.]), None);
        let mut s = Study::default();
        for (n, roll) in [Some(2.), Some(1.5), Some(-2.), None, Some(-3.)]
            .into_iter()
            .enumerate()
        {
            s.observe(Some(Observation {
                at: n as i64 * 33,
                p: high,
                values: [None; 7],
                roll,
            }));
        }
        assert_eq!(s.air_ms, 66);
        assert_eq!(s.roll_ms, 33);
    }

    #[test]
    fn vertical_attitude_is_normalized_without_guessing_missing_components() {
        let q = attitude([0., -0.708, 0., 0.708]).unwrap();
        assert_eq!(q, [0., -0.707107, 0., 0.707107]);
        assert!((q.iter().map(|x| x * x).sum::<f64>() - 1.).abs() < 0.000002);
        assert_eq!(attitude([0.; 4]), None);
        assert_eq!(attitude([0., 0., 0., 1.3]), None);
        assert_eq!(attitude([0., 0., f32::NAN, 1.]), None);
    }

    #[test]
    fn angular_velocity_preserves_axes_and_rejects_unreasonable_magnitudes() {
        let rate = |x, y, z| angular_rate(&Vector3f { x, y, z });
        assert_eq!(rate(-225., 50., 125.), Some([-2.25, 0.5, 1.25]));
        assert_eq!(rate(0., 0., 0.), Some([0.; 3]));
        assert_eq!(rate(500., 500., 0.), None);
        assert_eq!(rate(0., f32::INFINITY, 0.), None);
    }
}
