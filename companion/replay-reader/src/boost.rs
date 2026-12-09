use boxcars::{RemoteId, Vector3f};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use subtr_actor::{
    ArenaGeometry, BoostPadEvent, BoostPadEventKind, BoostPadSize,
    boost_pad_locations::boost_pad_layout_for_arena,
};

#[derive(Default)]
struct Pad {
    center: Option<(i32, i32)>,
    conflicting: bool,
    by_team: [u32; 2],
}

pub struct ReplayBoost {
    layout: Vec<(i32, i32, f32)>,
    pads: HashMap<String, Pad>,
    total: u32,
    saw_covered_pickup: bool,
    missing_credit: bool,
}

impl ReplayBoost {
    pub fn new(arena: Option<&ArenaGeometry>) -> Self {
        let layout = boost_pad_layout_for_arena(arena)
            .iter()
            .map(|(p, size)| {
                let radius = match size {
                    BoostPadSize::Small => 200.,
                    BoostPadSize::Big => 250.,
                };
                (p.x.round() as i32, p.y.round() as i32, radius)
            })
            .collect();
        Self {
            layout,
            pads: HashMap::new(),
            total: 0,
            saw_covered_pickup: false,
            missing_credit: false,
        }
    }

    fn center(&self, position: &Vector3f) -> Option<(i32, i32)> {
        if !(-30. ..=210.).contains(&position.z) {
            return None;
        }
        let mut candidates = self.layout.iter().filter(|(x, y, radius)| {
            (position.x - *x as f32).hypot(position.y - *y as f32) <= *radius
        });
        let &(x, y, _) = candidates.next()?;
        candidates.next().is_none().then_some((x, y))
    }
    pub fn located_pickup(
        &self,
        event: &BoostPadEvent,
        owner: &RemoteId,
    ) -> Option<(i32, i32, bool)> {
        if event.player.as_ref() != Some(owner)
            || !matches!(event.kind, BoostPadEventKind::PickedUp { .. })
        {
            return None;
        }
        let center = self.center(event.player_position.as_ref()?)?;
        self.layout
            .iter()
            .find(|&&(x, y, _)| (x, y) == center)
            .map(|&(x, y, radius)| (x, y, radius == 250.))
    }

    pub fn observe(
        &mut self,
        event: &BoostPadEvent,
        owner: &RemoteId,
        team: Option<bool>,
        owner_has_car: bool,
    ) {
        if !matches!(event.kind, BoostPadEventKind::PickedUp { .. }) {
            return;
        }
        let Some(ref actor) = event.player else {
            self.missing_credit = true;
            return;
        };
        self.saw_covered_pickup |= owner_has_car;
        if actor == owner {
            self.total += 1;
        }
        if event.pad_id.is_empty()
            || (!self.pads.contains_key(&event.pad_id) && self.pads.len() >= 256)
        {
            return;
        }
        let center = event.player_position.as_ref().and_then(|p| self.center(p));
        let pad = self.pads.entry(event.pad_id.clone()).or_default();
        // The actor's site is fixed. Conflicting close approaches make that actor
        // unusable for a map, even if a later touch returns to its first location.
        if let Some(site) = center {
            if pad.center.is_some_and(|existing| existing != site) {
                pad.conflicting = true;
            }
            pad.center = Some(site);
        }
        if actor == owner
            && let Some(blue) = team
        {
            pad.by_team[usize::from(!blue)] += 1;
        }
    }

    pub fn finish(self) -> Option<Value> {
        if self.total == 0 && (!self.saw_covered_pickup || self.missing_credit) {
            return None;
        }
        let mut sites = BTreeMap::new();
        for pad in self.pads.values().filter(|p| !p.conflicting) {
            if let Some((x, y)) = pad.center {
                for (team, &count) in pad.by_team.iter().enumerate().filter(|(_, n)| **n > 0) {
                    *sites.entry((team as i32, x, y)).or_insert(0u32) += count;
                }
            }
        }
        let pads: Vec<_> = sites
            .into_iter()
            .take(128)
            .map(|((team, x, y), count)| json!([team, x, y, count]))
            .collect();
        Some(json!({"pickups":self.total, "pads":pads}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use subtr_actor::BoostPadEventKind::{Available, PickedUp};

    #[test]
    fn only_awarded_owner_pickups_count_and_conflicting_or_missing_sites_stay_unmapped() {
        let a = RemoteId::Steam(111);
        let other = RemoteId::Steam(222);
        let mut counts = ReplayBoost::new(Some(&ArenaGeometry::default()));
        let event = |id: &str, player: Option<RemoteId>, x: f32, y: f32, kind| BoostPadEvent {
            pad_id: id.into(),
            player,
            player_position: Some(Vector3f { x, y, z: 21. }),
            time: 1.,
            frame: 12,
            kind,
        };
        let picked = PickedUp { sequence: 1 };
        for (id, player, x, y, kind) in [
            ("left", Some(a.clone()), -3075., -4090., picked),
            ("left", Some(a.clone()), -3075., -4090., Available),
            ("right", Some(a.clone()), 3062., 4100., picked),
            ("far", Some(a.clone()), 6000., 6000., picked),
            ("right", Some(other.clone()), -3070., 4090., picked),
            ("left", Some(other), -3100., -4090., picked),
            ("left", None, -3072., -4090., picked),
        ] {
            counts.observe(&event(id, player, x, y, kind), &a, Some(false), true);
        }
        assert_eq!(
            counts.finish(),
            Some(json!({"pickups":3,"pads":[[1,-3072,-4096,1]]}))
        );
    }

    #[test]
    fn unknown_pad_stream_and_uncredited_instigators_cannot_establish_zero() {
        let a = RemoteId::Steam(111);
        let new = || ReplayBoost::new(None);
        let mut counts = new();
        assert!(new().finish().is_none());
        let mut e = BoostPadEvent {
            kind: PickedUp { sequence: 1 },
            pad_id: "p".into(),
            time: 0.,
            frame: 0,
            player: Some(RemoteId::Steam(222)),
            player_position: None,
        };
        counts.observe(&e, &a, None, true);
        assert_eq!(counts.finish(), Some(json!({"pickups":0,"pads":[]})));
        let mut counts = new();
        counts.observe(&e, &a, None, true);
        e.player = None;
        counts.observe(&e, &a, None, true);
        assert!(counts.finish().is_none());
    }
}
