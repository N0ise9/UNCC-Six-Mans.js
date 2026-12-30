"""Synthetic league windows exercise scheduling without opening a GPU or a game."""
from copy import deepcopy
from itertools import permutations, product
from unittest import TestCase

from league_schedule import (DEFAULT, MAXIMUM, MINIMUM, RIVALS, SKILLS, Schedule,
                             allowed, empty, improved, layout, propose, validate)


def sample(mix=DEFAULT, *, fields=120, wins=10, touches=25, conceded=20):
    """One regulation period per arena. Both self-play teams contribute."""
    rows = empty()
    for key, r in rows.items():
        teams = fields*mix[key]//100*(2 if key == "self" else 1)
        r.update(ticks=4500*teams, games=20, wins=wins if key == "champion" else 0,
                 touches=500, opposingTouches=500, goalsAgainst=2*teams)
    rows["nexto"].update(touches=10*touches, opposingTouches=10*(100-touches),
                         goalsAgainst=conceded*fields*mix["nexto"]//100)
    return rows


def observe(schedule, mode, rows, actual=None, *, champion_ready=True):
    outcomes = {k: {name: r[name] for name in ("games", "wins", "draws")} for k, r in rows.items()}
    measures = {k: {name: value for name, value in r.items() if name not in outcomes[k]}
                for k, r in rows.items()}
    schedule.observe(dict(mode=mode, actual=actual or schedule.targets()[mode], championReady=champion_ready,
                          measures=measures, opponents=outcomes))


def cycles(schedule, count, start=0, mode=1, **kwargs):
    for i in range(count):
        observe(schedule, mode, sample(schedule.targets()[mode], **kwargs))
        schedule.review(start+i+1)


class LayoutTests(TestCase):
    def test_every_legal_transfer_preserves_pairs_floors_and_unrelated_games(self):
        self.assertEqual(DEFAULT, dict(self=40, champion=30, nexto=25, history=5))
        self.assertEqual(MINIMUM, dict(self=30, champion=20, nexto=15, history=5))
        self.assertEqual(MAXIMUM, dict(self=50, champion=45, nexto=30, history=15))
        for portions in product(*(range(MINIMUM[k], MAXIMUM[k]+1, 5) for k in RIVALS)):
            if sum(portions) != 100:
                continue
            mix = dict(zip(RIVALS, portions))
            for fields in (40, 80, 120):
                initial = layout(fields, mix)
                self.assertEqual(initial, layout(fields, mix, initial))
                self.assertEqual([initial.count(i) for i in range(4)],
                                 [fields*n//100 for n in portions])
                for donor, receiver in permutations(RIVALS, 2):
                    valid = mix[donor] > MINIMUM[donor] and mix[receiver] < MAXIMUM[receiver]
                    self.assertEqual(allowed(mix, donor, receiver), valid)
                    if not valid:
                        continue
                    target = {**mix, donor:mix[donor]-5, receiver:mix[receiver]+5}
                    after = layout(fields, target, initial)
                    self.assertEqual(after[::2], after[1::2])
                    self.assertEqual(after[:fields*7//10], initial[:fields*7//10])
                    delta = [(RIVALS[a], RIVALS[b]) for a, b in zip(initial, after) if a != b]
                    self.assertEqual(delta, [(donor, receiver)]*(fields//20))

    def test_invalid_budget_or_corrupt_layout_is_rejected(self):
        for bad in (dict(DEFAULT, nexto=30), dict(DEFAULT, self=39, champion=31),
                    dict(DEFAULT, self=40.), dict(DEFAULT, history=0, nexto=30), {}):
            with self.assertRaises(ValueError):
                validate(bad)
        for n in (20, 41):
            with self.assertRaises(ValueError):
                layout(n, DEFAULT)
        current = layout(120, DEFAULT)
        broken = current.copy()
        broken[-1], broken[-13] = broken[-13], broken[-1]
        for bad in (current[:-1], current[::-1], broken):
            with self.assertRaises(ValueError):
                layout(120, DEFAULT, bad)
        with self.assertRaises(ValueError):
            layout(120, dict(DEFAULT, self=30, champion=40), current)


class EvidenceTests(TestCase):
    def test_keep_mix_on_broad_improvement_and_never_raid_self_play_for_a_floor_bound_rival(self):
        rows = [sample(wins=8, touches=19), sample(wins=10, touches=20), sample(wins=11, touches=24, conceded=17)]
        self.assertIsNone(propose(DEFAULT, rows))
        mix = dict(self=40, champion=40, nexto=15, history=5)
        self.assertIsNone(propose(mix, [sample(mix, touches=10) for _ in range(3)]))

    def test_control_and_scoring_transfer_need_real_volume(self):
        a, b = sample(), sample()
        a["champion"].update(possessionTicks=200, opposingPossessionTicks=800)
        b["champion"].update(possessionTicks=30, opposingPossessionTicks=70)
        self.assertFalse(improved(a, b))
        b["champion"].update(possessionTicks=300, opposingPossessionTicks=700)
        self.assertTrue(improved(a, b))
        b = sample()
        b["champion"]["goalsFor"] = 19
        self.assertFalse(improved(a, b))
        b["champion"]["goalsFor"] = 20
        self.assertTrue(improved(a, b))
    def test_respect_caps_and_fall_back_only_to_permitted_donors(self):
        growth = [sample(touches=25), sample(touches=26), sample(touches=30, conceded=17)]
        self.assertIsNone(propose(dict(DEFAULT, nexto=30, self=35), growth))
        at_self_floor = dict(DEFAULT, self=30, champion=40)
        self.assertEqual(propose(at_self_floor, growth)[:2], ("champion", "nexto"))
        close = [sample(wins=8) for _ in range(3)]
        self.assertIsNone(propose(dict(DEFAULT, champion=45, self=35, nexto=15), close))
        starved = [sample(touches=10, wins=1) for _ in range(3)]
        self.assertIsNone(propose(dict(DEFAULT, champion=20, self=50), starved))

    def test_champion_requires_repeated_reachable_losses_and_counts_draws(self):
        for wins in ([12, 10, 5], [1, 1, 1], [10, 10, 10]):
            self.assertIsNone(propose(DEFAULT, [sample(wins=n) for n in wins]))
        rows = [sample(wins=n) for n in (8, 7, 10)]
        self.assertEqual(propose(DEFAULT, rows)[:2], ("self", "champion"))
        for row in rows:
            row["champion"]["draws"] = 6
        self.assertIsNone(propose(DEFAULT, rows))

    def test_nexto_needs_touch_volume_and_a_consistent_direction(self):
        rows = [sample(touches=10) for _ in range(3)]
        self.assertEqual(propose(DEFAULT, rows)[:2], ("nexto", "champion"))
        rows[2]["nexto"].update(touches=9, opposingTouches=90)
        self.assertIsNone(propose(DEFAULT, rows))
        rows = [sample(touches=10, wins=2) for _ in range(3)]
        self.assertEqual(propose(DEFAULT, rows)[:2], ("nexto", "self"))
        rows = [sample(touches=25), sample(touches=26), sample(touches=30)]
        self.assertIsNone(propose(DEFAULT, rows))
        rows[-1] = sample(touches=30, conceded=17)
        self.assertEqual(propose(DEFAULT, rows)[:2], ("self", "nexto"))
        rows[1] = sample(touches=20)
        self.assertIsNone(propose(DEFAULT, rows))

    def test_mechanical_practice_requires_opportunities_per_team_minute(self):
        for success, attempt, _, label in SKILLS:
            with self.subTest(skill=label):
                rows = [sample() for _ in range(3)]
                for r in rows:
                    r["champion"][attempt] = 36
                    r["self"][attempt] = 96
                    if success == "aerialHits":
                        r["self"][success] = 24
                self.assertIsNone(propose(DEFAULT, rows))
                for r in rows:
                    r["self"][attempt] = 120
                result = propose(DEFAULT, rows)
                self.assertEqual(result[:2], ("champion", "self"))
                self.assertIn(label, result[2])
                rows[0]["champion"][attempt] = 29
                self.assertIsNone(propose(DEFAULT, rows))
                rows[0]["champion"].update({attempt:36, success:36})
                self.assertIsNone(propose(DEFAULT, rows))

    def test_extra_flights_must_yield_repeated_airborne_contacts_before_replacing_champion(self):
        rows = [sample() for _ in range(3)]
        for r in rows:
            r["champion"].update(aerials=36, aerialHits=3)
            r["self"]["aerials"] = 200

        # At the default mix self has 96 learner teams to the champion's
        # 36, so eight hits in self-play match three against the champion.
        for hits in ((0, 0, 0), (4, 30, 30), (8, 8, 8), (9, 9, 9),
                     (30, 5, 5), (10, 10, 5)):
            with self.subTest(hits=hits):
                for r, n in zip(rows, hits):
                    r["self"]["aerialHits"] = n
                self.assertIsNone(propose(DEFAULT, rows))

        for r in rows:
            r["self"]["aerialHits"] = 10
        source, dest, reason = propose(DEFAULT, rows)
        self.assertEqual((source, dest), ("champion", "self"))
        self.assertIn("airborne touches", reason)

    def test_rare_hits_cannot_displace_champion_even_when_champion_has_none(self):
        rows = [sample() for _ in range(3)]
        for r in rows:
            r["champion"]["aerials"] = 40
            r["self"].update(aerials=150, aerialHits=1)
        self.assertIsNone(propose(DEFAULT, rows))
        for r in rows:
            r["self"]["aerialHits"] = 5
        self.assertEqual(propose(DEFAULT, rows)[:2], ("champion", "self"))

    def test_airborne_contact_check_only_applies_to_removing_champion_fields(self):
        rows = [sample(touches=10) for _ in range(3)]
        for r in rows:
            r["champion"]["aerials"] = 40
            r["self"]["aerials"] = 150
        self.assertEqual(propose(DEFAULT, rows)[:2], ("nexto", "self"))

    def test_history_requires_decline_in_both_environments(self):
        rows = [sample() for _ in range(3)]
        for i, r in enumerate(rows):
            r["champion"].update(aerials=100, aerialHits=80 if not i else 50)
            r["self"].update(aerials=100, aerialHits=80)
        self.assertIsNone(propose(DEFAULT, rows))
        rows[1]["self"]["aerialHits"] = 50
        self.assertIsNone(propose(DEFAULT, rows))
        rows[2]["self"]["aerialHits"] = 50
        self.assertEqual(propose(DEFAULT, rows)[:2], ("self", "history"))

    def test_improvement_needs_transfer_and_respects_regressions(self):
        base = sample()
        after = deepcopy(base)
        after["history"]["wins"] = 20
        after["self"]["goalsFor"] = 99
        self.assertFalse(improved(base, after))
        for a, b in (("kickoffWins", "kickoffs"), ("interventions", "threats"),
                     ("challengeWins", "challenges"), ("conversions", "shots")):
            before, better = sample(), sample()
            before["nexto"].update({a:5, b:59})
            better["nexto"].update({a:15, b:60})
            self.assertFalse(improved(before, better))
            before["nexto"][b] = 60
            self.assertTrue(improved(before, better))
            better["champion"]["wins"] = 7
            self.assertFalse(improved(before, better))
        self.assertTrue(improved(base, sample(conceded=17)))
        self.assertFalse(improved(base, sample(wins=15, conceded=25)))

    def test_touch_share_transfer_needs_enough_opportunities_on_both_sides_of_trial(self):
        before, after = sample(), sample()
        after["nexto"].update(touches=1, opposingTouches=0)
        self.assertFalse(improved(before, after))
        before["nexto"].update(touches=1, opposingTouches=3)
        after["nexto"].update(touches=35, opposingTouches=65)
        self.assertFalse(improved(before, after))
        before["nexto"].update(touches=25, opposingTouches=75)
        self.assertTrue(improved(before, after))


class WindowTests(TestCase):
    def test_require_finished_games_and_full_field_exposure_in_every_category(self):
        for fields, rival in product((40, 80, 120), RIVALS):
            s = Schedule()
            first, missing = sample(fields=fields), empty()
            first[rival]["ticks"] -= 1
            missing[rival]["ticks"] = 1
            observe(s, 2, first)
            s.review(1, fields=fields)
            self.assertEqual(s.report()["2"]["cycles"], 0)
            observe(s, 2, missing)
            s.review(2, fields=fields)
            self.assertEqual(s.report()["2"]["cycles"], 1)
        for rival, games in (("self", 11), ("champion", 11), ("nexto", 7), ("history", 0)):
            s = Schedule()
            first = sample(wins=0)
            first[rival]["games"] = games
            observe(s, 1, first)
            s.review(1)
            self.assertEqual(s.report()["1"]["cycles"], 0)

    def test_each_mode_changes_independently_and_mixed_windows_are_ignored(self):
        s = Schedule()
        for update in range(1, 4):
            observe(s, 1, sample(touches=10))
            observe(s, 2, sample(wins=8))
            observe(s, 3, sample())
            s.review(update)
            if update < 3:
                self.assertTrue(all(mix == DEFAULT for mix in s.targets().values()))
        self.assertEqual(s.targets(), {1:dict(DEFAULT, nexto=20, champion=35),
                                       2:dict(DEFAULT, self=35, champion=35), 3:DEFAULT})
        self.assertEqual(s.report()["1"]["actual"], DEFAULT)
        for update, mix in enumerate((dict(DEFAULT, nexto=22.5, champion=32.5), s.targets()[1]), 4):
            observe(s, 1, sample(touches=10), actual=mix)
            s.review(update)
            self.assertEqual(s.report()["1"]["cycles"], 0)
            self.assertEqual(s.rows["1"]["collecting"], empty())
        cycles(s, 1, start=5)
        self.assertEqual(s.report()["1"]["cycles"], 1)

    def test_unsuccessful_trial_rolls_back_once_and_blocks_repeated_shift(self):
        s = Schedule()
        cycles(s, 3, wins=8)
        observe(s, 1, empty())
        cycles(s, 3, start=3, wins=8)
        self.assertEqual(s.targets()[1], DEFAULT)
        observe(s, 1, empty())
        cycles(s, 5, start=6, wins=8)
        history = s.report()["1"]["changes"]
        self.assertEqual([(c["update"], c["from"], c["to"]) for c in history],
                         [(3, "self", "champion"), (6, "champion", "self")])
        self.assertEqual(s.targets()[1], DEFAULT)
        self.assertEqual(s.rows["1"]["blocked"], ["self", "champion"])

    def test_restart_preserves_trial_and_success_keeps_adjustment(self):
        s = Schedule()
        cycles(s, 3, touches=10)
        target = s.targets()[1]
        resumed = Schedule(deepcopy(s.rows))
        self.assertEqual(resumed.report()["1"]["actual"], target)
        observe(resumed, 1, empty())
        cycles(resumed, 2, start=3, touches=20)
        resumed = Schedule(deepcopy(resumed.rows))
        cycles(resumed, 1, start=5, touches=20)
        self.assertEqual(resumed.targets()[1], target)
        self.assertIsNone(resumed.rows["1"]["trial"])
        self.assertEqual(resumed.report()["1"]["cycles"], 0)
        self.assertEqual(len(resumed.report()["1"]["changes"]), 1)

    def test_champion_change_clears_evidence_and_preserves_history_and_target(self):
        s = Schedule()
        cycles(s, 3, wins=8)
        target = s.targets()
        observe(s, 1, empty())
        cycles(s, 1, start=3)
        observe(s, 1, sample(target[1]))
        self.assertTrue(s.report()["1"]["sampleComplete"])
        s.review(5, new_champion=True)
        self.assertEqual(s.targets(), target)
        snapshot = s.report()["1"]
        self.assertFalse(snapshot["sampleComplete"])
        self.assertEqual(snapshot["cycles"], 0)
        self.assertEqual(snapshot["sample"]["champion"]["ticks"], 0)
        self.assertEqual(len(snapshot["changes"]), 1)
        self.assertIsNone(s.rows["1"]["trial"])
        self.assertIsNone(s.rows["1"]["blocked"])

    def test_champion_handoff_waits_for_all_fields_and_discards_straddling_batch(self):
        s = Schedule()
        s.review(1, new_champion=True)
        for update, ready in enumerate((False, False, True), 2):
            observe(s, 1, sample(), champion_ready=ready)
            s.review(update)
            self.assertEqual(s.rows["1"]["collecting"], empty())
            self.assertEqual(s.report()["1"]["cycles"], 0)
        cycles(s, 1, start=4)
        self.assertEqual(s.report()["1"]["cycles"], 1)

    def test_partial_collection_resumes_and_prior_window_stays_visible(self):
        s = Schedule()
        first, missing = sample(), empty()
        first["nexto"]["ticks"] -= 1
        missing["nexto"]["ticks"] = 1
        observe(s, 3, first)
        self.assertFalse(s.report()["3"]["sampleComplete"])
        resumed = Schedule(deepcopy(s.rows))
        observe(resumed, 3, missing)
        resumed.review(1)
        window = resumed.report()["3"]["sample"]
        self.assertEqual(window["nexto"]["ticks"], sample()["nexto"]["ticks"])
        self.assertNotIn("games", window["champion"])
        observe(resumed, 3, sample(touches=12))
        self.assertTrue(resumed.report()["3"]["sampleComplete"])
        self.assertEqual(resumed.report()["3"]["sample"], window)

    def test_history_and_windows_are_bounded_and_bad_checkpoints_rejected(self):
        s = Schedule()
        cycles(s, 9)
        self.assertEqual(len(s.rows["1"]["windows"]), 3)
        s.rows["1"]["changes"] = [{"update":i} for i in range(6)]
        cycles(s, 3, start=9, wins=8)
        history = s.report()["1"]["changes"]
        self.assertEqual(len(history), 6)
        self.assertEqual(history[0]["update"], 1)
        for malformed in ({"1":s.rows["1"]}, {**s.rows, "2":dict(s.rows["2"], changes=history+[{}])},
                          {**s.rows, "2":dict(s.rows["2"], target=dict(DEFAULT, self=10))}):
            with self.assertRaises(ValueError):
                Schedule(deepcopy(malformed))
