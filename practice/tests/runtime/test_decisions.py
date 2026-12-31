import unittest
from dataclasses import replace

from arena import Car, Frame
from decisions import context


def car(i, team, x, y, z=17):
    return Car(i, team, (x, y, z), (0, 0, 0), 0, 45)


def play(x, y, mine, opponent, *others):
    me = car(1, 0, x, y - mine)
    rival = car(2, 1, x, y + opponent)
    now = Frame(1.0, me, (rival, *others), (x, y, 93), (0, 0, 0))
    return replace(now, time=0.5, me=car(1, 0, x, y - mine - 200)), now


def flip(f):
    def mirrored(c):
        x, y, z = c.pos
        return replace(c, team=1 - c.team, pos=(-x, -y, z))

    x, y, z = f.ball
    return replace(f, me=mirrored(f.me), others=tuple(map(mirrored, f.others)), ball=(-x, -y, z))


class DecisionsTests(unittest.TestCase):
    def test_closing_and_retreating_rivals_have_different_reads(self):
        before, now = play(0, 500, 250, 1100)
        self.assertEqual(context(before, now), "solo/onBall/0/0/0/1/0/0")
        closing = replace(before, others=(car(2, 1, 0, 2150),))
        self.assertIsNone(context(closing, now))
        leaving = replace(before, others=(car(2, 1, 0, 1100),))
        self.assertEqual(context(leaving, now), "solo/onBall/0/0/0/1/-1/0")

    def test_comparable_side_and_team_cover(self):
        before, now = play(2100, 2000, 300, 2100, car(3, 0, 1700, 500), car(4, 1, 1300, -200))
        expected = "first/onBall/1/1/1/0/0/0"
        self.assertEqual(context(before, now), expected)
        self.assertEqual(context(flip(before), flip(now)), expected)

    def test_sole_defender_keeps_last_role_even_if_closest_teammate_to_ball(self):
        before, now = play(0, -2200, 1050, 260, car(3, 0, 2800, -500), car(4, 1, 900, -1400))
        before = replace(before, others=(*before.others[1:], car(2, 1, 0, -1450)))
        self.assertEqual(context(before, now), "last/pressure/0/-1/0/1/1/0")

    def test_middle_support_recognizes_teammate_commit(self):
        before, now = play(0, 1000, 1700, 1400, car(3, 0, 0, 800), car(4, 1, 2000, 0),
                           car(5, 0, 0, -3000), car(6, 1, 0, 3300))
        self.assertEqual(context(before, now), "support/support/1/0/0/0/0/0")
        old = (before.others[0], car(3, 0, 0, 200), *before.others[2:])
        pushing = replace(before, others=old)
        self.assertEqual(context(pushing, now), "support/teammatePush/1/0/0/0/0/0")
        self.assertEqual(context(flip(pushing), flip(now)), context(pushing, now))

    def test_js_rounding_on_bin_edges(self):
        for y, expected in [(-1700, "0"), (-1701, "-1"), (1700, "1")]:
            before, now = play(1900, y, 200, 1500)
            now = replace(now, me=replace(now.me, boost=15))
            self.assertEqual(context(before, now), f"solo/onBall/0/{expected}/1/0/0/1")

    def test_unmeasured_and_discontinuous_play_abstains(self):
        before, now = play(0, 500, 250, 1100)
        for invalid in (replace(before, time=0), replace(before, time=0.8), replace(before, kickoff=True),
                        replace(before, others=()), replace(before, others=(car(3, 1, 0, 1600),)),
                        replace(before, others=(replace(before.others[0], demolished=True),)),
                        replace(before, me=replace(before.me, demolished=True)), replace(before, scores=(1, 0)),
                        replace(before, ball=(0, -4600, 93)), replace(before, me=car(1, 0, -4000, 0))):
            self.assertIsNone(context(invalid, now))
        self.assertIsNone(context(before, replace(now, ball=(0, 500, 400))))
        self.assertIsNone(context(*play(0, 0, 250, 1100)))
        self.assertIsNone(context(replace(now, time=0.5), now))
        extra = [car(i, i % 2, 0, -1500 - 250 * i) for i in range(3, 9)]
        self.assertIsNone(context(*play(0, 500, 250, 1100, *extra)))
