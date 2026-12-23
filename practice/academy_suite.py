"""Ordered Academy curriculum. Only the first unfinished skill can train."""
from academy_curriculum import GROUND, Skill, Standard


COURSES = {
    "Driving and recovery": (
        "driving", "car_control", "speed", "pathing", "powerslide", "recovery", "half_flip",
        "dodge", "diagonal_flip", "double_jump", "wave_dash", "speed_flip", "kickoff"),
    "Possession and boost": (
        "boost", "small_pads", "pacing", "control", "catch", "ground_dribble", "bounce_dribble"),
    "Shooting": (
        "ground", "direction", "placement", "power_shot", "flip_shot", "hook_shot", "chip_shoot"),
    "Defense and pressure": (
        "trajectory", "reaction", "defense", "save", "low_boost_save", "corner_clear",
        "challenge", "fake_challenge", "fake", "demo", "avoid_demo", "boost_steal"),
    "Team play": ("positioning", "pass_play", "joint_pass", "redirect"),
    "Flight and walls": (
        "air_control", "aerial", "fast_aerial", "reverse_aerial", "air_roll_shot", "wall",
        "wall_shot", "backboard", "backboard_clear", "squishy_save", "ground_air", "air_dribble",
        "air_bump", "ceiling_shot", "double_touch", "triple_touch", "quad_touch"),
    "Flicks and resets": (
        "flick", "flick_45", "flick_90", "delayed_flick", "flip_reset", "chain_reset",
        "musty_wall", "musty_ceiling"),
    "Pinches and dishes": ("wall_pinch", "ceiling_pinch", "ground_pinch", "kuxir", "doomsee"),
    "Freestyle": (
        "stall", "pancake", "pogo", "turtle", "two_wheel_drift", "shuffle", "horse_dash",
        "hel_jump", "sonic_flip", "lix_jump", "ceiling_musty_double"),
}
ORDER = tuple(key for group in COURSES.values() for key in group)
TITLES = {
    "driving": GROUND.name, "ground": "Ground shooting", "control": "Ball control",
    "boost": "Boost management", "small_pads": "Small boost pads", "catch": "Catching",
    "trajectory": "Trajectory reads", "reaction": "Reaction time", "challenge": "50/50 challenges",
    "direction": "Hit direction", "placement": "Shot placement", "chip_shoot": "Chip and shoot",
    "demo": "Demolitions", "avoid_demo": "Demo avoidance", "joint_pass": "Coordinated passing",
    "wall": "Wall play", "backboard": "Backboard reads", "ground_air": "Ground to air",
    "air_bump": "Air dribble bumps", "quad_touch": "Quadruple touches", "flick_45": "45° flicks",
    "flick_90": "90° flicks", "musty_wall": "Wall Mustys", "musty_ceiling": "Ceiling Mustys",
    "kuxir": "Kuxir pinches", "doomsee": "Doomsee dishes", "turtle": "Turtle dribbles",
    "shuffle": "Ceiling shuffles", "ceiling_musty_double": "Ceiling Musty doubles",
}


def title(key):
    return TITLES.get(key, key.replace("_", " ").capitalize())


def roadmap(active, finished=False):
    from academy_metrics import METRICS
    if (len(set(ORDER)) != len(ORDER) or set(ORDER[1:]) != METRICS.keys()
            or (finished and active != ORDER[-1])):
        raise ValueError("Incomplete Academy suite")
    lessons = []
    for category, keys in COURSES.items():
        for key in keys:
            metric, units = (("Distance from stop to target", GROUND.units) if key == "driving"
                             else METRICS[key][:2])
            lessons.append(dict(id=key, category=category, name=title(key), metric=metric, units=units))
    return dict(active=active, lessons=lessons, finished=finished,
                completed=list(ORDER[:ORDER.index(active) + int(finished)]))


def curriculum(key):
    if key == "driving":
        return GROUND
    from academy_metrics import METRICS
    metric, units, start = METRICS[key]
    levels = []
    for i, base in enumerate(GROUND.levels):
        radius = 2. if i == 6 else start * (2 / start) ** (i / 6)
        name = ("Foundation", "Variation", "Timing", "Pressure", "Fine control",
                "Consistency", "Two-unit precision")[i]
        levels.append(Standard(name, metric, radius, .8 * radius, 1.,
                               None, 0., base.needed, .975 * radius,
                               max_speed=None, overall=base.overall, direction=base.direction))
    deadline = 5. if key in ("ground", "aerial", "wall", "recovery", "defense", "kickoff") else (
        8. if key == "joint_pass" else 6.)
    return Skill(title(key), units, ("standard", "varied", "pressure"),
                 ("open", "competitive", "full field"), tuple(levels), deadline,
                 starts=("ground", "airborne") if key == "wave_dash" else ())
