export const neuralSkills = ["ground", "aerial", "wall", "recovery", "defense", "kickoff"];
export const neuralDrills = [
  "control", "ground_dribble", "pacing", "speed", "boost", "pathing", "positioning",
  "car_control", "air_control", "flick", "wave_dash", "speed_flip", "powerslide", "half_flip",
  "trajectory", "backboard", "air_dribble", "flip_reset", "double_touch", "triple_touch", "quad_touch",
  "direction", "placement", "save", "reaction", "fake", "demo", "avoid_demo",
  "boost_steal", "small_pads", "challenge", "corner_clear", "backboard_clear", "low_boost_save", "fake_challenge",
  "squishy_save", "air_bump", "pass_play", "diagonal_flip", "dodge", "double_jump", "air_roll_shot",
  "power_shot", "reverse_aerial", "flip_shot", "wall_shot", "catch", "doomsee", "hook_shot",
  "fast_aerial", "ceiling_shot", "flick_45", "flick_90", "bounce_dribble", "chip_shoot", "ground_air",
  "redirect", "wall_pinch", "musty_wall", "musty_ceiling", "ceiling_pinch", "ground_pinch", "chain_reset",
  "delayed_flick", "kuxir", "pancake", "shuffle", "horse_dash", "ceiling_musty_double", "hel_jump",
  "turtle", "sonic_flip", "two_wheel_drift", "stall", "pogo", "lix_jump",
];
export const watchSkills = Object.freeze([...neuralSkills, ...neuralDrills, "joint_pass"]);
