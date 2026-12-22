"""Local control learner with separate approval and latest-candidate exports."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
import subprocess
import sys
from time import monotonic, perf_counter, time_ns

import numpy as np
import psutil
import torch

import lan_models
import neural_competition
import neural_competitive
import neural_field
import neural_field_play
import neural_ladder
import neural_curriculum
from neural_choices import Choices
import neural_drills
import neural_finishing
import neural_joint
import neural_league
import neural_match_lessons
import neural_native
import neural_outcomes
import neural_retention
import neural_sequences
import neural_stability
import neural_transfer
from neural_quality import button_counts
from neural_replay_quality import metrics as replay_quality_metrics
from neural_data import ReplayData
from neural_evaluation import DRILLS, LEGACY_GAMES, MODES, approved_checkpoint, mode_champions
from neural_examples import Examples
from neural_features import EVENTS, PLAY, PLAYERS, TRAITS, VERSION
from neural_live import driver_path
from neural_library import Library
from neural_model import Agent, load_tensors, save_tensors
import neural_health
from neural_play import frozen_teacher
from neural_practice import Practice, metrics
from neural_ppo import CudaGradients, agreement, calibrate, intent_accuracy, learn, warm_start
from neural_rollouts import Rollouts, arrays, worker_limit
from neural_skill_repair import Repairs
from neural_search import PATHS
from neural_team_gpu import STEPS as TEAM_HORIZON, TeamPractice, metrics as team_metrics
from neural_trials import SKILLS
from policy import HOME, save_snapshot
from run import exclusive
from scenes import load_scenes
from neural_data import _scenes, _snapshot
from neural_pro_replay import KINDS, SOURCES, extract, ready, remember


TRAINING_REVISION = 28
GAMEPLAY_TRACE = .986
MECHANICS_REVISION = 13
# Existing drivers already completed the initial mechanics calibration.
CALIBRATION_REVISION = 2


def mechanics_revision(counts):
    """Archive obsolete drill evidence without changing weights or lifetime training stats."""
    old = counts.get("mechanics_revision", 7)
    if old >= MECHANICS_REVISION:
        return
    core = {*SKILLS, *(s + "_won" for s in SKILLS)}
    for key in tuple(counts):
        if key in core or key.startswith(("drill_", "practice_", "cycle_", "level_", "joint_", "verified_",
                                         "transfer_")):
            counts[f"legacy{old}_" + key] = counts.pop(key)
    counts["mechanics_revision"] = MECHANICS_REVISION
    counts["mechanics_start"] = counts["generation"] + 1


def report_file(path):
    try:
        if path.stat().st_size < 1_000_000:
            record = json.loads(path.read_bytes())
            if isinstance(record, dict):
                return record
    except (OSError, ValueError):
        pass
    return {}


def export_champion(root):
    """No candidate, partial test or generation number alone authorizes driving."""
    path = root / "champion.pt"
    record = load_tensors(path)
    gen = record["generation"]
    if type(gen) is not int or gen < 1:
        raise ValueError("Invalid champion")
    receipt = report_file(root / "champions" / f"{gen}.json")
    checks = receipt.get("checks", [])
    if (receipt.get("generation") != gen or receipt.get("passed") is not True
            or receipt.get("championSha256") != sha256(path.read_bytes()).hexdigest()
            or receipt.get("total") != len(LEGACY_GAMES) or receipt.get("completed") != len(LEGACY_GAMES)
            or receipt.get("skillTotal") != len(DRILLS) or receipt.get("skillTrials") != len(DRILLS)
            or not isinstance(checks, list) or len(checks) != len(MODES)
            or any(not isinstance(c, dict) or c.get("accepted") is not True for c in checks)
            or tuple(c.get("size") for c in checks) != MODES):
        return None
    archived = load_tensors(root / "champions" / f"{gen}.pt")
    state = record["agent"]
    if (archived.get("generation") != gen or archived["agent"].keys() != state.keys()
            or any(not torch.equal(t, archived["agent"][key]) for key, t in state.items())):
        raise ValueError("Champion does not match the tested archive")
    Agent().load_state_dict(state, strict=True)
    export_driver(root / "approved.npz", gen, state)
    return gen


def export_driver(destination, gen, state, size=None):
    lan_models.save_export(driver_path(destination), gen,
                           {key: value.detach().cpu().numpy() for key, value in state.items()}, size)


def export_exhibition(root):
    """Publish the latest candidate separately from approved controllers."""
    record = load_tensors(root / "candidate.pt")
    agent = Agent()
    agent.load_state_dict(record["agent"], strict=True)
    export_driver(root / "exhibition.npz", record["generation"], agent.state_dict())
    return record["generation"]


def historical(root, rng):
    """Sample older policies independently of the active evaluation snapshot."""
    try:
        approved = mode_champions(root)
    except (OSError, ValueError):
        approved = {}
    labels, opponents = [], []
    for name, weights in neural_league.snapshots(root, rng, approved):
        try:
            agent = Agent()
            agent.load_state_dict(weights)
            opponents.append(arrays(agent.state_dict()))
            labels.append(name)
        except Exception as error:
            print(f"Skipping unavailable sparring partner ({type(error).__name__}).", flush=True)
    return labels, opponents


class Trainer:
    def __init__(self, home, device, stop, fields=12, horizon=128, workers=1):
        self.home = home
        self.root = home / "neural"
        self.gameplay = (self.root / "gameplay-only").is_file()
        self.retention = self.gameplay and (self.root / "retention").is_file()
        self.layout = {}
        self.device, self.stop, self.horizon = device, stop, horizon
        self.rng = Random()
        self.valid_rng = Random(7418)
        self.counts = Counter()
        self.rate = 0.
        self.timing = None
        self.network = None
        self.practice = None
        self.search_enabled = self.team_enabled = device == "cuda"
        self.team_practice = None
        self.validation = self.champion = self.exported = self.intent = None
        self.buttons = self.panel = self.practice_check = self.examples = None
        self.approved_modes = {}
        self.last_report = 0
        self.data = None
        self.library = None
        self.stamp = self.pro_stamp = None
        self.pro_version = -1
        self.pro_sample = {}
        self.sparring = neural_competition.source(home)
        self.publish("warming")
        self.agent = Agent().to(device)
        self.gradients = CudaGradients(self.agent) if device == "cuda" else None
        self.actor = Agent().eval()
        self.optimizer = torch.optim.Adam(self.agent.parameters(), lr=2e-4, eps=1e-5, fused=device == "cuda")
        self.checkpoint = self.root / "training.pt"
        library_state = None
        saved = None
        if self.checkpoint.exists():
            saved = load_tensors(self.checkpoint)
            library_state = saved.get("library")
            if not torch.equal(self.actor.prior, saved["agent"]["prior"]):
                raise ValueError("Invalid button mask in training checkpoint")
            self.agent.load_state_dict(saved["agent"])
            for group in saved["optimizer"]["param_groups"]:
                group.update(fused=device == "cuda", foreach=None)
            self.optimizer.load_state_dict(saved["optimizer"])
            neural_health.validate(self.agent, self.optimizer)
            self.counts.update(saved["counts"])
            if self.counts["generation"] != saved["generation"]:
                raise ValueError("Invalid neural training checkpoint")
        self.playing = neural_stability.PlayingPolicy(self.agent, saved, self.root)
        self.repairs = Repairs(retention=self.retention)
        self.lessons = neural_match_lessons.MatchLessons(gameplay=self.gameplay, finishing=self.retention,
                                                        routes=self.gameplay)
        if self.gameplay:
            self.field_start = self.counts["generation"]
            base = self.root / "competitive-base.pt"
            if base.exists():
                self.field_start = load_tensors(base)["generation"]
            self.freeze_reference()
        self.set_rate()
        mechanics_revision(self.counts)
        if self.counts["revision"] != TRAINING_REVISION:
            self.counts["revision"] = TRAINING_REVISION
            self.counts["revision_start"] = self.counts["generation"] + 1
        self.examples = Examples(root=self.root, retained_team_passes=True)
        self.choices = Choices()
        self.seeded = False
        self.data = ReplayData(home / "neural-replays.json")
        if library_state or (home / "bot-home.txt").is_file():
            self.library = Library(home, library_state)
        self.context = None
        self.rollouts = Rollouts(fields, workers, device, gameplay=self.gameplay)
        lanes = Counter(lane for group in self.rollouts.lanes for lane in group)
        self.layout = dict(gameplay=self.gameplay, matches=lanes["matches"], situations=lanes["situations"],
                           drills=fields-lanes["matches"]-lanes["situations"])
        self.publish("warming")

    def freeze_reference(self):
        """Keep the original playing policy fixed across restarts and promotions."""
        path = self.root / "competitive-base.pt"
        if self.counts["generation"] and not path.exists():
            candidate = self.playing.candidate(self.agent)
            save_tensors(path, dict(generation=self.counts["generation"], agent=candidate.state_dict()))
            self.field_start = self.counts["generation"]

    def publish_gameplay(self, status):
        c = self.counts
        start = self.field_start
        match = report_file(self.root / "competitive.json") or {}
        if match.get("baseGeneration") != start:
            match = {}
        report = {key: match.get(key) for key in
                  ("baseline", "candidate", "fresh", "history", "contest", "testingGeneration")}
        report.update(version=1, pid=os.getpid(), updated=status["updated"], phase=status["phase"],
                      baseGeneration=start, updates=c["generation"], decisions=c["field_decisions"],
                      refuel={k: c["refuel_" + k] for k in ("attempts", "verified", "big", "used")},
                      levels=[neural_ladder.Ladder(n, counts=c).level for n in MODES],
                      ladder=neural_ladder.report(c, self.sparring is not None),
                      field=dict(start=start, decisions=c["field_decisions"], labels=c["field_labels"],
                                 traceSeconds=2.42, sequences=neural_field_play.report(c)))
        save_snapshot(self.root / "gameplay.json", report)

    def set_rate(self):
        # Loading Adam restores the previous rate along with its moments.
        for group in self.optimizer.param_groups:
            group["lr"] = neural_stability.rate(self.counts["generation"])

    def publish(self, phase):
        c = self.counts
        assessment = report_file(self.root / "assessment.json")
        status = {k: c[k] for k in ("generation", "steps", "episodes", "updates", "imitation", "teacher")}
        status.update(version=1, neuralOnly=True, pid=os.getpid(), updated=time_ns() // 1_000_000,
                      nativeInterceptions=neural_native.available(),
                      trainingRevision=c["revision"], revisionStart=c["revision_start"],
                      network=self.network,
                      sparring=neural_competition.report(c, self.sparring is not None),
                      matchLessons=neural_match_lessons.report(c),
                      pace=neural_match_lessons.pace_report(c),
                      focus=dict(self.layout, replayStarts=c["gameplay_replays"], fallbackStarts=c["gameplay_fallback"]),
                      retention=neural_retention.report(c) if self.retention else None,
                      attackPlay=neural_finishing.report(c) if self.retention else None,
                      positioning={k: c["position_"+k] for k in
                                   ("reads", "redirects", "conceded", "retried", "rescued", "early", "frames", "used")},
                      stability=dict(learningRate=neural_stability.rate(c["generation"]),
                                     matchTemperature=neural_stability.MATCH_TEMPERATURE,
                                     halfLife=neural_stability.HALF_LIFE,
                                     averaged=getattr(getattr(self, "playing", None), "samples", 0),
                                     milestones=getattr(getattr(self, "playing", None), "milestones", ()),
                                     repairs={k: c["repair_" + k] for k in
                                              ("compared", "student", "verified", "frames", "used")},
                                     scenes=[c[f"scene_{n}_starts"] for n in MODES],
                                     padRoutes=[c[f"pad_{n}_guided"] for n in MODES],
                                     padPickups=[c[f"pad_{n}_recovered"] for n in MODES]),
                      memory=dict(format=VERSION, decisions=c["memory_rows"], overThree=c["memory_three"],
                                  overTen=c["memory_ten"], profiles=c["memory_profiles"]),
                      demonstrated=c["demonstrated"], calibrationUpdates=c["calibration_updates"],
                      timing=self.timing, gpuPractice=metrics(c, self.practice),
                      teamSteps=c["team_steps"], gpuTeam=team_metrics(c, self.team_practice),
                      phase=phase, device=self.device, rate=self.rate, validation=self.validation, intent=self.intent,
                      champion=self.champion, champions=self.approved_modes, assessment=assessment or None,
                      drills=neural_drills.report(c),
                      skills=[{"name": s, "attempts": c[s], "successes": c[s + "_won"]} for s in SKILLS],
                      clips=self.data.clips if self.data else 0, heldClips=self.data.held_clips if self.data else 0)
        if self.library:
            status["library"] = self.library.metrics()
            if phase == "paused":
                status["library"]["phase"] = "paused"
        status["quality"] = dict(buttons=self.buttons, outcomes=neural_outcomes.report(c),
                                 replay=replay_quality_metrics(c), league=neural_league.report(c),
                                 demonstrations=self.examples.metrics() if self.examples else None,
                                 joint=neural_joint.report(c), plays=neural_sequences.report(c),
                                 transfer=neural_transfer.report(c), practiceCheck=self.practice_check,
                                 races=Choices.report(c),
                                 proReplay={f"{size}_{kind}": {k: c[f"pro_{size}_{kind}_{k}"]
                                            for k in ("attempts", "stage", "completed")}
                                            | {"starts": len(getattr(self, "scenes", {}).get("pro", {})
                                                             .get(size, {}).get(kind, ()))}
                                            for size in (1, 2, 3) for kind in KINDS},
                                 replayChainSources={
                                     source: {f"{size}_{kind}": {
                                         k: c[f"pro_{size}_{kind}_{source}_{k}"]
                                         for k in ("attempts", "stage", "completed")}
                                         | {"starts": sum(case.scene["source"] == source for case in
                                                  getattr(self, "scenes", {}).get("pro", {})
                                                  .get(size, {}).get(kind, ()))}
                                         for size in (1, 2, 3) for kind in KINDS}
                                     for source in SOURCES},
                                 curriculum=neural_curriculum.report(c),
                                 panel=self.panel)
        save_snapshot(self.root / "status.json", status)
        if self.gameplay and hasattr(self, "field_start"):
            self.publish_gameplay(status)
        self.last_report = monotonic()

    def check(self):
        if self.stop():
            raise InterruptedError("Neural training paused")
        if monotonic() - self.last_report >= 2:
            self.publish("learning" if self.counts["generation"] else "warming")

    def disable_search(self, error):
        # Optional planning must not invalidate PPO progress. Outside a
        # search call, errors in the optimizer still stop the generation.
        self.search_enabled = False
        self.practice = None
        print(f"Extra GPU practice unavailable ({type(error).__name__}). Continuing PPO.", flush=True)

    def disable_team_search(self, error):
        self.team_enabled = False
        self.team_practice = None
        print(f"GPU team practice unavailable ({type(error).__name__}). Continuing RocketSim.", flush=True)

    def save(self):
        gen = self.counts["generation"]
        state = {"generation": gen, "agent": self.playing.candidate(self.agent).state_dict()}
        training = dict(generation=gen, agent=self.agent.state_dict(),
                        optimizer=self.optimizer.state_dict(), counts=dict(self.counts),
                        **self.playing.checkpoint())
        if self.library:
            training["library"] = self.library.state
        save_tensors(self.checkpoint, training)
        self.examples.save()
        if gen % 2500 == 0 or gen == self.counts["revision_start"]:
            # A separate, bounded rotation survives churn in the recent pool.
            save_tensors(self.root / "league" / f"{(gen // 2500) % 6}.pt", state)
            try:
                lan_models.retain(self.root, gen, state["agent"])
            except (OSError, RuntimeError, ValueError, TypeError) as error:
                print(f"LAN milestone deferred ({type(error).__name__}).", flush=True)
        if gen == 2 or gen % 25 == 0:
            save_tensors(self.root / "candidate.pt", state)
            if not (self.root / "exhibition.disabled").exists():
                try:
                    export_driver(self.root / "exhibition.npz", gen, state["agent"])
                except (OSError, RuntimeError, ValueError, TypeError) as error:
                    print(f"Exhibition export deferred ({type(error).__name__}).", flush=True)
            # Twelve rotating sparring partners. Passed champions live separately.
            save_tensors(self.root / "opponents" / f"{(gen // 25) % 12}.pt", state)

    def rehearse(self):
        self.examples.set_form(self.counts)
        self.choices.practice(self.rng, self.counts)
        if self.counts["generation"] % 4 == 1:
            self.choices.compare(self.rng, self.counts)
        initial = self.counts["calibrated"] != CALIBRATION_REVISION
        # Refill a small in-memory sample on resume. The calibration itself
        # happens only once per revision and resumes the same Adam state.
        attempts = 360 if initial else 60
        for _ in range(1 if self.seeded else attempts):
            self.check()
            if self.examples.attempt(self.context[0]):
                self.counts["demonstrated"] += 1
        refill = not self.seeded
        self.seeded = True
        if initial and self.examples.count >= 512:
            steps = calibrate(self.agent, self.optimizer, self.examples, self.device, self.check)
            self.counts.update(calibration_updates=steps, updates=steps)
            self.counts["calibrated"] = CALIBRATION_REVISION
        # Demonstrations use separate starts and never inflate the policy's
        # drill counters. Keep most of the ring for general driving and recovery.
        if refill or self.counts["generation"] % 3 == 1:
            # Seed every available specialist when the scoring rules change.
            # Unverified earlier sequences cannot teach the new objectives.
            empty = refill and not self.examples.specialists
            for _ in range(len(neural_drills.SPECIALISTS) if empty else 12 if refill else 1):
                self.check()
                name = neural_drills.SPECIALISTS[self.counts["proposals"] % len(neural_drills.SPECIALISTS)]
                self.counts["proposals"] += 1
                if any(self.examples.specialist(name) for _ in range(5 if empty else 1)):
                    self.counts["demonstrated"] += 1
                    self.counts["verified_" + name] += 1
        # Additional verified examples, independent of the full specialist rotation.
        if self.counts["generation"] % 3 == 0:
            focus = neural_drills.FOCUS
            name = focus[self.counts["focus_proposals"] % len(focus)]
            self.counts["focus_proposals"] += 1
            if self.examples.specialist(name, team_only=name == "pass_play"):
                self.counts["demonstrated"] += 1
                self.counts["verified_" + name] += 1
        elif self.counts["generation"] % 3 == 2:
            self.examples.prerequisite()
        if self.counts["generation"] % 4 == 0:
            size = 2 + (self.counts["generation"] // 4) % 2
            if self.examples.passing(size):
                self.counts["demonstrated"] += 1
                self.counts[f"joint_{size}_examples"] += 1
        elif self.counts["generation"] % 4 == 2:
            size = 2 + (self.counts["generation"] // 4) % 2
            if self.examples.buildup(size):
                self.counts["demonstrated"] += 1
                self.counts[f"build_{size}_examples"] += 1

    def publish_modes(self):
        try:
            index = mode_champions(self.root)
        except (OSError, ValueError):
            return
        for key, gen in index.items():
            path = self.root / f"approved-{key}.npz"
            if gen == self.approved_modes.get(key) and driver_path(path).exists():
                continue
            try:
                record, _ = approved_checkpoint(self.root, int(key), gen)
                export_driver(path, gen, record["agent"], int(key))
                self.repairs.register(int(key), gen, record["agent"])
            except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
                print(f"Mode {key} export deferred ({type(error).__name__}).", flush=True)
            else:
                self.approved_modes[key] = gen

    def prepare_searches(self):
        """Run on the CUDA owner while workers use the same policy on CPU."""
        if self.team_enabled:
            try:
                if self.team_practice is None and torch.cuda.mem_get_info()[0] >= 2 * 1024**3:
                    self.team_practice = TeamPractice()
                if self.team_practice:
                    self.team_practice.begin(self.agent, self.data)
            except (RuntimeError, MemoryError) as error:
                self.disable_team_search(error)

        if self.search_enabled:
            try:
                if self.practice is None and torch.cuda.mem_get_info()[0] >= 2 * 1024**3:
                    self.practice = Practice(gameplay=self.gameplay)
                if self.practice:
                    team = self.team_practice
                    team_done = team.search.end if team and team.rows is not None else None
                    self.practice.begin(self.agent, self.data, team_done)
            except (RuntimeError, MemoryError) as error:
                self.disable_search(error)
        self.check()

    def generation(self):
        self.check()
        started = perf_counter()
        refreshed = self.data.refresh()
        gen = self.counts["generation"]
        if self.data.clips and not self.counts["warmed"]:
            self.counts["imitation"] += warm_start(self.agent, self.optimizer, self.data, self.rng,
                                                   self.device, self.check)
            self.counts["warmed"] = 1
        if self.context is None or gen % 10 == 0:
            labels, opponents = historical(self.root, self.rng)
            self.context = frozen_teacher() | {"league": labels}, opponents
        if not self.gameplay:
            self.rehearse()
        file = self.home / "replay-scenes.json"
        stamp = file.stat().st_mtime_ns if file.exists() else 0
        if self.stamp != stamp:
            self.scenes = load_scenes(file) | {"pro": getattr(self, "scenes", {}).get("pro", {})}
            self.stamp = stamp
        if gen % 25 == 0 or self.pro_stamp is None:
            replay = _snapshot(self.home / "neural-replays.json", self.pro_stamp)
            if replay:
                self.pro_stamp, data = replay
                # The existing sampler partitions whole games; never use check clips here.
                self.pro_sample = {size: remember(self.pro_sample.get(size, ()), cases)
                                   for size, cases in extract(data["train"], _scenes).items()}
                self.pro_version = -1
        if self.library is not None and self.library.pro_version != self.pro_version:
            self.pro_version = self.library.pro_version
            streamed = self.library.pro_starts()
            self.scenes = self.scenes | {"pro": {
                size: ready(self.pro_sample.get(size, ()), streamed[size]) for size in (1, 2, 3)}}
        elif self.library is None and self.pro_version == -1:
            self.pro_version = 0
            self.scenes = self.scenes | {"pro": {size: ready(rows, ()) for size, rows in self.pro_sample.items()}}
        champion = self.root / "champion.pt"
        if champion.exists() and self.exported != champion.stat().st_mtime_ns:
            revision = champion.stat().st_mtime_ns
            try:
                approved = export_champion(self.root)
            except Exception as error:
                print(f"Champion export deferred ({type(error).__name__}).", flush=True)
                approved = None
            if approved:
                self.champion, self.exported = approved, revision
        self.publish_modes()
        levels = {s: (self.counts[s + "_won"] + 1) / (self.counts[s] + 8) for s in SKILLS}
        levels.update(neural_drills.levels(self.counts))
        levels.update(neural_league.levels(self.counts))
        levels.update(neural_joint.levels(self.counts))
        levels.update(neural_sequences.levels(self.counts))
        levels["curriculum"] = neural_curriculum.plan(self.counts)
        levels["transfer"] = neural_transfer.plan(self.counts)
        levels["retained_team_passes"] = True
        levels["match_focus"] = True
        levels["match_review"] = True
        levels["gameplay"] = self.gameplay
        levels["retention"] = self.retention
        levels["finishing"] = self.retention
        levels["sparring"] = self.sparring
        if self.gameplay:
            levels.update(routes=True, field_play=self.retention, trace_decay=GAMEPLAY_TRACE,
                          ladder={k: v for k, v in self.counts.items() if k.startswith("ladder_")})
        levels["match_temperature"] = neural_stability.MATCH_TEMPERATURE
        self.actor.load_state_dict(self.agent.state_dict())
        tactics, worlds = None, 0
        examples, searches = None, 0
        verified_at = team_start = search_start = start = perf_counter()

        def finish_ground():
            nonlocal examples, searches
            if self.practice:
                try:
                    examples, searches = self.practice.finish()
                except (RuntimeError, MemoryError) as error:
                    self.disable_search(error)

        def prepare():
            nonlocal team_start, search_start, verified_at, tactics, worlds
            if self.library:
                self.library.refresh(self.agent, self.device)
            # Dispatch the field workers before queuing CUDA work. Otherwise
            # their synchronous policy copy can wait behind the whole search.
            team_start = perf_counter()
            self.prepare_searches()
            search_start = perf_counter()
            if self.team_practice:
                try:
                    tactics, worlds = self.team_practice.finish()
                except (RuntimeError, MemoryError) as error:
                    self.disable_team_search(error)
            if self.rollouts.local is None:
                # Both proposal sets use previously collected states. Verify
                # them while all fields advance independently on the workers.
                finish_ground()
                verified_at = perf_counter()
            if self.retention or (not self.gameplay and gen % 6 == 0):
                self.repairs.compare(self.actor, self.rng, self.counts, self.check)
            if not self.gameplay:
                self.lessons.practice(gen, self.actor, self.rng, self.counts, self.check)
            else:
                # Verify routes in parallel with the simulation workers.
                for _ in range(2):
                    self.lessons.refuel.practice(self.actor, self.rng, self.counts, self.check)

        if self.retention:
            previous = {k: self.counts["repair_" + k] for k in ("compared", "verified", "used")}
        rollout, stats = self.rollouts.run(self.actor, self.horizon, levels, self.context, self.scenes,
                                           self.check, prepare=prepare)
        collected = perf_counter()
        finished = self.rollouts.finished_at
        wait_ms = max(0., (verified_at - finished) * 1000)
        if self.rollouts.local is not None:
            finish_ground()
        if self.practice:
            self.practice.remember(rollout, (finished - search_start) * 1000)
        if self.team_practice:
            try:
                self.team_practice.remember(rollout.states)
            except (RuntimeError, MemoryError) as error:
                self.disable_team_search(error)
        if self.team_practice and self.timing and self.rollouts.local is None:
            self.team_practice.adapt((finished - team_start) * 1000,
                                     searches * self.practice.search.ms if self.practice else 0., wait_ms)
        verified_ground = len(examples[0]) if examples is not None else 0
        if tactics is not None:
            examples = tactics if examples is None else tuple(
                np.concatenate(pair) for pair in zip(examples, tactics, strict=True))
        self.check()
        train_start = perf_counter()
        # Complete this small update atomically on a pause. No partial
        # experience batch or half-tested controller can be promoted.
        if not self.gameplay:
            self.choices.observe(rollout)
        self.lessons.paths.extend(self.rollouts.lessons)
        self.lessons.pursuit.paths.extend(self.rollouts.pursuits)
        self.lessons.cover.paths.extend(self.rollouts.cover)
        if self.retention:
            self.lessons.finishing.extend(self.rollouts.finishes)
            stats["attack_verified"] += len(self.rollouts.finishes)
        self.set_rate()
        sample = (neural_health.probe(self.agent, self.actor, rollout, self.device)
                  if self.network is None or (gen + 1) % 100 == 0 else None)
        contacts = None
        if self.retention:
            contacts = neural_field.contact_targets(self.rollouts.contact_log)
            self.counts["field_labels"] += int(np.count_nonzero(contacts >= 0))
        if self.gameplay:
            self.counts["field_decisions"] += len(rollout.actions)
        updates, imitation = learn(self.agent, self.optimizer, rollout, self.data, self.rng,
                                   gen, self.device, lambda: None, practice=examples, gradients=self.gradients,
                                   examples=None if self.gameplay else self.examples,
                                   library=self.library, replay_metrics=self.counts,
                                   choices=None if self.gameplay else self.choices,
                                   repairs=self.repairs if self.retention or not self.gameplay else None,
                                   lessons=self.lessons, actor=self.actor, gameplay=self.gameplay,
                                   contacts=contacts, trace_decay=levels.get("trace_decay", .96))
        if self.retention:
            for key, prior in previous.items():
                self.counts["retention_" + key] += self.counts["repair_" + key] - prior
        neural_health.validate(self.agent, self.optimizer)
        if sample is not None:
            self.network = dict(sample, generation=gen+1, updates=updates,
                                changed=neural_health.changed(self.agent, self.actor))
        if self.library:
            self.library.accept(imitation)
        if updates:
            self.playing.update(self.agent, gen + 1)
        candidate = self.playing.candidate(self.agent)
        self.validation = agreement(candidate, self.data, self.valid_rng, self.device)
        if refreshed or gen % 25 == 0 or self.intent is None:
            self.intent = intent_accuracy(candidate, self.data, self.device)
            self.buttons = button_counts(candidate, self.data, self.device, gen + 1)
            self.panel = report_file(self.root / "quality-panel.json")
            self.practice_check = report_file(self.root / "transfer-panel.json")
        updated = perf_counter()
        neural_drills.adapt(self.counts, stats)
        neural_league.adapt(self.counts, stats)
        neural_joint.adapt(self.counts, stats)
        neural_sequences.adapt(self.counts, stats)
        neural_curriculum.adapt(self.counts, stats)
        self.counts.update(stats)
        # Count actual policy decisions with measured history. A fresh drill
        # or a short kickoff cannot count as a long-context example.
        rows = rollout.states
        self.counts.update(memory_rows=len(rows),
                           memory_three=int(np.count_nonzero(rows[:, PLAY.start + 2 * EVENTS])),
                           memory_ten=int(np.count_nonzero(rows[:, PLAY.start])),
                           memory_profiles=int((rows[:, PLAYERS.start:PLAYERS.stop:TRAITS] > .5).any(1).sum()))
        self.counts.update(paths=searches * PATHS, searches=searches,
                           verified=verified_ground if updates else 0,
                           team_worlds=worlds, team_gpu_steps=worlds * TEAM_HORIZON,
                           team_lessons=len(tactics[0]) if tactics is not None and updates else 0)
        self.counts.update(generation=1, steps=len(rollout.actions), updates=updates, imitation=imitation,
                           teacher=int((rollout.teacher >= 0).any(axis=1).sum()))
        self.save()
        if self.gameplay and gen == 0:
            self.freeze_reference()
        elapsed = perf_counter() - started
        self.rate = round(len(rollout.actions) / max(.001, elapsed), 1)
        self.timing = dict(rolloutMs=round((collected - start) * 1000, 2),
                           updateMs=round((updated - train_start) * 1000, 2),
                           searchWaitMs=round(wait_ms, 2),
                           totalMs=round(elapsed * 1000, 2), workers=len(self.rollouts.groups))
        self.publish("learning")
        if gen % 25 == 0:
            print(f"Neural generation {gen + 1}, {self.device}, {self.counts['steps']} decisions, "
                  f"{self.rate}/s, {self.data.clips} replay clips.", flush=True)


def training_workers(home, device, override=None):
    """Use the saved worker preference unless this run specifies a count."""
    requested = override
    if requested is None:
        try:
            raw = (home / "neural" / "workers.txt").read_text(encoding="utf-8-sig").strip()
            if raw.lower() != "auto":
                requested = int(raw)
                if not 1 <= requested <= 12:
                    raise ValueError
        except FileNotFoundError:
            pass
        except (ValueError, OSError):
            print("Ignoring workers.txt. Use auto or a number from 1 to 12.", flush=True)
            requested = None
    count = worker_limit(device, requested)
    if requested and requested != count:
        print(f"Using {count} of {requested} requested workers with current device and resources.", flush=True)
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true", help="Keep learning and evaluating independently.")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--episodes", type=int, help="Minimum completed episodes for a manual run.")
    parser.add_argument("--workers", type=int, choices=range(1, 13))
    parser.add_argument("--focus", choices=("gameplay", "retention", "balanced"),
                        help="Select the field mix for the next trainer start, then exit.")
    parser.add_argument("--exhibition", choices=("on", "off"),
                        help="Allow the latest neural candidate on LAN (default) or use only approved models.")
    args = parser.parse_args()
    if (HOME / "academy/enabled").is_file():
        parser.error("Legacy training is paused. Use Start Norm Practice to run the Academy.")
    if args.focus:
        if args.exhibition or args.watch or args.episodes is not None:
            parser.error("--focus is a standalone setting")
        flag = HOME / "neural" / "gameplay-only"
        retention = flag.with_name("retention")
        if args.focus in ("gameplay", "retention"):
            flag.parent.mkdir(parents=True, exist_ok=True)
            flag.touch()
        else:
            flag.unlink(missing_ok=True)
        if args.focus == "retention":
            retention.touch()
        else:
            retention.unlink(missing_ok=True)
        print(f"Next training start will use the {args.focus} schedule.")
        return
    if args.episodes is not None and (args.episodes <= 0 or args.watch):
        parser.error("--episodes must be positive and used without --watch")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.exhibition:
        root = HOME / "neural"
        flag = root / "exhibition.disabled"
        if args.exhibition == "on":
            generation = export_exhibition(root)
            flag.unlink(missing_ok=True)
            print(f"Latest Neural Norm enabled for self-play and unapproved modes. Generation {generation}.")
        else:
            root.mkdir(parents=True, exist_ok=True)
            flag.touch()
            print("Only approved Neural Norm controllers can join the next match.")
        return
    if psutil.WINDOWS:
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    parent = os.getppid()

    def stopped():
        return ((HOME / "academy/enabled").is_file() or
                (args.watch and (not psutil.pid_exists(parent) or
                 (HOME / "training.paused").exists() or (HOME / "replays.stop").exists())))

    with exclusive("neural"):
        if stopped():
            return
        if not neural_native.ensure_native():
            print("Using Python interception forecasts. Native build unavailable.", flush=True)
        trainer = Trainer(HOME, device, stopped, workers=training_workers(HOME, device, args.workers))
        initial_episodes = trainer.counts["episodes"]
        # Initial calibration requires a complete snapshot. Subsequent cache
        # rebuilds can run independently while the previous tables stay valid.
        trainer.data.background = args.watch
        evaluator, retry = None, 0
        competitive, next_check = None, 0
        try:
            while not stopped():
                if (args.watch and trainer.gameplay and trainer.sparring and
                        (competitive is None or competitive.poll() is not None) and monotonic() >= next_check):
                    competitive = neural_competitive.start(HOME, os.getpid())
                    next_check = monotonic() + 60
                if args.watch and (evaluator is None or evaluator.poll() is not None) and monotonic() >= retry:
                    evaluator = subprocess.Popen([sys.executable, "-u", str(Path(__file__).with_name("neural_evaluation.py")),
                                                  "--watch", "--parent", str(os.getpid()),
                                                  *([] if device == "cuda" else ["--cpu"])],
                                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    retry = monotonic() + 60
                trainer.generation()
                if not args.watch and (args.episodes is None or
                                       trainer.counts["episodes"] - initial_episodes >= args.episodes):
                    break
            trainer.publish("paused")
        except InterruptedError:
            trainer.publish("paused")
        except Exception:
            trainer.publish("error")
            raise
        finally:
            trainer.data.close()
            if trainer.library:
                trainer.library.close()
            trainer.rollouts.close()
            trainer.examples.save(force=True)
            if competitive and competitive.poll() is None and stopped():
                try:
                    competitive.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    print("Competitive test is saving its progress.", flush=True)
            if evaluator and evaluator.poll() is None and stopped():
                try:
                    evaluator.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    # The evaluator checks the parent PID before its next fixture.
                    print("Assessment still leaving the current test.", flush=True)


if __name__ == "__main__":
    main()
