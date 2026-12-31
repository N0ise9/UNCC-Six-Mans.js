"""Replay rehearsal, optional frozen teachers and an independent development set."""
import logging

import torch

from league_contenders import Contenders
from league_imitation import SOURCE_WEIGHT, known_controls
from league_large import Policy
from league_progress_replay import ReplayBenchmark
from league_retention import Retention
from league_stability import Stability
import league_retries
from match_freedom import _parameters


class Learning:
    def __init__(self, home, folder, source, saved=None):
        self.home = home
        if saved is not None and saved.get("version") != 1:
            raise ValueError("Unknown replay learning checkpoint")
        saved = saved or {}
        self.retention = Retention(saved.get("retention"))
        self.stability = Stability(saved.get("stability"))
        self.contenders = Contenders(folder, source)
        self.keys = saved.get("keys", [])
        self.prior_progress = saved.get("priorProgress")
        self.next_check = saved.get("next", 0)
        self.unavailable = saved.get("unavailable", False)
        self.mentored = saved.get("mentored", 0)
        self.retry_examples = None
        self.retry_counts = saved.get("retryCounts", [0, 0, 0])
        self.development = None
        self.teachers = {}

    def state(self):
        # Keep replay labels and pin identities inside the local checkpoint.
        return dict(version=1, retention=self.retention.state(), stability=self.stability.state(),
                    keys=self.keys, next=self.next_check, unavailable=self.unavailable,
                    mentored=self.mentored, retryCounts=list(self.retry_counts),
                    priorProgress=self.prior_progress)

    def report(self, student, examples):
        return dict(version=1, retention=self.retention.report(), contenders=self.contenders.report(),
                    stability=self.stability.report(), scale=student.replay_scale,
                    rate=student.rate(examples), next=self.next_check,
                    unavailable=self.unavailable, mentored=self.mentored, retryCounts=list(self.retry_counts))

    def observe_controls(self, batch, seats, count, replay):
        # Rotate through chunks on long games without keeping every replay
        # tensor or always preferring the opening minute.
        if not count:
            self.retry_examples = None
        elif self.retry_examples is not None:
            index = count//(54_000//seats*seats)
            if (replay+1) % (index+1):
                return
        sample = league_retries.collect(batch, seats)
        if sample is not None:
            self.retry_examples = sample

    def assess(self, student, inverse, trained, excluded):
        if trained >= self.next_check:
            self.next_check = trained+100
            try:
                if len(excluded) != 9:
                    raise ValueError("Permanent benchmarks must be reserved before rate calibration")
                if self.development is None:
                    self.development = ReplayBenchmark(self.home, self.keys, exclude=excluded)
                result = self.development.measure(student, inverse)
                self.stability.observe(trained, result)
                self.keys = self.development.keys
                self.unavailable = False
            except Exception:
                # Never switch panels or apply a stale acceleration on partial data.
                self.unavailable = True
                logging.exception("Skipping adaptive replay check")
        student.replay_scale = min(1., self.stability.scale) if self.unavailable else self.stability.scale

    def consider(self, packet, summary):
        if self.contenders.consider(packet, summary):
            self.teachers.clear()

    @torch.no_grad()
    def _guide(self, mode, data):
        update = self.contenders.report()["best"].get(str(mode))
        if update is None:
            return None
        if update not in self.teachers:
            packet = self.contenders.best(mode)
            if packet["update"] != update:
                raise ValueError("Contender generation changed during rehearsal")
            # Creating a teacher must not change the learner's random draws.
            with torch.random.fork_rng(devices=[]):
                teacher = Policy(memory=packet["design"]["version"] == 3).requires_grad_(False).eval()
            teacher.load_state_dict(packet["design"]["weights"], strict=True)
            self.teachers[update] = teacher.to(data.x.device)
        teacher = self.teachers[update]
        raw, _ = teacher(data.x, data.history)
        axes, _, logits = _parameters(raw, torch.tanh)
        return torch.cat((axes.clamp(-1., 1.), (logits+teacher.prior).sigmoid()), 1)

    def rehearse(self, student, trained, examples, *, world=None):
        retries, self.retry_examples = self.retry_examples, None
        sample = self.retention.sample(student.bias.device, trained)
        if sample is None:
            return
        data, source, mode = sample
        student.check_fit()
        known_controls(data.x)
        mentor = self._guide(mode, data)
        # Replay labels stay primary. A mentor gets a small vote only on
        # observed inputs close to the label and better than the current prediction.
        loss = student.objective(data, mentor, .15, rehearsal=True)
        if retries is not None:
            loss = loss+.40*league_retries.loss(student, retries)
        auxiliary = world.supervision(student) if world is not None else None
        if auxiliary is not None:
            loss = loss+auxiliary
        # The driver learns the controls of matched successes alongside human
        # demonstrations. These forced actions are never passed off as PPO draws.
        lesson = world.lessons.loss(student) if world is not None else None
        if lesson is not None:
            loss = loss+.35*lesson[0]
        sequence = world.sequences.loss(student) if world is not None else None
        if sequence is not None:
            loss = loss+.25*sequence[0]
        student.update(loss, .5*student.rate(examples)*SOURCE_WEIGHT[source])
        if retries is not None:
            counts = (retries[2][:, None] == torch.arange(3, device=retries[2].device)).sum(0)//3
            self.retry_counts = [a+b for a, b in zip(self.retry_counts, counts.tolist(), strict=True)]
        if lesson is not None:
            world.lessons.applied(lesson[1])
        if sequence is not None:
            world.sequences.applied(*sequence[1:])
        if auxiliary is not None:
            world.counts["transfers"] += 1
        self.mentored += int(mentor is not None)
