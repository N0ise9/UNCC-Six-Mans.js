"""Share short team fields between replay starts, mechanics and recent losses."""
from collections import Counter


SKILLS = ("recovery", "aerial", "wall")


class Schedule:
    """Budget elapsed play, never the number of starts or generated examples.

    Half the learning seats play uninterrupted matches. On the short fields
    aim for 60/30/10, so the whole layout averages 80/15/5. Each field has
    a fixed team size, making a tick here proportional to learner decisions.
    """
    def __init__(self):
        self.mechanics = self.retries = 0.
        self.attack = 0.
        self.ticks = Counter()

    def choose(self, rng, take_retry):
        # Wait for roughly half an episode of demand. Never cut short a play.
        if self.retries >= 52 and take_retry is not None:
            start = take_retry(rng)
            if start is not None:
                return None, start
        if self.mechanics >= 37:
            # Twice as much time recovering as either wall or aerial work.
            skill = min(SKILLS, key=lambda k: (self.ticks[k] / (2 if k == "recovery" else 1),
                                               rng.random()))
            return skill, None
        return None, None

    def focus_attack(self):
        # About half a normal short episode of demand.
        return self.attack >= 80

    def finish(self, ticks, skill, retry, focused=False):
        self.mechanics += (.30 - bool(skill)) * ticks
        # Unavailable rematches become ordinary gameplay. Cap the debt so a
        # long dry spell cannot turn into a string of only defensive starts.
        self.retries = min(105., self.retries + (.10 - retry) * ticks)
        if skill:
            self.ticks[skill] += ticks
        elif not retry:
            # A third of ordinary short play, inside the gameplay share.
            self.attack += (1 / 3 - focused) * ticks


def report(counts):
    def total(key):
        return counts.get("retention_" + key, 0)

    skills = [dict(name=skill, attempts=total(skill + "_attempts"),
                   successes=total(skill + "_successes"), decisions=total(skill + "_decisions"))
              for skill in SKILLS]
    return dict(gameplay=total("gameplay"), mechanics=sum(row["decisions"] for row in skills),
                retries=total("retries"), held=total("held"), attempts=total("attempts"),
                skills=skills, compared=total("compared"), verified=total("verified"), used=total("used"))
