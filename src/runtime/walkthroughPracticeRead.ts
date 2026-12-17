import type { LearnedGame } from "./walkthroughLearning";
import type { Observation } from "./walkthroughLearningSamples";
import type { Position } from "./walkthroughOutcomes";
import { buildupDistance } from "./walkthroughBuildup";

// One comparable decision per earlier game. Match the approach, pressure,
// boost, role and cover before inspecting outcomes. A past result can sharpen
// the execution cue, never turn an unsafe move into a recommendation.
export function practiceRead(games: LearnedGame[], member: string, size: number) {
  const recent = games.filter(g => g.size === size && g.samples.some(s => s.playerId === member))
    .sort((a, b) => b.at - a.at).slice(0, 40);
  const rows = [] as Observation[][];
  let start = Infinity;
  for (const game of recent) {
    if (game.at + game.duration >= start) continue;
    start = game.at;
    const observed = game.samples.find(s => s.playerId === member)?.observations ?? [];
    rows.push(observed.filter(o => o.state?.length === 11 && o.state.every(Number.isFinite)));
  }
  if (rows.length < 5) return;
  return (now: Position) => {
    const examples: Observation[] = [];
    for (const observations of rows) {
      let best: Observation | undefined, min = 3;
      for (const o of observations) {
        const state = o.state!;
        if (o.role !== now.role || o.scenario !== now.scenario || state[5] !== now.state[5] ||
          (state[10] < 0.33) !== (now.state[10] < 0.33)) continue;
        let diff = buildupDistance(now.buildup, o.buildup);
        for (let i = 0; i < state.length; i++) diff += (state[i] - now.state[i]) ** 2;
        if (diff < min) { min = diff; best = o; }
      }
      if (best) examples.push(best);
      if (examples.length === 10) break;
    }
    const [choice, move, cue] = {
      onBall: ["release", "played the ball ahead", "Take a lighter touch so you can reach the next one."],
      pressure: ["closeDown", "closed down the attacker", "Wait for the ball to leave their car before lunging."],
      support: ["push", "moved forward", "Keep enough room to turn back if the pass is blocked."],
      teammatePush: ["push", "joined the play", "Look behind the challenger before you go forward."],
    }[now.scenario];
    const similar = examples.filter(o => o.choice === choice);
    const losses = similar.filter(o => o.outcome === "negative").length;
    if (similar.length < 5 || losses < 0.7 * similar.length) return;
    return { cue, evidence: `You ${move} in ${similar.length} similar games. ` +
      `The next three seconds went against your team in ${losses} of them.` };
  };
}
