import assert from "node:assert/strict";
import test from "node:test";
import { summarizeContext } from "../cloudflare/public/companion-assets/analytics-series-context.mjs";

test("linked-player spacing and rotation use the observed seconds for each measure", () => {
  const games = [
    { players:[{slot:2,context:{teammateSpacingSeconds:10,averageTeammateDistanceM:0,
      opponentDistanceSeconds:90,averageNearestOpponentM:12,rotationSeconds:10,lastBackSeconds:0,furthestForwardSeconds:5}}] },
    { players:[{slot:2,context:{teammateSpacingSeconds:90,averageTeammateDistanceM:20,
      opponentDistanceSeconds:0,averageNearestOpponentM:null,rotationSeconds:90,lastBackSeconds:80,furthestForwardSeconds:10}}] },
    { players:[{slot:4,context:{teammateSpacingSeconds:60,averageTeammateDistanceM:100}}] },
    { players:[{slot:2,scoreboard:{Goals:1}}] },
  ];
  assert.deepEqual(summarizeContext(games,2),{
    ball:{meters:null,seconds:0}, teammateBall:{meters:null,seconds:0}, opponentBall:{meters:null,seconds:0},
    teammates:{meters:18,seconds:100}, opponent:{meters:12,seconds:90}, rotationSeconds:100, deepest:80, forward:15,
  });
  assert.deepEqual(summarizeContext(games.slice(0,1),2).teammates,{meters:0,seconds:10});
  assert.deepEqual(summarizeContext(games,1).opponent,{meters:null,seconds:0});
});
