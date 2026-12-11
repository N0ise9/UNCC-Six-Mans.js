import { recordedBoostChoice, type Sample } from "../walkthroughCoaching";
const sample = (t: number, x: number, y: number, boost?: number): Sample => {
  const car: Sample["car"] = [x, y, 18];
  const ball: Sample["ball"] = [500, 100, 92];
  return { t, car, ball, frame: { t, ball, cars: [{ id: "me", p: car, boost }] } };
};
test("a demo comparison uses measured boost gain only on the observed large-pad route", () => {
  const atPad = sample(1000, 3060, 4050, 100);
  expect(recordedBoostChoice([sample(0, 2850, 3950, 20), atPad], "me")).toContain("boost rose");
  expect(recordedBoostChoice([sample(0, 2850, 3950, 90), atPad], "me")).toBeUndefined();
  expect(recordedBoostChoice([sample(0, 0, 0, 20), sample(1000, 200, 200, 100)], "me")).toBeUndefined();
  expect(recordedBoostChoice([sample(0, 2850, 3950, 20), { ...atPad, frame: { ...atPad.frame, t: 2500 } }], "me"))
    .toBeUndefined();
  expect(recordedBoostChoice([sample(0, 2850, 3950), atPad], "me")).toBeUndefined();
});
