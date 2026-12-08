import ButtonBuilder from "../ButtonBuilder";

jest.mock("../../utils");

describe("Building Buttons", () => {
  it.each([
    [true, "https://companion.example/download", true],
    [false, "https://companion.example/download", false],
    [true, "http://companion.example/download", false],
    [true, "https://user:password@companion.example/download", false],
    [true, "normcompanion://open", false],
    [true, "https://companion.example/" + "a".repeat(512), false],
  ] as const)("shows a valid optional companion download link", (enabled, url, expected) => {
    jest.replaceProperty(process, "env", { ...process.env, ENVIRONMENT: "dev", NORM_COMPANION_DOWNLOAD_URL: url });
    const row = ButtonBuilder.withCompanionLink(ButtonBuilder.activeMatchButtons(), enabled).toJSON();
    expect(row.components.length).toBe(expected ? 5 : 4);
    if (expected) {
      expect(row.components.at(-1)).toEqual({
        label: "Open or download Norm Companion App", style: 5, type: 2, url,
      });
    }
  });

  it("return queue buttons", () => {
    const result = ButtonBuilder.queueButtons();
    expect(result.toJSON()).toEqual({
      components: [
        expect.objectContaining({ custom_id: "joinQueue", label: "Join", style: 3, type: 2 }),
        expect.objectContaining({ custom_id: "leaveQueue", label: "Leave", style: 4, type: 2 }),
      ],
      type: 1,
    });
  });
  it("return full queue buttons", () => {
    const result = ButtonBuilder.fullQueueButtons();
    expect(result.toJSON()).toEqual({
      components: [
        expect.objectContaining({ custom_id: "chooseTeam", label: "Captains", style: 1, type: 2 }),
        expect.objectContaining({ custom_id: "randomizeTeams", label: "Random", style: 1, type: 2 }),
        expect.objectContaining({ custom_id: "leaveQueue", label: "Leave", style: 4, type: 2 }),
      ],
      type: 1,
    });
  });
  it("return break match buttons", () => {
    const result = ButtonBuilder.breakMatchButtons();
    expect(result.toJSON()).toEqual({
      components: [expect.objectContaining({ custom_id: "breakMatch", label: "DEV: Break Match", style: 4, type: 2 })],
      type: 1,
    });
  });
  it("return active match buttons", () => {
    const result = ButtonBuilder.activeMatchButtons();
    expect(result.toJSON()).toEqual({
      components: [
        expect.objectContaining({ custom_id: "brokenQueue", label: "Broken Queue", style: 4, type: 2 }),
        expect.objectContaining({ custom_id: "reportBlue", style: 2, type: 2 }),
        expect.objectContaining({ custom_id: "reportOrange", style: 2, type: 2 }),
      ],
      type: 1,
    });
  });
});
