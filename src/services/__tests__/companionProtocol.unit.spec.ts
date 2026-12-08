import { normalizeEpicPlayerId } from "../companionProtocol";

describe("normalizeEpicPlayerId", () => {
  const id = "0123456789abcdef0123456789abcdef";

  it.each([id, "  " + id.toUpperCase() + " ", "Epic|" + id.toUpperCase() + "|0"])(
    "normalizes the primary Epic account %s",
    value => expect(normalizeEpicPlayerId(value)).toBe("Epic|" + id + "|0")
  );

  it.each([null, "", "Player Name", id.slice(1), id + "a", id.slice(1) + "z", "Epic|" + id,
    "Steam|" + id + "|0", id + "|0", "Epic|" + id + "|1", "Epic|" + id + "|00"])(
    "rejects invalid or guest account %s",
    value => expect(normalizeEpicPlayerId(value)).toBeUndefined()
  );
});
