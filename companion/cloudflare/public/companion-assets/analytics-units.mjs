const decimal = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 });
const smallDecimal = new Intl.NumberFormat("en-US", { maximumSignificantDigits: 2 });
const display = value => value !== 0 && Math.abs(value) < 0.1 ? smallDecimal.format(value) : decimal.format(value);

// Field coordinates, heights and spacing from Rocket League are centimeters.
export function formatDistance(centimeters) {
  if (!Number.isFinite(centimeters)) return "—";
  const magnitude = Math.abs(centimeters);
  if (magnitude > 100000) return display(centimeters / 100000) + " km";
  if (magnitude >= 100 || magnitude === 0) return display(centimeters / 100) + " m";
  if (magnitude >= 1) return display(centimeters) + " cm";
  return display(centimeters * 10) + " mm";
}

// The live exporter reports the car and post-hit ball scalar speeds in km/h.
// Replay velocity vectors use cm/s and must be converted before calling this.
export function formatSpeedKmh(kilometersPerHour) {
  if (!Number.isFinite(kilometersPerHour) || kilometersPerHour < 0) return "—";
  return display(kilometersPerHour) + " km/h";
}

export function formatDuration(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return "—";
  if (seconds > 0 && seconds < 1) return display(seconds * 1000) + " ms";
  let value = seconds, unit = "second";
  if (seconds >= 172800) { value = seconds / 86400; unit = "day"; }
  else if (seconds >= 3600) { value = seconds / 3600; unit = "hour"; }
  else if (seconds >= 60) { value = seconds / 60; unit = "minute"; }
  const text = display(value);
  return text + " " + unit + (text === "1" ? "" : "s");
}
