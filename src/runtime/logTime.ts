import { DateTime } from "luxon";

export function easternLogTime(date = new Date()): DateTime {
  return DateTime.fromJSDate(date, { zone: "America/New_York" }).setLocale("en-US");
}

export function logTimestamp(date?: Date): string {
  return easternLogTime(date).toFormat("yyyy-MM-dd HH:mm:ss ZZZZ");
}
