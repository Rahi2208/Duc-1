"""Resolve calendar language against an explicit session clock."""
from datetime import datetime, timedelta, timezone
import re
from zoneinfo import ZoneInfo

from .formatters import Clarify

HOURS = "satu dua tiga empat lima enam tujuh delapan sembilan sepuluh sebelas".split() + ["dua belas"]
DAYS = "senin selasa rabu kamis jumat sabtu minggu monday tuesday wednesday thursday friday saturday sunday".split()
NUMBERS = {"satu": 1, "se": 1, "one": 1, "an": 1, "dua": 2, "two": 2, "tiga": 3, "three": 3}
NUMBER = r"(?:\d+|" + "|".join(NUMBERS) + ")"
MONTHS = ("januari februari maret april mei juni juli agustus september oktober november desember "
          "january february march april may june july august september october november december").split()
MONTH = "(?:" + "|".join(MONTHS) + ")"
WRITTEN_DATE = re.compile(rf"\b(?:tanggal |on )?(?:(\d{{1,2}}) ({MONTH})|({MONTH}) (\d{{1,2}})),? (\d{{4}})\b", re.I)
DATE = re.compile(r"\b(\d{4}-\d\d-\d\d|hari ini|today|besok|tomorrow|lusa|day after tomorrow|"
                  r"(?:next )?(?:" + "|".join(DAYS) + r")(?: depan)?)\b", re.I)
CLOCK = re.compile(r"\b(?:(?:jam|pukul|at)\s+(\d{1,2})(?:[.:](\d\d))?|(\d{1,2})[:.](\d\d)|"
                   r"(\d{1,2})(?=\s*(?:am|pm|pagi|malam|siang|sore)\b))"
                   r"(?:\s*(am|pm|pagi|malam|siang|sore))?\b", re.I)


def duration(match):
    num, unit = match.groups()
    count = int(num) if num.isdigit() else NUMBERS[num.lower()]
    if not 0 < count <= 10000:
        raise Clarify("Berapa lama?")
    return count * (60 if unit.lower().startswith(("jam", "hour")) else 1)


def clock(match):
    h, m, other, minute, bare, period = match.groups()
    hour = int(h or other or bare)
    minute = int(m or minute or 0)
    if period:
        if not 1 <= hour <= 12:
            raise Clarify("Jam berapa tepatnya?")
        hour = hour % 12 + (12 if period.lower() in ("siang", "sore", "malam", "pm") else 0)
    elif 1 <= hour <= 12 and not (m or minute or match[4] or (h or other).startswith("0")):
        raise Clarify("Maksudnya pagi atau sore? Bisa pakai format 24 jam.")
    if hour > 23 or minute > 59:
        raise Clarify("Jam berapa tepatnya?")
    return hour, minute


def resolve_day(value, today):
    value = value.lower()
    if value[0].isdigit():
        return datetime.strptime(value, "%Y-%m-%d").date()
    if value in ("hari ini", "today"):
        return today
    if value in ("besok", "tomorrow", "lusa", "day after tomorrow"):
        return today + timedelta(days=2 if value in ("lusa", "day after tomorrow") else 1)
    name = value.removeprefix("next ").removesuffix(" depan")
    return today + timedelta(days=(DAYS.index(name) % 7 - today.weekday()) % 7 or 7)


def written_date(match):
    day, month, other_month, other_day, year = match.groups()
    number = MONTHS.index((month or other_month).lower()) % 12 + 1
    return datetime(int(year), number, int(day or other_day)).date().isoformat()


def extract_options(text, mode, item):
    text = re.sub(r"\b(?:jam|pukul|at)\s+(satu|dua belas|dua|tiga|empat|lima|enam|tujuh|delapan|sembilan|sepuluh|sebelas)\b",
                  lambda m: "jam " + str(HOURS.index(m[1].lower()) + 1), text, flags=re.I)
    if mode == "agenda":
        alert = re.search(rf"\b(?:ingatkan|remind me)\s+({NUMBER})\s*(menit|minutes?|jam|hours?)\s+(?:sebelum(?:nya)?|before)\b", text, re.I)
        if alert:
            item["reminder_minutes_before"] = duration(alert)
            text = text[:alert.start()] + text[alert.end():]
    repeat = re.search(r"\b(?:repeat )?(?:tiap|setiap|every)\s+(hari|day|minggu|week|bulan|month)"
                       r"(?:\s+(?:selama|for)\s+(seminggu|one week|a week|7 hari))?\b", text, re.I)
    if repeat:
        unit = repeat[1].lower()
        item["recurrence"] = {"frequency": {"hari":"daily", "day":"daily", "minggu":"weekly",
                                             "week":"weekly", "bulan":"monthly", "month":"monthly"}[unit]}
        if repeat[2]:
            if item["recurrence"]["frequency"] != "daily":
                raise Clarify("Berapa kali pengulangannya?")
            item["recurrence"]["count"] = 7
        text = text[:repeat.start()] + text[repeat.end():]
    if re.search(r"\b(?:repeat|every|tiap|setiap|selama \d+ (hari|minggu)|for \d+ days)\b", text, re.I):
        raise Clarify("Sebutkan pola pengulangan yang lebih jelas.")
    length = re.search(rf"\b(?:selama|for)\s+({NUMBER})\s*(jam|hours?|menit|minutes?)\b", text, re.I)
    if length:
        item["duration_minutes"] = duration(length)
        text = text[:length.start()] + text[length.end():]
    return text


def event(text, mode, now):
    item = {}
    text = WRITTEN_DATE.sub(written_date, text)
    zone = re.search(r"\b(WIB|WITA|WIT|UTC|GMT)\b", text, re.I)
    if zone:
        named = {"WIB": "Asia/Jakarta", "WITA": "Asia/Makassar", "WIT": "Asia/Jayapura", "UTC": "UTC", "GMT": "GMT"}
        now = now.astimezone(ZoneInfo(named[zone[1].upper()]))
        text = text[:zone.start()] + text[zone.end():]
    text = extract_options(text, mode, item)
    offset = re.search(rf"\b(?:in|dalam)\s+({NUMBER})\s*(jam|hours?|menit|minutes?)\b", text, re.I)
    days = list(DATE.finditer(text))
    times = list(CLOCK.finditer(text))
    if len(days) > 1 or len(times) > 2 or (offset and (days or times)):
        raise Clarify("Tanggal dan jam mana yang dimaksud?")
    if offset:
        start = (now.astimezone(timezone.utc) + timedelta(minutes=duration(offset))).astimezone(now.tzinfo)
        text = text[:offset.start()] + text[offset.end():]
    else:
        if not days:
            raise Clarify("Tanggal berapa?")
        day = resolve_day(days[0][0], now.date())
        start = datetime.combine(day, datetime.min.time(), tzinfo=now.tzinfo)
        if times:
            hour, minute = clock(times[0])
            start = start.replace(hour=hour, minute=minute)
            if len(times) == 2:
                if mode != "agenda" or not re.fullmatch(r"\s*(?:sampai|hingga|to|-)\s*", text[times[0].end():times[1].start()], re.I):
                    raise Clarify("Jam mana yang dimaksud?")
                hour, minute = clock(times[1])
                minutes = (hour-start.hour)*60 + minute-start.minute
                if minutes <= 0 or item.get("duration_minutes", minutes) != minutes:
                    raise Clarify("Cek lagi waktu selesai dan durasi.")
                item["duration_minutes"] = minutes
                text = text[:times[0].start()] + text[times[1].end():]
        elif mode == "reminder" or "duration_minutes" in item or re.search(r"\b(pagi|siang|malam|sore|morning|afternoon|evening|jam|pukul)\b", text, re.I):
            raise Clarify("Jam berapa tepatnya?")
        text = DATE.sub("", CLOCK.sub("", text))
        if times:
            text = re.sub(r"\b(morning|afternoon|evening|pagi|sore|malam|siang)\b", "", text, flags=re.I)
    if re.search(r"\b(?:pukul|jam|selama|minutes?|hours?|WIB|WITA|WIT|UTC|GMT)\b", text, re.I):
        raise Clarify("Sebutkan waktu dalam format 24 jam dan zona waktu.")
    item["date"] = start.date().isoformat()
    all_day = re.search(r"\b(sepanjang hari|seharian|all day)\b", text, re.I)
    if times or offset:
        if all_day or not now.tzinfo or start.fold or start.replace(fold=1).utcoffset() != start.utcoffset():
            raise Clarify("Periksa zona waktu dan jam setempat.")
        item["timezone"] = str(now.tzinfo)
        item["time" if mode == "reminder" else "start_time"] = start.strftime("%H:%M")
        if "duration_minutes" in item:
            if mode == "reminder":
                raise Clarify("Apakah ini agenda atau pengingat?")
            end = (start.astimezone(timezone.utc) + timedelta(minutes=item["duration_minutes"])).astimezone(now.tzinfo)
            item["end_time"] = end.strftime("%H:%M")
            if end.date() != start.date():
                item["end_date"] = end.date().isoformat()
    elif all_day:
        item["all_day"] = True
        text = text.replace(all_day[0], "")
    return describe(item, text, mode)


def describe(item, text, mode):
    text = re.sub(r"\s+", " ", text).strip(" ,.!?")
    text = re.sub(r"^(?:buat|untuk|to)\s+", "", text, flags=re.I)
    parts = re.split(r",\s*|\s+(?=bahas\b)", text, maxsplit=1, flags=re.I)
    if len(parts) == 2:
        item["description"] = parts[1]
    title = parts[0].strip()
    if mode == "agenda":
        for field, pattern in [("location", r"\s+(?:di|at)\s+(.+)$"), ("participants", r"\s+(?:sama|dengan|with)\s+(.+)$")]:
            match = re.search(pattern, title, re.I)
            if match:
                item[field] = match[1].strip()
                title = title[:match.start()]
    if not title or title.lower() in ("to", "buat", "untuk") or re.search(r"\b(atau|or|mungkin|maybe|sekitar)\b", text, re.I):
        raise Clarify("Sebutkan judul dan waktu yang pasti.")
    item["title"] = title
    return item


def schedule(text, mode, now):
    chunks = re.split(r"\s*(?:;|\bdan\b|\band\b)\s*(?=(?:besok|lusa|tomorrow|create agenda|buat agenda|\d{4}-))", text, flags=re.I)
    return [event(re.sub(r"^(create agenda|buat agenda)[, ]+", "", chunk, flags=re.I), mode, now)
            for chunk in chunks]
