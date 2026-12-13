from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from .config import Settings
from .tools import ToolRegistry


@dataclass
class ParsedReminderRequest:
    title: str
    scheduled_at: datetime
    end_at: datetime
    context: str | None
    source_text: str


@dataclass
class PendingConfirmation:
    title: str
    scheduled_at: datetime
    end_at: datetime
    context: str | None
    source_text: str


class NaturalLanguageInputService:
    def __init__(self, settings: Settings, tools: ToolRegistry) -> None:
        self.settings = settings
        self.tools = tools
        self._timezone = ZoneInfo(settings.timezone)
        self._pending_by_chat: dict[int, PendingConfirmation] = {}

    async def maybe_handle_message(self, chat_id: int, text: str) -> str | None:
        if not self.settings.natural_language_input_enabled:
            return None

        if chat_id in self._pending_by_chat:
            handled = await self._handle_confirmation(chat_id, text)
            if handled is not None:
                return handled
            # Not a yes/no/revision: let the LLM agent answer it normally.
            # The pending item stays so a later "iya" still confirms it.

        if not self._looks_like_schedule_request(text):
            return None

        parsed = self._parse_request(text)
        if not parsed:
            if self._has_time_hint(text.lower()):
                return (
                    "Boleh, tapi waktunya masih ambigu. Kasih format yang lebih jelas ya, "
                    "misalnya `besok jam 15:00`, `besok jam 11-12`, atau `Senin jam 3 sore`."
                )
            return (
                "Siap, mau diingetin kapan? Contoh: `besok jam 15:00`, "
                "`Senin jam 3 sore`, atau `30 menit lagi`."
            )

        self._pending_by_chat[chat_id] = PendingConfirmation(
            title=parsed.title,
            scheduled_at=parsed.scheduled_at,
            end_at=parsed.end_at,
            context=parsed.context,
            source_text=parsed.source_text,
        )
        return (
            f"Oke, aku set: {parsed.title} {self._format_confirmation_time(parsed.scheduled_at, parsed.end_at)}. "
            "Betul ya?"
        )

    async def _handle_confirmation(self, chat_id: int, text: str) -> str | None:
        pending = self._pending_by_chat[chat_id]
        lowered = self._normalize_reply(text)

        if self._is_negative_reply(lowered):
            self._pending_by_chat.pop(chat_id, None)
            return "Oke, nggak jadi aku simpan. Kirim ulang aja dengan waktu yang lebih jelas kalau mau."

        if self._is_positive_reply(lowered):
            self._pending_by_chat.pop(chat_id, None)
            description = self._build_calendar_description(pending)
            result = await self.tools.calendar_create_event(
                summary=pending.title,
                start_iso=pending.scheduled_at.isoformat(),
                end_iso=pending.end_at.isoformat(),
                description=description,
                reminder_minutes=10,
            )
            if result.get("error"):
                return f"Gagal nyimpen ke Google Calendar: {result['error']}"
            return (
                f"Siap, udah aku simpan: {pending.title} {self._format_confirmation_time(pending.scheduled_at, pending.end_at)}."
            )

        reparsed = self._parse_request(text) if self._looks_like_schedule_request(text) else None
        if reparsed is None:
            reparsed = self._parse_revision(text, pending)
        if reparsed:
            self._pending_by_chat[chat_id] = PendingConfirmation(
                title=reparsed.title,
                scheduled_at=reparsed.scheduled_at,
                end_at=reparsed.end_at,
                context=reparsed.context,
                source_text=reparsed.source_text,
            )
            return (
                f"Oke, aku revisi: {reparsed.title} {self._format_confirmation_time(reparsed.scheduled_at, reparsed.end_at)}. "
                "Betul ya?"
            )

        return None

    def _parse_revision(self, text: str, pending: PendingConfirmation) -> ParsedReminderRequest | None:
        """Handle short revisions like 'jam 4 aja' or 'besok jam 9' while a confirmation is pending."""
        lowered = text.lower().strip()
        if len(lowered.split()) > 6:
            return None
        now = datetime.now(self._timezone)
        day_result = self._extract_day(lowered, now)
        time_result = self._extract_time_range(lowered)
        if not time_result and not day_result:
            return None
        base_day = day_result[0] if day_result else pending.scheduled_at
        if time_result:
            start_min, end_min = time_result[0], time_result[1]
        else:
            start_min = pending.scheduled_at.hour * 60 + pending.scheduled_at.minute
            duration = int((pending.end_at - pending.scheduled_at).total_seconds() // 60)
            end_min = start_min + duration
        scheduled_at, end_at = self._combine(base_day, start_min, end_min)
        if scheduled_at <= now:
            return None
        return ParsedReminderRequest(
            title=pending.title,
            scheduled_at=scheduled_at,
            end_at=end_at,
            context=pending.context,
            source_text=text.strip(),
        )

    def _combine(self, day: datetime, start_min: int, end_min: int) -> tuple[datetime, datetime]:
        day_start = day.astimezone(self._timezone).replace(hour=0, minute=0, second=0, microsecond=0)
        scheduled_at = day_start + timedelta(minutes=start_min)
        end_at = day_start + timedelta(minutes=end_min)
        if end_at <= scheduled_at:
            end_at += timedelta(days=1)
        return scheduled_at, end_at

    def _parse_request(self, text: str) -> ParsedReminderRequest | None:
        raw = text.strip()
        if not raw or not self._looks_like_schedule_request(raw):
            return None

        lowered = raw.lower()
        now = datetime.now(self._timezone)

        relative = re.search(
            r"\b(?:dalam\s+|in\s+)?(?P<amount>\d{1,3})\s*(?P<unit>menit|mnt|jam|minutes?|mins?|hours?)\s*(?:lagi|from now)?\b",
            lowered,
        )
        if relative and (
            "lagi" in relative.group(0)
            or "from now" in relative.group(0)
            or relative.group(0).startswith(("dalam", "in "))
        ):
            amount = int(relative.group("amount"))
            unit = relative.group("unit")
            delta = timedelta(hours=amount) if unit.startswith(("jam", "hour")) else timedelta(minutes=amount)
            scheduled_at = (now + delta).replace(second=0, microsecond=0)
            end_at = scheduled_at + timedelta(minutes=self.settings.calendar_default_event_duration_minutes)
            title, context = self._extract_title_and_context(
                raw, lowered, relative.end(), relative.start(), relative.end()
            )
            if not title:
                return None
            return ParsedReminderRequest(title, scheduled_at, end_at, context, raw)

        day_result = self._extract_day(lowered, now)
        time_result = self._extract_time_range(lowered)
        if not time_result:
            return None
        if not day_result:
            # Only a time ("ingetin aku jam 8 malam ..."): today if still ahead, else tomorrow.
            start_min = time_result[0]
            candidate_day = now
            if now.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(minutes=start_min) <= now:
                candidate_day = now + timedelta(days=1)
            day_result = (candidate_day, "", 0)

        scheduled_date, day_phrase, day_end = day_result
        start_min, end_min, time_phrase, time_start, time_end = time_result
        scheduled_at, end_at = self._combine(scheduled_date, start_min, end_min)

        if scheduled_at <= now:
            return None

        title, context = self._extract_title_and_context(raw, lowered, day_end, time_start, time_end)
        if not title:
            return None

        return ParsedReminderRequest(
            title=title,
            scheduled_at=scheduled_at,
            end_at=end_at,
            context=context,
            source_text=raw,
        )

    _IMPERATIVE_TRIGGERS = (
        r"ingetin\s+(?:aku|gue|gw|saya|aq|ak)",
        r"ingatkan\s+(?:aku|gue|gw|saya|aq|ak)",
        r"remind\s+me",
        r"jadwalin",
        r"jadwalkan",
        r"pasang\s+reminder",
        r"set\s+reminder",
        r"buat(?:in)?\s+reminder",
        r"bikin(?:in)?\s+reminder",
        r"buat(?:in)?\s+event",
        r"bikin(?:in)?\s+event",
        r"(?:tambahin|masukin|masukkan|tambahkan)\s+ke\s+(?:kalender|calendar)",
        r"calendar-in",
        r"kalenderin",
    )
    _QUESTION_STARTS = (
        "apa", "apakah", "gimana", "bagaimana", "kapan", "kenapa", "bisa", "bisakah",
        "lihat", "liat", "cek", "cariin", "cari", "ada", "kamu bisa", "can you", "how", "what", "do i",
    )

    @classmethod
    def _looks_like_schedule_request(cls, text: str) -> bool:
        lowered = text.lower().strip()
        if not any(re.search(pattern, lowered) for pattern in cls._IMPERATIVE_TRIGGERS):
            return False
        # Questions about schedules or about reminders in general go to the LLM agent.
        if lowered.endswith("?") or lowered.startswith(cls._QUESTION_STARTS):
            return False
        return True

    @staticmethod
    def _has_time_hint(text: str) -> bool:
        return bool(
            re.search(r"\b(jam|pukul|at)\s*\d|\d{1,2}[:.]\d{2}|\d\s*(am|pm|pagi|siang|sore|malam)\b", text)
        )

    def _extract_day(self, text: str, now: datetime) -> tuple[datetime, str, int] | None:
        patterns = [
            ("lusa", 2),
            ("besok", 1),
            ("tomorrow", 1),
            ("hari ini", 0),
            ("today", 0),
            ("malam ini", 0),
            ("tonight", 0),
        ]
        for phrase, day_offset in patterns:
            match = re.search(rf"\b{re.escape(phrase)}\b", text)
            if match:
                base = now + timedelta(days=day_offset)
                return base, phrase, match.end()

        weekday_map = {
            "senin": 0,
            "selasa": 1,
            "rabu": 2,
            "kamis": 3,
            "jumat": 4,
            "jum'at": 4,
            "sabtu": 5,
            "minggu": 6,
            "monday": 0,
            "tuesday": 1,
            "wednesday": 2,
            "thursday": 3,
            "friday": 4,
            "saturday": 5,
            "sunday": 6,
        }
        for phrase, weekday in weekday_map.items():
            match = re.search(rf"\b{re.escape(phrase)}\b", text)
            if not match:
                continue
            days_ahead = (weekday - now.weekday()) % 7
            if days_ahead == 0:
                days_ahead = 7
            return now + timedelta(days=days_ahead), phrase, match.end()

        date_match = re.search(
            r"\b(?P<day>\d{1,2})(?:[/-](?P<month>\d{1,2})(?:[/-](?P<year>\d{2,4}))?| (?P<month_name>januari|februari|maret|april|mei|juni|juli|agustus|september|oktober|november|desember))\b",
            text,
        )
        if not date_match:
            return None

        day = int(date_match.group("day"))
        month_name = date_match.group("month_name")
        if month_name:
            month_lookup = {
                "januari": 1,
                "februari": 2,
                "maret": 3,
                "april": 4,
                "mei": 5,
                "juni": 6,
                "juli": 7,
                "agustus": 8,
                "september": 9,
                "oktober": 10,
                "november": 11,
                "desember": 12,
            }
            month = month_lookup[month_name]
        else:
            month = int(date_match.group("month"))
        year_group = date_match.group("year")
        year = now.year
        if year_group:
            year = int(year_group)
            if year < 100:
                year += 2000
        try:
            scheduled = now.replace(year=year, month=month, day=day)
        except ValueError:
            return None
        if scheduled.date() < now.date() and not year_group:
            try:
                scheduled = scheduled.replace(year=year + 1)
            except ValueError:
                return None
        return scheduled, date_match.group(0), date_match.end()

    @staticmethod
    def _daypart_hint(text: str, skip_start: int, skip_end: int) -> str | None:
        """A daypart word elsewhere in the sentence, e.g. 'besok pagi jam 6' or 'malam ini jam 9'."""
        for match in re.finditer(r"\b(pagi|siang|sore|malam|tonight)\b", text):
            if skip_start <= match.start() < skip_end:
                continue
            return "malam" if match.group(1) == "tonight" else match.group(1)
        return None

    def _extract_time_range(self, text: str) -> tuple[int, int, str, int, int] | None:
        """Return (start_minutes, end_minutes, phrase, span_start, span_end).

        Minutes are counted from midnight of the chosen day and may exceed 24h
        ("jam 12 malam" is 24*60, i.e. 00:00 the next day).
        """
        period = r"(?:pagi|siang|sore|malam|am|pm)"
        range_pattern = (
            r"\b(?:(?:jam|pukul|at)\s*)?"
            r"(?P<start_hour>\d{1,2})(?:[:.](?P<start_minute>\d{2}))?"
            rf"\s*(?P<start_period>{period})?"
            r"\s*(?:-|–|—|sampai|sampe|s/d|sd|to|until)\s*"
            r"(?:(?:jam|pukul)\s*)?"
            r"(?P<end_hour>\d{1,2})(?:[:.](?P<end_minute>\d{2}))?"
            rf"\s*(?P<end_period>{period})?\b"
        )
        match = re.search(range_pattern, text)
        # "to" is also the English title connector ("at 3pm to read paper"): only
        # accept a range when the end really looks like a time.
        if match and (
            re.search(r"\bto\b", match.group(0))
            and not (match.group("end_minute") or match.group("end_period"))
        ):
            match = None
        if match:
            start_period = match.group("start_period")
            end_period = match.group("end_period")
            hint = self._daypart_hint(text, match.start(), match.end())
            start = self._to_minutes(
                match.group("start_hour"), match.group("start_minute"), start_period or end_period, hint
            )
            end = self._to_minutes(
                match.group("end_hour"), match.group("end_minute"), end_period or start_period, hint
            )
            if start is None or end is None:
                return None
            if end <= start and end < 12 * 60:
                end += 12 * 60
            return start, end, match.group(0).strip(), match.start(), match.end()

        single = self._extract_single_time(text)
        if not single:
            return None
        start, phrase, span_start, span_end = single
        end = start + self.settings.calendar_default_event_duration_minutes
        return start, end, phrase, span_start, span_end

    def _extract_single_time(self, text: str) -> tuple[int, str, int, int] | None:
        period = r"(?P<period>pagi|siang|sore|malam|am|pm)"
        patterns = [
            rf"\b(?:jam|pukul|at)\s*(?P<hour>\d{{1,2}})(?:[:.](?P<minute>\d{{2}}))?\s*{period}?\b",
            rf"\b(?P<hour>\d{{1,2}})[:.](?P<minute>\d{{2}})\s*{period}?\b",
            rf"\b(?P<hour>\d{{1,2}})\s*{period}\b",
        ]
        for pattern in patterns:
            match = re.search(pattern, text)
            if not match:
                continue
            hint = self._daypart_hint(text, match.start(), match.end())
            minutes = self._to_minutes(match.group("hour"), match.group("minute"), match.group("period"), hint)
            if minutes is None:
                return None
            return minutes, match.group(0).strip(), match.start(), match.end()
        return None

    @staticmethod
    def _to_minutes(
        hour_text: str,
        minute_text: str | None,
        period: str | None,
        hint: str | None = None,
    ) -> int | None:
        hour = int(hour_text)
        minute = int(minute_text or "0")
        if minute > 59 or hour > 24:
            return None
        active = period or hint
        if active and hour <= 12:
            if active in {"pagi", "am"}:
                hour = 0 if hour == 12 else hour
            elif active == "siang":
                if 1 <= hour <= 10:
                    hour += 12
            elif active in {"sore", "pm"}:
                if 1 <= hour <= 11:
                    hour += 12
            elif active == "malam":
                if 5 <= hour <= 11:
                    hour += 12
                elif hour == 12:
                    hour = 24  # "jam 12 malam" = midnight, start of the next day
                # 1-4 malam stays early morning ("jam 2 malam" = 02:00)
        elif not active and len(hour_text) == 1 and 1 <= hour <= 6:
            # "jam 3" with no daypart almost always means 15:00 in daily chat.
            hour += 12
        if hour == 24 and not (period == "malam" or hint == "malam"):
            return None
        return hour * 60 + minute

    def _extract_title_and_context(
        self,
        raw_text: str,
        lowered_text: str,
        day_end: int,
        time_start: int,
        time_end: int,
    ) -> tuple[str, str | None]:
        after_time = raw_text[time_end:].strip(" ,.-")
        after_time_lower = lowered_text[time_end:].strip(" ,.-")
        connector_match = re.search(r"\b(buat|untuk|to)\b", after_time_lower)
        if connector_match:
            content = after_time[connector_match.end():].strip(" ,.-")
        else:
            content = after_time

        content = re.sub(r"\b(ya|yah|dong|pls|please|tolong)\b$", "", content, flags=re.IGNORECASE).strip(" ,.-")
        if not content:
            content = raw_text
            content = re.sub(
                (
                    r"^(ingetin aku|ingatkan aku|remind me|jadwalin|schedule|buat reminder|"
                    r"buat event|bikin event|tambahin ke kalender|tambahin ke calendar|"
                    r"masukin ke kalender|masukin ke calendar|masukkan ke kalender|masukkan ke calendar)\s*"
                ),
                "",
                content,
                flags=re.IGNORECASE,
            )
            content = re.sub(
                r"\b(hari ini|besok|lusa|malam ini|senin|selasa|rabu|kamis|jumat|jum'at|sabtu|minggu|today)\b",
                "",
                content,
                flags=re.IGNORECASE,
            )
            content = re.sub(
                r"\b(?:jam|pukul)?\s*\d{1,2}(?:[:.]\d{2})?\s*(?:pagi|siang|sore|malam)?\s*(?:-|–|—|sampai|sampe|s/d|sd|to)\s*\d{1,2}(?:[:.]\d{2})?\s*(?:pagi|siang|sore|malam)?\b",
                "",
                content,
                flags=re.IGNORECASE,
            )
            content = re.sub(
                r"\b(?:jam|pukul)\s*\d{1,2}(?:[:.]\d{2})?\s*(?:pagi|siang|sore|malam)?\b",
                "",
                content,
                flags=re.IGNORECASE,
            )
            content = re.sub(
                r"\b\d{1,2}[:.]\d{2}\s*(?:pagi|siang|sore|malam)?\b",
                "",
                content,
                flags=re.IGNORECASE,
            )
            content = re.sub(
                r"\b\d{1,2}\s*(?:pagi|siang|sore|malam)\b",
                "",
                content,
                flags=re.IGNORECASE,
            )
            content = re.sub(r"^(buat|untuk|to)\s+", "", content.strip(), flags=re.IGNORECASE)
            content = content.strip(" ,.-")

        parts = [part.strip() for part in re.split(r"\s+-\s+|,\s*", content) if part.strip()]
        title = parts[0] if parts else ""
        context = ", ".join(parts[1:]) if len(parts) > 1 else None

        if not title:
            return "", None

        normalized_title = title[:1].upper() + title[1:]
        if context:
            context = context[:1].upper() + context[1:]
        return normalized_title, context

    @staticmethod
    def _normalize_reply(text: str) -> str:
        lowered = text.lower().strip()
        lowered = re.sub(r"[!?.,~]+", " ", lowered)
        return re.sub(r"\s+", " ", lowered).strip()

    _POSITIVE_WORDS = {
        "iya", "iyaa", "iyap", "ya", "yaa", "y", "yes", "yup", "yep", "betul", "bener", "benar",
        "ok", "oke", "okay", "okey", "sip", "siap", "gas", "lanjut", "boleh", "mantap", "setuju",
    }
    _NEGATIVE_WORDS = {
        "nggak", "ngga", "enggak", "ga", "gak", "tidak", "bukan", "jangan", "cancel", "batal", "no", "nope",
    }

    @classmethod
    def _is_positive_reply(cls, text: str) -> bool:
        words = text.split()
        if not words or len(words) > 4:
            return False
        if any(word in cls._NEGATIVE_WORDS for word in words):
            return False
        return words[0] in cls._POSITIVE_WORDS

    @classmethod
    def _is_negative_reply(cls, text: str) -> bool:
        words = text.split()
        if not words:
            return False
        if re.search(r"\b(ga|gak|nggak|ngga|enggak|tidak|jangan)\s+(jadi|usah)\b|\bbatal|\bcancel", text):
            return True
        return len(words) <= 3 and words[0] in cls._NEGATIVE_WORDS

    def _format_confirmation_time(self, start_at: datetime, end_at: datetime) -> str:
        now = datetime.now(self._timezone).date()
        target_date = start_at.date()
        if target_date == now:
            day_label = "hari ini"
        elif target_date == now + timedelta(days=1):
            day_label = "besok"
        elif target_date == now + timedelta(days=2):
            day_label = "lusa"
        else:
            day_label = start_at.strftime("%A %d %b").lower()
        return f"{day_label} jam {start_at.strftime('%H:%M')}-{end_at.strftime('%H:%M')}"

    @staticmethod
    def _build_calendar_description(pending: PendingConfirmation) -> str:
        lines = [f"Source chat: {pending.source_text}"]
        if pending.context:
            lines.append(f"Konteks: {pending.context}")
        lines.append(
            "Waktu: "
            f"{pending.scheduled_at.strftime('%Y-%m-%d %H:%M')} - "
            f"{pending.end_at.strftime('%Y-%m-%d %H:%M')}"
        )
        lines.append(f"Target: {pending.title}")
        return "\n".join(lines)
