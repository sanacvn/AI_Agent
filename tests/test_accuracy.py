"""Accuracy checks for Maddy's rule-based parts and calendar tool.

Run as tests:      python -m pytest tests/
Run as scorecard:  python tests/test_accuracy.py

No API keys are needed: "now" is frozen at Sunday 2026-12-13 10:00 Asia/Jakarta
and Google Calendar is replaced with a fake that records the event body.
"""
from __future__ import annotations

import ast
import asyncio
import json
import sys
import types
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# sentence-transformers pulls in torch and downloads a model; not needed here.
if "sentence_transformers" not in sys.modules:
    _st = types.ModuleType("sentence_transformers")
    _st.SentenceTransformer = object
    sys.modules["sentence_transformers"] = _st

import pytest  # noqa: E402

from src.agent import nl_input  # noqa: E402
from src.agent.nagging import DynamicNaggingService  # noqa: E402

TZ = ZoneInfo("Asia/Jakarta")
NOW = datetime(2026, 12, 13, 10, 0, tzinfo=TZ)


class FrozenDateTime(datetime):
    @classmethod
    def now(cls, tz=None):
        return NOW.astimezone(tz) if tz else NOW.replace(tzinfo=None)


nl_input.datetime = FrozenDateTime


class FakeSettings:
    timezone = "Asia/Jakarta"
    natural_language_input_enabled = True
    calendar_default_event_duration_minutes = 30
    google_calendar_id = "test@example.com"
    google_service_account_file = None
    google_docs_document_id = None


def d(day, hour, minute=0, month=12, year=2026):
    return datetime(year, month, day, hour, minute, tzinfo=TZ)


# ---------------------------------------------------------------- NL parser
# (message, expected start, expected end, word expected in title) or None = must not schedule
NL_CASES = [
    ("Ingetin aku besok jam 3 sore buat baca jurnal RAG ya", d(14, 15), d(14, 15, 30), "jurnal"),
    ("Bikin event meeting skripsi besok jam 11-12", d(14, 11), d(14, 12), "meeting skripsi"),
    ("Tambahin ke kalender besok jam 11 sampai 12 untuk call client", d(14, 11), d(14, 12), "call client"),
    ("ingetin aku lusa jam 07:30 buat lari pagi", d(15, 7, 30), d(15, 8), "lari pagi"),
    ("ingetin aku hari ini jam 8 malam buat review materi", d(13, 20), d(13, 20, 30), "review materi"),
    ("ingetin aku senin jam 9 pagi buat kirim laporan", d(14, 9), d(14, 9, 30), "kirim laporan"),
    ("ingetin aku hari minggu jam 9 buat gereja", d(20, 9), d(20, 9, 30), "gereja"),
    ("ingetin aku tanggal 20 desember jam 10 buat bayar kos", d(20, 10), d(20, 10, 30), "bayar kos"),
    ("ingetin aku 20/12 jam 14:00 buat bimbingan", d(20, 14), d(20, 14, 30), "bimbingan"),
    ("ingetin aku besok jam 12 siang buat makan siang bareng tim", d(14, 12), d(14, 12, 30), "makan siang"),
    ("ingetin aku besok jam 1 siang buat kuliah", d(14, 13), d(14, 13, 30), "kuliah"),
    ("ingetin aku besok jam 12 malam buat submit tugas", d(15, 0), d(15, 0, 30), "submit tugas"),
    ("jadwalin besok jam 2-4 sore buat ngoding", d(14, 14), d(14, 16), "ngoding"),
    ("jadwalin besok jam 9-11 buat belajar spark", d(14, 9), d(14, 11), "belajar spark"),
    ("ingetin aku besok pukul 19.30 buat call mama", d(14, 19, 30), d(14, 20), "call mama"),
    ("ingetin aku malam ini jam 9 buat minum obat", d(13, 21), d(13, 21, 30), "minum obat"),
    ("ingetin aku besok pagi jam 6 buat olahraga", d(14, 6), d(14, 6, 30), "olahraga"),
    ("ingetin aku jumat jam 4 sore buat meeting", d(18, 16), d(18, 16, 30), "meeting"),
    ("remind me tomorrow at 3pm to read paper", d(14, 15), d(14, 15, 30), "read paper"),
    ("ingetin aku 30 menit lagi buat angkat jemuran", d(13, 10, 30), d(13, 11), "angkat jemuran"),
    ("ingetin aku besok buat bayar listrik", None, None, None),
    ("ingetin aku hari ini jam 7 pagi buat sarapan", None, None, None),
    ("ingetin aku besok jam 3 buat ke dokter", d(14, 15), d(14, 15, 30), "dokter"),
    ("ingetin aku besok jam 10 malam - 11 malam buat nonton", d(14, 22), d(14, 23), "nonton"),
    ("ingetin aku 2 januari jam 9 buat perpanjang sim", d(2, 9, month=1, year=2027), d(2, 9, 30, month=1, year=2027), "sim"),
    # The user's reported bug: an event at 10:00-11:00.
    ("tambahin ke kalender besok jam 10.00-11.00 buat rapat divisi", d(14, 10), d(14, 11), "rapat divisi"),
    ("jadwalin rabu jam 10:00-11:00 untuk konsultasi dosen", d(16, 10), d(16, 11), "konsultasi dosen"),
    ("ingetin aku 2 jam lagi buat cek oven", d(13, 12), d(13, 12, 30), "cek oven"),
    ("ingetin aku jam 8 malam buat telepon nenek", d(13, 20), d(13, 20, 30), "telepon nenek"),
    ("ingetin gue kamis jam 13:00 buat presentasi", d(17, 13), d(17, 13, 30), "presentasi"),
]


def _nl_service():
    return nl_input.NaturalLanguageInputService(FakeSettings(), None)


def nl_case_ok(text, start, end, title_word):
    parsed = _nl_service()._parse_request(text)
    if start is None:
        return parsed is None
    return (
        parsed is not None
        and parsed.scheduled_at == start
        and parsed.end_at == end
        and title_word in parsed.title.lower()
    )


# ---------------------------------------------------------------- routing
# True = the scheduler should take the message, False = it must reach the LLM agent.
ROUTING_CASES = [
    ("apa schedule aku besok?", False),
    ("lihat schedule minggu ini dong", False),
    ("kamu bisa remind aku nggak sih?", False),
    ("gimana cara ingetin diri sendiri biar konsisten belajar?", False),
    ("cari catatan aku soal self attention", False),
    ("ada event apa aja hari jumat?", False),
    ("ingetin aku besok jam 3 sore buat baca jurnal", True),
    ("jadwalin besok jam 9-11 buat belajar spark", True),
    ("tambahin ke kalender besok jam 10-11 buat rapat", True),
    ("remind me tomorrow at 3pm to read paper", True),
]


def routing_case_ok(text, should_intercept):
    reply = asyncio.run(_nl_service().maybe_handle_message(1, text))
    return (reply is not None) == should_intercept


# ---------------------------------------------------------------- confirmation
CONFIRM_CASES = [
    ("iya", "yes"), ("Iya!", "yes"), ("oke sip", "yes"), ("ya betul", "yes"), ("yup", "yes"),
    ("gas", "yes"), ("nggak jadi", "no"), ("ga usah", "no"), ("batal deh", "no"),
    ("eh btw catatan aku soal attention apa ya?", "pass"),
]


class FakeCalendarTools:
    def __init__(self):
        self.created = []

    async def calendar_create_event(self, **kwargs):
        self.created.append(kwargs)
        return {"id": "evt"}


def confirm_case_ok(reply_text, expected):
    async def run():
        tools = FakeCalendarTools()
        service = nl_input.NaturalLanguageInputService(FakeSettings(), tools)
        await service.maybe_handle_message(1, "ingetin aku besok jam 3 sore buat baca jurnal")
        answer = await service.maybe_handle_message(1, reply_text)
        if expected == "yes":
            return bool(tools.created)
        if expected == "no":
            return not tools.created and 1 not in service._pending_by_chat
        return answer is None and not tools.created  # forwarded to the LLM

    return asyncio.run(run())


# ---------------------------------------------------------------- nagging replies
NAG_CASES = [
    ("udah selesai kok", {"done"}),
    ("belum kelar", {"snooze", "work_now", None}),
    ("belum selesai, nanti aja", {"snooze"}),
    ("nggak beres-beres nih", {"snooze", "work_now", None}),
    ("ingetin lagi 30 menit", {"snooze"}),
    ("kerjain sekarang", {"work_now"}),
    ("oke aku kerjain", {"work_now"}),
    ("ya", {"work_now"}),
    ("gas", {"work_now"}),
    ("sip, mulai sekarang", {"work_now"}),
    ("jangan 30 menit, sekarang aja", {"work_now"}),
    ("done", {"done"}),
    ("lagi otw, nanti 1 jam lagi ya", {"snooze"}),
    ("aku kerjain jam 3 nanti (lebih dari 30 menit)", {"snooze"}),
]


def nag_case_ok(text, allowed):
    return DynamicNaggingService._classify_reply(text) in allowed


# ---------------------------------------------------------------- reply formatting (bot.py)
def _bot_functions():
    source = (ROOT / "bot.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    wanted = {"_build_task_output", "_format_task_section", "_extract_reply", "_extract_text", "_primary_paragraph"}
    namespace = {"datetime": datetime, "ZoneInfo": ZoneInfo, "ToolRegistry": object}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    exec(compile(ast.Module(nodes, []), "bot.py", "exec"), namespace)
    # Which post-processing does handle_message apply to the LLM output?
    handler = next(n for n in tree.body if isinstance(n, ast.AsyncFunctionDef) and n.name == "handle_message")
    namespace["_truncates"] = "_primary_paragraph(" in ast.unparse(handler)
    return namespace


class _Registry:
    class settings:  # noqa: N801
        timezone = "Asia/Jakarta"


def _live_context():
    today = datetime.now(TZ).strftime("%Y-%m-%d")
    return today, (
        "User message: halo\n"
        f"Current time: {today}T10:00:00+07:00\n"
        "Today's task candidates:\n"
        "- None from task providers\n"
        f"- Rapat tim — {today} 13:00\n"
        "- None from Google Docs\n"
        "Long-term task candidates and reminders:\n"
        "- None from task providers\n"
        "- None from calendar\n"
        "[x] Beli buku\n"
        "[ ] Bab 3 thesis\n"
    )


def format_checks():
    ns = _bot_functions()
    _, live = _live_context()
    output = ns["_build_task_output"](_Registry, live)
    return {
        "jawaban LLM tidak dipotong ke paragraf pertama": not ns["_truncates"],
        "placeholder 'None from …' tidak tampil ke user": "None from" not in output,
        "task yang sudah [x] tidak tampil sebagai tugas": "Beli buku" not in output,
        "task terbuka dan event hari ini tetap tampil": "Bab 3 thesis" in output and "Rapat tim" in output,
    }


# ---------------------------------------------------------------- calendar timezone (user-reported bug)
# What Gemini may send for "besok jam 10-11". All must end up 10:00-11:00 WIB.
LLM_TIME_VARIANTS = [
    ("2026-12-14T10:00:00Z", "2026-12-14T11:00:00Z"),
    ("2026-12-14T10:00:00+00:00", "2026-12-14T11:00:00+00:00"),
    ("2026-12-14T10:00:00", "2026-12-14T11:00:00"),
    ("2026-12-14T10:00:00+07:00", "2026-12-14T11:00:00+07:00"),
]


class _FakeInsert:
    def __init__(self, sink, body):
        self.sink, self.body = sink, body

    def execute(self):
        self.sink.append(self.body)
        return {"id": "evt", "start": self.body["start"], "end": self.body["end"]}


class _FakeEvents:
    def __init__(self, sink):
        self.sink = sink

    def insert(self, calendarId, body):  # noqa: N803
        return _FakeInsert(self.sink, body)


class _FakeService:
    def __init__(self, sink):
        self.sink = sink

    def events(self):
        return _FakeEvents(self.sink)


def calendar_variant_ok(start_iso, end_iso):
    import agent as agent_module
    from src.agent.tools import ToolRegistry

    sink: list = []
    original = ToolRegistry._calendar_service
    ToolRegistry._calendar_service = lambda self: _FakeService(sink)
    try:
        settings = FakeSettings()
        tools = {t.name: t for t in agent_module._build_google_tools(settings)}
        asyncio.run(
            tools["calendar_create_event"].ainvoke(
                {"summary": "Rapat", "start_iso": start_iso, "end_iso": end_iso}
            )
        )
    finally:
        ToolRegistry._calendar_service = original
    if not sink:
        return False
    start = datetime.fromisoformat(sink[0]["start"]["dateTime"]).astimezone(TZ)
    end = datetime.fromisoformat(sink[0]["end"]["dateTime"]).astimezone(TZ)
    return start == d(14, 10) and end == d(14, 11)


# ---------------------------------------------------------------- pytest entry points
@pytest.mark.parametrize("text,start,end,title_word", NL_CASES)
def test_nl_parser(text, start, end, title_word):
    assert nl_case_ok(text, start, end, title_word)


@pytest.mark.parametrize("text,should_intercept", ROUTING_CASES)
def test_routing(text, should_intercept):
    assert routing_case_ok(text, should_intercept)


@pytest.mark.parametrize("reply_text,expected", CONFIRM_CASES)
def test_confirmation(reply_text, expected):
    assert confirm_case_ok(reply_text, expected)


@pytest.mark.parametrize("text,allowed", NAG_CASES)
def test_nagging_reply(text, allowed):
    assert nag_case_ok(text, allowed)


@pytest.mark.parametrize("name", list(format_checks().keys()))
def test_reply_format(name):
    assert format_checks()[name]


@pytest.mark.parametrize("start_iso,end_iso", LLM_TIME_VARIANTS)
def test_calendar_time_from_llm(start_iso, end_iso):
    assert calendar_variant_ok(start_iso, end_iso)


# ---------------------------------------------------------------- scorecard
def _safe(fn, *args):
    try:
        return bool(fn(*args))
    except Exception:  # noqa: BLE001
        return False


def scorecard() -> dict[str, tuple[int, int]]:
    try:
        fmt = format_checks()
    except Exception:  # noqa: BLE001
        fmt = {}
    return {
        "Parser jadwal (bahasa natural)": (sum(_safe(nl_case_ok, *c) for c in NL_CASES), len(NL_CASES)),
        "Routing pesan ke LLM vs scheduler": (sum(_safe(routing_case_ok, *c) for c in ROUTING_CASES), len(ROUTING_CASES)),
        "Konfirmasi iya/nggak": (sum(_safe(confirm_case_ok, *c) for c in CONFIRM_CASES), len(CONFIRM_CASES)),
        "Klasifikasi balasan nagging": (sum(_safe(nag_case_ok, *c) for c in NAG_CASES), len(NAG_CASES)),
        "Format balasan Telegram": (sum(fmt.values()), 4),
        "Jam event Google Calendar dari LLM": (
            sum(_safe(calendar_variant_ok, *c) for c in LLM_TIME_VARIANTS),
            len(LLM_TIME_VARIANTS),
        ),
    }


if __name__ == "__main__":
    results = scorecard()
    total_ok = sum(ok for ok, _ in results.values())
    total = sum(n for _, n in results.values())
    for name, (ok, n) in results.items():
        print(f"{name:40s} {ok:3d}/{n:<3d} {100 * ok / n:5.1f}%")
    print(f"{'TOTAL':40s} {total_ok:3d}/{total:<3d} {100 * total_ok / total:5.1f}%")
    print(json.dumps({k: list(v) for k, v in results.items()}))
