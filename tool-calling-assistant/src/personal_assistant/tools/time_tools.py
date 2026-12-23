"""Date, time, day, and timezone tools using SlimStack's @tool decorator."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from slimstack import Tool, tool


def _resolve_now(timezone: str = "local") -> datetime:
    """Return the current timezone-aware datetime for 'local' or an IANA timezone."""
    tz_name = timezone.strip() if timezone else "local"
    if tz_name.lower() == "local":
        return datetime.now().astimezone()
    try:
        return datetime.now(ZoneInfo(tz_name))
    except ZoneInfoNotFoundError as exc:
        raise ValueError(
            f"Unknown timezone {timezone!r}. Use 'local' or a valid IANA name (e.g., 'UTC', 'Asia/Kolkata')."
        ) from exc


def _format_utc_offset(now: datetime) -> str:
    """Format a datetime's UTC offset as UTC±HH:MM."""
    offset = now.utcoffset()
    if offset is None:
        return "UTC+00:00"
    total_seconds = int(offset.total_seconds())
    sign = "+" if total_seconds >= 0 else "-"
    hours, remainder = divmod(abs(total_seconds), 3600)
    minutes = remainder // 60
    return f"UTC{sign}{hours:02d}:{minutes:02d}"


@tool
def get_current_time(timezone: str = "local") -> str:
    """Get the current time in 24-hour HH:MM:SS format.

    Args:
        timezone: 'local' or an IANA timezone name (e.g., 'UTC', 'Asia/Kolkata', 'America/New_York').
    """
    now = _resolve_now(timezone)
    return f"{now.strftime('%H:%M:%S')} {now.tzname() or _format_utc_offset(now)}"


@tool
def get_current_date(timezone: str = "local") -> str:
    """Get the current date in YYYY-MM-DD format.

    Args:
        timezone: 'local' or an IANA timezone name (e.g., 'UTC', 'Asia/Kolkata', 'America/New_York').
    """
    return _resolve_now(timezone).strftime("%Y-%m-%d")


@tool
def get_current_datetime(timezone: str = "local") -> str:
    """Get the current date, time, weekday, and timezone offset.

    Args:
        timezone: 'local' or an IANA timezone name (e.g., 'UTC', 'Asia/Kolkata', 'America/New_York').
    """
    now = _resolve_now(timezone)
    return f"{now.strftime('%Y-%m-%d %H:%M:%S')} ({now.strftime('%A')}, {_format_utc_offset(now)})"


@tool
def get_current_day(timezone: str = "local") -> str:
    """Get the current day of the week (e.g., 'Monday').

    Args:
        timezone: 'local' or an IANA timezone name (e.g., 'UTC', 'Asia/Kolkata', 'America/New_York').
    """
    return _resolve_now(timezone).strftime("%A")


@tool
def get_timezone_info(timezone: str = "local") -> str:
    """Get the timezone abbreviation and UTC offset.

    Args:
        timezone: 'local' or an IANA timezone name (e.g., 'UTC', 'Asia/Kolkata', 'America/New_York').
    """
    now = _resolve_now(timezone)
    tz_label = now.tzname() or str(now.tzinfo or "local")
    return f"{tz_label} ({_format_utc_offset(now)})"


TIME_TOOLS: list[Tool] = [
    get_current_time,
    get_current_date,
    get_current_datetime,
    get_current_day,
    get_timezone_info,
]
