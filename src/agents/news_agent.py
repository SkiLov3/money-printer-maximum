from __future__ import annotations

import logging
import os
from datetime import date, datetime, time, timedelta
from typing import Any, cast

import pytz


class NewsAgent:
    """
    Manages news stand-down windows and US market hours.
    Relying on a robust recurring schedule + fixed major dates
    to avoid premium API costs.
    """
    STANDARD_FLAT_DEADLINE_ET = time(16, 8)  # 2m buffer before TopstepX 15:10 CT (16:10 ET) auto-liq

    # Full-day CME Equity Index & Energy holiday closures (evening reopen depends on next day)
    HOLIDAY_FULL_CLOSURES: dict[date, str] = {
        date(2026, 1, 1): "New Year's Day",
        date(2026, 4, 3): "Good Friday",
        date(2026, 12, 25): "Christmas Day",
        date(2027, 1, 1): "New Year's Day",
        date(2027, 3, 26): "Good Friday",
        date(2027, 12, 24): "Christmas Day (Observed)",
        date(2027, 12, 25): "Christmas Day",
    }

    # Early-close holidays: date -> (market_close_et, flat_deadline_et, holiday_name)
    # Aligned to earliest active exchange close (MES Equity Index) and TopstepX 15m pre-close flat rule (+2m buffer)
    HOLIDAY_EARLY_CLOSES: dict[date, tuple[time, time, str]] = {
        date(2026, 1, 19): (time(13, 0), time(12, 43), "Martin Luther King Jr. Day"),
        date(2026, 2, 16): (time(13, 0), time(12, 43), "Presidents' Day"),
        date(2026, 5, 25): (time(13, 0), time(12, 43), "Memorial Day"),
        date(2026, 6, 19): (time(13, 0), time(12, 43), "Juneteenth"),
        date(2026, 7, 3): (time(13, 0), time(12, 43), "Independence Day (Observed)"),
        date(2026, 9, 7): (time(13, 0), time(12, 43), "Labor Day"),
        date(2026, 11, 26): (time(13, 0), time(12, 43), "Thanksgiving Day"),
        date(2026, 11, 27): (time(13, 15), time(12, 58), "Day After Thanksgiving"),
        date(2026, 12, 24): (time(13, 15), time(12, 58), "Christmas Eve"),
        date(2027, 1, 18): (time(13, 0), time(12, 43), "Martin Luther King Jr. Day"),
        date(2027, 2, 15): (time(13, 0), time(12, 43), "Presidents' Day"),
        date(2027, 5, 31): (time(13, 0), time(12, 43), "Memorial Day"),
        date(2027, 6, 18): (time(13, 0), time(12, 43), "Juneteenth (Observed)"),
        date(2027, 7, 5): (time(13, 0), time(12, 43), "Independence Day (Observed)"),
        date(2027, 9, 6): (time(13, 0), time(12, 43), "Labor Day"),
        date(2027, 11, 25): (time(13, 0), time(12, 43), "Thanksgiving Day"),
        date(2027, 11, 26): (time(13, 15), time(12, 58), "Day After Thanksgiving"),
    }

    def __init__(self):
        self.logger = logging.getLogger("NewsAgent")
        self.stand_down_pre = int(os.getenv("NEWS_STAND_DOWN_PRE", "10"))
        self.stand_down_post = int(os.getenv("NEWS_STAND_DOWN_POST", "20"))
        self._logged_standdowns = set()

        # High Impact Recurring Calendar (ET Timezone)
        # Format: (DayOfWeek, Time_ET, EventName)
        # 0=Mon, 1=Tue, 2=Wed, 3=Thu, 4=Fri
        # Only truly weekly events belong here; monthly/FOMC releases live in fixed_events.
        self.weekly_schedule = [
            (3, "08:30", "Initial Jobless Claims"),  # Every Thursday
        ]

        # Major High-Impact Economic Releases (ET timezone)
        self.fixed_events = [
            # 2026 Macro (Major Dates)
            (2026, 1, 9,   "08:30", "US Non-Farm Payrolls (NFP)"),
            (2026, 1, 13,  "08:30", "US CPI Inflation"),
            (2026, 1, 28,  "14:00", "FOMC Rate Decision"),
            (2026, 2, 6,   "08:30", "US Non-Farm Payrolls (NFP)"),
            (2026, 2, 13,  "08:30", "US CPI Inflation"),
            (2026, 3, 6,   "08:30", "US Non-Farm Payrolls (NFP)"),
            (2026, 3, 12,  "08:30", "US CPI Inflation"),
            (2026, 3, 18,  "14:00", "FOMC Rate Decision"),
            (2026, 4, 3,   "08:30", "US Non-Farm Payrolls (NFP)"),
            (2026, 4, 10,  "08:30", "US CPI Inflation"),
            (2026, 5, 1,   "08:30", "US Non-Farm Payrolls (NFP)"),
            (2026, 5, 6,   "14:00", "FOMC Rate Decision"),
            (2026, 5, 12,  "08:30", "US CPI Inflation"),
            (2026, 6, 5,   "08:30", "US Non-Farm Payrolls (NFP)"),
            (2026, 6, 12,  "08:30", "US CPI Inflation"),
            (2026, 6, 17,  "14:00", "FOMC Rate Decision"),
            (2026, 7, 3,   "08:30", "US Non-Farm Payrolls (NFP)"),
            (2026, 7, 14,  "08:30", "US CPI Inflation"),
            (2026, 7, 29,  "14:00", "FOMC Rate Decision"),
            (2026, 8, 7,   "08:30", "US Non-Farm Payrolls (NFP)"),
            (2026, 8, 12,  "08:30", "US CPI Inflation"),
            # September 2026
            (2026, 9, 4,   "08:30", "US Non-Farm Payrolls (NFP)"),
            (2026, 9, 10,  "08:30", "US CPI Inflation"),
            (2026, 9, 16,  "14:00", "FOMC Rate Decision"),
            # October 2026
            (2026, 10, 1,  "10:00", "US ISM Manufacturing PMI"),
            (2026, 10, 2,  "08:30", "US Non-Farm Payrolls (NFP)"),
            (2026, 10, 6,  "10:00", "US JOLTS Job Openings"),
            (2026, 10, 7,  "14:00", "FOMC Meeting Minutes"),
            (2026, 10, 13, "08:30", "US CPI Inflation"),
            (2026, 10, 14, "08:30", "US PPI Inflation"),
            # November 2026
            (2026, 11, 4,  "14:00", "FOMC Rate Decision"),
            (2026, 11, 6,  "08:30", "US Non-Farm Payrolls (NFP)"),
            (2026, 11, 12, "08:30", "US CPI Inflation"),
            (2026, 11, 13, "08:30", "US PPI Inflation"),
            (2026, 11, 25, "14:00", "FOMC Meeting Minutes"),
            # December 2026
            (2026, 12, 4,  "08:30", "US Non-Farm Payrolls (NFP)"),
            (2026, 12, 10, "08:30", "US CPI Inflation"),
            (2026, 12, 11, "08:30", "US PPI Inflation"),
            (2026, 12, 16, "14:00", "FOMC Rate Decision"),
            # 2027 Macro (Major Dates — BLS & Federal Reserve official schedule)
            (2027, 1, 8,   "08:30", "US Non-Farm Payrolls (NFP)"),
            (2027, 1, 13,  "08:30", "US CPI Inflation"),
            (2027, 1, 27,  "14:00", "FOMC Rate Decision"),
            (2027, 2, 5,   "08:30", "US Non-Farm Payrolls (NFP)"),
            (2027, 2, 11,  "08:30", "US CPI Inflation"),
            (2027, 3, 5,   "08:30", "US Non-Farm Payrolls (NFP)"),
            (2027, 3, 10,  "08:30", "US CPI Inflation"),
            (2027, 3, 17,  "14:00", "FOMC Rate Decision"),
            (2027, 4, 2,   "08:30", "US Non-Farm Payrolls (NFP)"),
            (2027, 4, 13,  "08:30", "US CPI Inflation"),
            (2027, 4, 28,  "14:00", "FOMC Rate Decision"),
            (2027, 5, 7,   "08:30", "US Non-Farm Payrolls (NFP)"),
            (2027, 5, 12,  "08:30", "US CPI Inflation"),
            (2027, 6, 4,   "08:30", "US Non-Farm Payrolls (NFP)"),
            (2027, 6, 9,   "14:00", "FOMC Rate Decision"),
            (2027, 6, 10,  "08:30", "US CPI Inflation"),
            (2027, 7, 2,   "08:30", "US Non-Farm Payrolls (NFP)"),
            (2027, 7, 14,  "08:30", "US CPI Inflation"),
            (2027, 7, 28,  "14:00", "FOMC Rate Decision"),
            (2027, 8, 6,   "08:30", "US Non-Farm Payrolls (NFP)"),
            (2027, 8, 11,  "08:30", "US CPI Inflation"),
            (2027, 9, 3,   "08:30", "US Non-Farm Payrolls (NFP)"),
            (2027, 9, 14,  "08:30", "US CPI Inflation"),
            (2027, 9, 15,  "14:00", "FOMC Rate Decision"),
            (2027, 10, 8,  "08:30", "US Non-Farm Payrolls (NFP)"),
            (2027, 10, 14, "08:30", "US CPI Inflation"),
            (2027, 11, 5,  "08:30", "US Non-Farm Payrolls (NFP)"),
            (2027, 11, 10, "08:30", "US CPI Inflation"),
            (2027, 11, 17, "14:00", "FOMC Rate Decision"),
            (2027, 12, 3,  "08:30", "US Non-Farm Payrolls (NFP)"),
            (2027, 12, 10, "08:30", "US CPI Inflation"),
        ]

        self.logger.info("NewsAgent initialized with Local Protection Schedule (Free Tier).")

    @staticmethod
    def _coerce_datetime(dt: Any) -> datetime:
        to_py = getattr(dt, "to_pydatetime", None)
        py_dt = cast(datetime, to_py() if callable(to_py) else dt)
        if py_dt.tzinfo is None:
            py_dt = pytz.utc.localize(py_dt)
        return py_dt

    def is_stand_down(self, dt: datetime) -> bool:
        """Returns True if within a news window."""
        et_tz = pytz.timezone("US/Eastern")
        dt_et = self._coerce_datetime(dt).astimezone(et_tz)

        # 1. Check Fixed Events
        for y, m, d, t_str, name in self.fixed_events:
            event_dt = et_tz.localize(datetime(y, m, d, int(t_str[:2]), int(t_str[3:])))  # noqa: DTZ001
            if self._in_window(dt_et, event_dt):
                self._log_standdown_once(f"{name}:{event_dt.isoformat()}", f"News Stand-Down: {name} at {t_str}")
                return True

        # 2. Check Weekly Recurring
        weekday = dt_et.weekday()
        for s_day, s_time, s_name in self.weekly_schedule:
            if weekday == s_day:
                h, m = map(int, s_time.split(":"))
                event_dt = et_tz.localize(datetime(dt_et.year, dt_et.month, dt_et.day, h, m))
                if self._in_window(dt_et, event_dt):
                    self._log_standdown_once(
                        f"{s_name}:{event_dt.date().isoformat()}:{s_time}",
                        f"Weekly News Stand-Down: {s_name} at {s_time}",
                    )
                    return True
        return False

    def _log_standdown_once(self, key: str, message: str) -> None:
        if key in self._logged_standdowns:
            return
        self._logged_standdowns.add(key)
        self.logger.warning(message)

    def is_news_approaching(self, dt: datetime, lead_minutes=2) -> str | None:
        """Checks if a news event is imminent."""
        et_tz = pytz.timezone("US/Eastern")
        dt_et = self._coerce_datetime(dt).astimezone(et_tz)

        # Fixed
        for y, m, d, t_str, name in self.fixed_events:
            event_dt = et_tz.localize(datetime(y, m, d, int(t_str[:2]), int(t_str[3:])))  # noqa: DTZ001
            if event_dt - timedelta(minutes=lead_minutes) <= dt_et < event_dt:
                return name
        # Weekly
        weekday = dt_et.weekday()
        for s_day, s_time, s_name in self.weekly_schedule:
            if weekday == s_day:
                h, m = map(int, s_time.split(":"))
                event_dt = et_tz.localize(datetime(dt_et.year, dt_et.month, dt_et.day, h, m))
                if event_dt - timedelta(minutes=lead_minutes) <= dt_et < event_dt:
                    return s_name
        return None

    def _in_window(self, current: datetime, event: datetime) -> bool:
        start = event - timedelta(minutes=self.stand_down_pre)
        end = event + timedelta(minutes=self.stand_down_post)
        return start <= current <= end

    @classmethod
    def has_globex_open_at_1800(cls, day: date) -> bool:
        """Returns False on Fri/Sat or the evening before a full CME holiday closure."""
        wd = day.weekday()
        if wd in (4, 5):  # Friday, Saturday
            return False
        return (day + timedelta(days=1)) not in cls.HOLIDAY_FULL_CLOSURES

    @classmethod
    def get_eod_cutoff_label(cls, dt: datetime) -> str:
        """Returns a human-readable EOD flat deadline label for the given ET date."""
        et_tz = pytz.timezone("US/Eastern")
        dt_et = cls._coerce_datetime(dt).astimezone(et_tz)
        d = dt_et.date()
        if d in cls.HOLIDAY_FULL_CLOSURES:
            return f"Holiday Closed ({cls.HOLIDAY_FULL_CLOSURES[d]})"
        if d in cls.HOLIDAY_EARLY_CLOSES:
            _, flat_t, name = cls.HOLIDAY_EARLY_CLOSES[d]
            hour12 = flat_t.hour % 12 or 12
            ampm = "AM" if flat_t.hour < 12 else "PM"
            return f"{hour12}:{flat_t.minute:02d} {ampm} ET ({name})"
        std = cls.STANDARD_FLAT_DEADLINE_ET
        hour12 = std.hour % 12 or 12
        ampm = "AM" if std.hour < 12 else "PM"
        return f"{hour12}:{std.minute:02d} {ampm} ET"

    @classmethod
    def get_holiday_closure_reason(cls, dt: datetime) -> str | None:
        """Returns the holiday name if dt falls inside a holiday closure, post-early-close window, or cancelled evening session."""
        et_tz = pytz.timezone("US/Eastern")
        dt_et = cls._coerce_datetime(dt).astimezone(et_tz)
        d = dt_et.date()
        t = dt_et.time()
        if d in cls.HOLIDAY_FULL_CLOSURES:
            if not (t >= time(18, 0) and cls.has_globex_open_at_1800(d)):
                return cls.HOLIDAY_FULL_CLOSURES[d]
        if d in cls.HOLIDAY_EARLY_CLOSES:
            market_close_et, _, name = cls.HOLIDAY_EARLY_CLOSES[d]
            if t >= market_close_et and not (t >= time(18, 0) and cls.has_globex_open_at_1800(d)):
                return name
        next_day = d + timedelta(days=1)
        if dt_et.weekday() in (0, 1, 2, 3, 6) and t >= time(18, 0) and next_day in cls.HOLIDAY_FULL_CLOSURES:
            return cls.HOLIDAY_FULL_CLOSURES[next_day]
        return None

    def is_market_hours(self, dt: datetime) -> bool:
        """
        ACTIVE TRADING WINDOW: Full Globex Hours (Sun 18:00 ET - Fri 17:00 ET),
        excluding daily maintenance (17:00-18:00 ET), weekends, and CME holidays/early closes.

        The NewsAgent serves as a high-level Exchange Gate. Individual strategies
        manage their own intraday session filters (Asian, NY, Dead Zones).
        """
        et_tz = pytz.timezone("US/Eastern")
        dt_et = self._coerce_datetime(dt).astimezone(et_tz)
        d = dt_et.date()
        weekday = dt_et.weekday()  # 0=Mon, 6=Sun
        time_et = dt_et.time()

        # 1. Weekend Closure (Fri 17:00 ET through Sun 18:00 ET)
        if weekday == 4 and time_et >= time(17, 0):
            return False
        if weekday == 5:
            return False
        if weekday == 6:
            if time_et < time(18, 0):
                return False
            return self.has_globex_open_at_1800(d)

        # 2. Full-day CME holiday closure
        if d in self.HOLIDAY_FULL_CLOSURES:
            return bool(time_et >= time(18, 0) and self.has_globex_open_at_1800(d))

        # 3. Early-close CME holiday window
        if d in self.HOLIDAY_EARLY_CLOSES:
            market_close_et, _, _ = self.HOLIDAY_EARLY_CLOSES[d]
            if time_et >= market_close_et:
                return bool(time_et >= time(18, 0) and self.has_globex_open_at_1800(d))

        # 4. Daily Maintenance Closure (Mon-Thu 17:00-18:00 ET) & pre-holiday cancelled evening session
        if weekday in (0, 1, 2, 3):
            if time(17, 0) <= time_et < time(18, 0):
                return False
            if time_et >= time(18, 0) and not self.has_globex_open_at_1800(d):
                return False

        return True


    def is_near_close(self, dt: datetime, lead_minutes=20) -> bool:
        """
        Check if we are within the Topstep/Globex safety window.
        Standard Topstep auto-liquidation deadline is 15:10 CT (16:10 ET);
        we enforce a 2-minute safety margin at 16:08 ET (4:08 PM ET).
        On CME early-close holidays, flat deadline shifts to 15m before earliest close (+2m buffer).
        """
        et_tz = pytz.timezone("US/Eastern")
        dt_et = self._coerce_datetime(dt).astimezone(et_tz)
        d = dt_et.date()

        # Full-day holiday: locked out until 18:00 ET reopen (if the next day is open)
        if d in self.HOLIDAY_FULL_CLOSURES:
            if dt_et.time() >= time(18, 0) and self.has_globex_open_at_1800(d):
                return False
            return True

        flat_deadline = (
            self.HOLIDAY_EARLY_CLOSES[d][1]
            if d in self.HOLIDAY_EARLY_CLOSES
            else self.STANDARD_FLAT_DEADLINE_ET
        )
        # Use et_tz.localize() for DST safety on spring-forward/fall-back dates.
        ts_limit = et_tz.localize(datetime(d.year, d.month, d.day, flat_deadline.hour, flat_deadline.minute))  # noqa: DTZ001
        ts_reset = et_tz.localize(datetime(d.year, d.month, d.day, 18, 0))  # noqa: DTZ001
        safety_start = ts_limit - timedelta(minutes=lead_minutes)

        if self.has_globex_open_at_1800(d):
            return bool(safety_start <= dt_et < ts_reset)
        return bool(dt_et >= safety_start)
