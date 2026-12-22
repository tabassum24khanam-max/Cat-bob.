"""US stock market calendar, New York time. Dates: NYSE Group press release of 23 December 2025. Add 2029 before it starts."""
from datetime import date

HOLIDAYS = {
    '2026-01-01', '2026-01-19', '2026-02-16', '2026-04-03', '2026-05-25', '2026-06-19', '2026-07-03', '2026-09-07', '2026-11-26', '2026-12-25',
    '2027-01-01', '2027-01-18', '2027-02-15', '2027-03-26', '2027-05-31', '2027-06-18', '2027-07-05', '2027-09-06', '2027-11-25', '2027-12-24',
    '2028-01-17', '2028-02-21', '2028-04-14', '2028-05-29', '2028-06-19', '2028-07-04', '2028-09-04', '2028-11-23', '2028-12-25',
}
HALF_DAYS = {'2026-11-27', '2026-12-24', '2027-11-26', '2028-07-03', '2028-11-24'}      # these close at 1:00 pm


def closes_at(day: str):
    """The minute of the day (New York) the market closes, or None when it stays shut all day."""
    if date.fromisoformat(day).weekday() >= 5 or day in HOLIDAYS:
        return None
    return 13 * 60 if day in HALF_DAYS else 16 * 60
