"""Availability notice only. No solver implementation is included."""

def unavailable(*args, **kwargs):
    raise NotImplementedError("J2 count variant withheld from distribution. See docs/THIRD_PARTY.md. Use tools/validate_tables.py for the archived results.")

J2Count = unavailable
