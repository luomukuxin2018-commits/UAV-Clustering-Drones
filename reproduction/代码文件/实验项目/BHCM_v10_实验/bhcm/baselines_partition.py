"""Availability notice only. No solver implementation is included."""

def unavailable(*args, **kwargs):
    raise NotImplementedError("J1-J4 and shared partition routines withheld from distribution. See docs/THIRD_PARTY.md. Use tools/validate_tables.py for the archived results.")

Problem = J1 = J2 = J3 = J4 = reset_work = to_validation = unavailable
METHODS = {key: unavailable for key in ("J1", "J2", "J3", "J4")}
