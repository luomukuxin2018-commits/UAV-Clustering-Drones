"""Availability notice only. No solver implementation is included."""

def unavailable(*args, **kwargs):
    raise NotImplementedError("Greedy ReCom withheld from distribution. See docs/THIRD_PARTY.md. Use tools/validate_tables.py for the archived results.")

GreedyReCom = greedy_recom = unavailable
# Recorded experimental settings for imports of the batch readers.
G_DEFAULT = {"num_trees": 2, "max_attempts": 250}
