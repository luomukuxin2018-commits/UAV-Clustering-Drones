"""Read precomputed six-method logs and recompute the official grouped statistics.

This command does not start a solver. It checks compressed log digests,
reads the recorded integer and timing summaries, and reruns the archived
aggregation and paired bootstrap. Use a new output directory.
"""
from pathlib import Path, PureWindowsPath
import argparse
import sys


def adapt_marker(original):
    """Resolve Windows path separators only in memory, without editing archives."""
    def read(path):
        marker = original(path)
        if path.name == "complete.json":
            for record in marker["arms"].values():
                record["path"] = PureWindowsPath(record["path"]).as_posix()
            marker["graph"] = PureWindowsPath(marker["graph"]).as_posix()
        return marker
    return read


def main():
    if not __debug__:
        raise RuntimeError("Run without Python optimization so the archive assertions remain active.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / "reproduction" / "R2_六法严格闭环"
    folder = root / "formal"
    if not (folder / "complete_remaining.json").is_file():
        parser.error("Extract the main dynamic and six-method data bundles into reproduction/ first.")
    if args.out.exists():
        parser.error("Specify a new output directory.")
    sys.path.insert(0, str(root))
    import run_experiment as run
    import aggregate_results as agg
    run.read = adapt_marker(run.read)
    entries = agg.read(folder / "design.json")
    if len(entries) != 522 or len({x["trace"] for x in entries}) != 174:
        raise ValueError("Unexpected number of cases or trajectories")
    rows, _ = agg.case_rows(entries, folder)
    assert len(rows) == 3132 and sum(x["illegal_installations"] for x in rows) == 0
    assert all(row["initial_covered"] == 386 and row["unassigned_uav_ticks"] >= 14
               for row in rows if row["unit"] == agg.KNOWN)
    paired = agg.paired_rows(rows)
    assert len(paired) == 2610
    summary, differences, ranks = agg.estimates(rows, paired)
    for row in summary:
        if row["N"] == "all":
            assert row["evaluated_uav_ticks"] == 17820000
            assert row["units"] == 261 and row["trajectories"] == 87
    args.out.mkdir(parents=True)
    for filename, data in (("unit_methods", rows), ("unit_paired_differences", paired),
                           ("motion_size_results", summary), ("motion_size_paired_bootstrap", differences),
                           ("native_strict_rank_comparison", ranks)):
        agg.csv_rows(args.out / (filename + ".csv"), data)
    print(f"{len(entries)} cases, {len(rows)} method runs, {len(paired)} paired comparisons")
    print(f"Grouped tables saved in {args.out}")


if __name__ == "__main__":
    main()
