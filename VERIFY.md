# Reproduce the numeric checks

These checks read the archived results. They do not start a solver, modify a run, require a GitHub login or write into the input data. Use Python 3.10 or newer. The verification commands use the Python standard library.

## Quick check with a small download

For the 597 numeric table comparisons and 164 Figure 8 values, use the 35 inputs in [quick-check.zip](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/releases/download/v1.0.0/quick-check.zip). From the v1.0.0 repository root, run

```sh
python -I -B -X utf8 tools/download_data.py --quick
python -I -B -X utf8 tools/validate_tables.py --assets ../quick --csv checked_values.csv
```

The CSV contains the table comparisons. The terminal also reports Figure 8. Keep this ZIP separate from the full data and omit `--check-logs` when using it. The 35 files are the subset selected by `small_subset` in [verify_assets.py](tools/verify_assets.py). Their contents are byte-for-byte copies from archives 01, 02, 04 and 05.

## Verify the full set

First run `python -I -B -X utf8 tools/download_data.py --full` or use the [manual download instructions](README.md). Check all 171,167 members with the command below.

```sh
python -I -B tools/verify_assets.py --assets ../assets
```

This verifies each archive member against the matching UTF-8 `.sha256` file without extracting any data. The checks detect missing and altered files, duplicate names and unsafe paths. Obtain the files and checksums from a trusted copy of the same release. The outer SHA256SUMS can be used to check the downloads as a whole.

For a lightweight installation, add `--extract tables` to install only the inputs used in the quick numeric check, including Figure 8. For all data, use `--extract all`. The default destination is `reproduction/`. Existing identical files are skipped, and files that differ are never overwritten. An alternate destination can be set with `--dest PATH`. Processing a specific package is possible with `--pack 01-static`, for example. A full installation can contain many small files. Use a short writable path and allow additional disk space for the extracted tree.

## Numeric check with the full archives

Run these commands from the code root. With the data ZIPs in a sibling directory called `assets`, use

```sh
python -I -B tools/validate_tables.py --assets ../assets --csv checked_values.csv
```

Alternatively, extract the data archives into the `reproduction/` directory in this code root, retaining the directory names. Use a short path on Windows. Then run

```sh
python -I -B tools/validate_tables.py
```

Supply `--data-root PATH` for another extracted directory. The input modes are mutually exclusive. The ZIP reader only uses the selected ZIPs. It does not silently substitute files from a nearby working copy. Keep the original archive names, and use a directory that holds only the release data ZIPs.

## Check the formal logs as well

```sh
python -I -B tools/validate_tables.py --assets ../assets --check-logs
```

The extended check reads and decompresses 3132 formal feedback logs and compares each compressed SHA-256 and size to the per-case marker and the unit table. It does not re-evaluate the control decisions. This takes longer than the numeric check.

## What the script checks

The reference CSV contains the displayed values transcribed from the author proof. Integer counts must agree exactly. For decimal values, the maximal discrepancy is half a unit at the last printed decimal place, plus a floating-point allowance of 1e-11. The CSV option writes all comparisons, including any mismatches. A missing input, unexpected count or failed comparison returns a nonzero exit code.

| Paper output | Numeric entries | Inputs and computation |
| --- | ---: | --- |
| Table 2 | 68 | Q54 static success counts, and the 1 s and 30 s comparison with Greedy ReCom from the archived static pair summary |
| Table 3 | 94 | Q51 and Q53 exact solver summaries by size and bounds, including gaps and interval endpoints. Two proven infeasible cases remain in the denominators. |
| Table 4 | 180 | Sum compliant and evaluated UAV time steps for each method, motion and size from the 7830 original-policy rows. Take the unweighted mean of the three size estimates. The interval endpoints come from Q65. |
| Table 5 | 105 | Reweight those same counts by size, trajectory or UAV time step. Each trajectory has three constraint settings. Pool counts across both motions for the last column. |
| Table 6 | 42 | Original five-trace timing summaries per motion and size for TRrs |
| Table 7 | 108 | Aggregate the 3132 new feedback runs. Average three constraint settings per trajectory, then trajectories within size, then give sizes equal weight. For the M2 subset, keep only 400 UAVs. Subtract before rounding. The endpoints come from the paired bootstrap table. |
| Figure 8 | 164 | Compare 160 mean compliance values from the original-policy logs and four migration means from the archived obstruction-window statistics to the figure source. |

Tables 2–7 contain 597 tested numeric entries. Table 1 lists parameter choices. The script does not check every number in the narrative or recompute confidence intervals from a new bootstrap. The figure reference JSON contains unrounded plotting values. The migration bars use steps 301–900. The 60 initial and 462 remaining cases together form the 522 feedback cases.

A separate check uses the corrected task outcomes for regional rebuilding. Of 322 starts, 319 settled before the endpoint. Of those, 175 were accepted in full, 22 in part, and 122 were rejected. Three starts remained outstanding. The number that changed membership was therefore 197. The historical field called installed counts settlements and is retained for provenance.

## Expected output

```text
Rebuilds: 322 launched, 319 settled, 197 changed membership.
Table 2: 68/68
Table 3: 94/94
Table 4: 180/180
Table 5: 105/105
Table 6: 42/42
Table 7: 108/108
Figure 8: 160 curve values from original-policy records and 4 bars from window summaries match.
Formal logs: 3132/3132 byte lengths, compressed SHA-256 and gzip integrity checks passed.
All requested checks passed.
```

The formal-logs line appears only with `--check-logs`. New wall-clock runs can yield different installation times even if the trajectory and random seeds match. Use the archive checks above to compare against the printed numbers.
