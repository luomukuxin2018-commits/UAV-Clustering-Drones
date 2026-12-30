# UAV swarm clustering and maintenance · Data guide · v1.0.0

[Release and downloads](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/releases/tag/v1.0.0) · [Matching code](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/tree/v1.0.0) · [中文说明](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/blob/v1.0.0/README.zh-CN.md)

**Clustering and Maintenance of UAV Swarms under Two-Sided Size Bounds and a Hop Limit**  
Xingyang Wang, Dong Yin, Jing Fu and Haoyang Li

## Two ways to check the results

Run the commands below from the v1.0.0 source directory, with Python 3.10 or later. The data readers use the standard library. All checks can run directly on the ZIP files.

| Goal | Download command | Destination beside the source directory |
| --- | --- | --- |
| Check Tables 2–7 and Figure 8 | `python -I -B -X utf8 tools/download_data.py --quick` | `quick/` contains `quick-check.zip` (5.42 MiB) |
| Check all archive members and 3,132 formal method logs | `python -I -B -X utf8 tools/download_data.py --full` | `assets/` contains the five ZIPs, five per-file manifests, this guide and the archive checksums |

The quick ZIP contains 35 unchanged inputs from archives 01, 02, 04 and 05. It includes the 24 time series used for Figure 8. Archive 03 covers additional comparisons beyond the quick check. Keep the quick ZIP in a separate directory because the readers reject duplicated inputs. The source ZIP from GitHub is also separate.

For the quick check, run `python -I -B -X utf8 tools/validate_tables.py --assets ../quick`. For the full set, use

```sh
python -I -B -X utf8 tools/verify_assets.py --assets ../assets
python -I -B -X utf8 tools/validate_tables.py --assets ../assets --check-logs
```

The [source manifest for downloads](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/blob/v1.0.0/docs/downloads.sha256) pins every release attachment, including the quick ZIP. The `SHA256SUMS` downloaded with the full set covers only the five ZIP archives, their five per-file lists and this guide. The `SHA256SUMS` at the root of the code repository covers the source files.

## Optional extraction for further analysis

Use `python -I -B -X utf8 tools/verify_assets.py --assets ../assets --extract all` to verify and install the full set under `reproduction/` in a working copy. The tool skips identical files and refuses to overwrite different content. For manual extraction, follow these steps.

1. Choose a short checkout path. Allow room for both the downloads and extracted files, with additional space for filesystem allocation and analysis outputs. Use a filesystem and ZIP reader supporting UTF-8 names, ZIP64 and many small files. The longest relative member path is 164 characters.
2. Verify the downloads against `SHA256SUMS`. For example, from the assets directory on Linux, run `sha256sum -c SHA256SUMS`.
3. Extract all five ZIPs into the **same** `reproduction/` directory in the code checkout. Keep the Chinese directory names and their case. Do not add a directory named after each ZIP. The entries begin directly at the experiment root. The code checkout supplies analysis scripts and additional frozen configuration files. The distribution excludes the J1–J4, Greedy ReCom and J2 count implementations. Consult [the third-party notes](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/blob/v1.0.0/docs/THIRD_PARTY.md) before planning new runs.
4. Verify each `<stem>.sha256` from inside `reproduction/`. Each UTF-8 line contains the lowercase SHA-256, two spaces and an unescaped relative path with forward slashes. For example, use `sha256sum -c /path/to/assets/05-r2.sha256`. Keep the original line endings and keep new timed runs separate from frozen evidence.

## Contents

| File | Members | ZIP size (MiB) | Coverage |
|---|---:|---:|---|
| `01-static.zip` | 6,697 | 46.0 | Q51 and Q53 inputs and formal outputs, Q54 static comparisons, Q60 exact-solver records, Q67 and Q68 summaries. |
| `02-dynamic-main.zip` | 53,439 | 642.4 | Q64 traces, starting partitions and original-policy runs. Includes Q65 and Q66 summaries. |
| `03-dynamic-additional.zip` | 104,793 | 1353.9 | Q50, including the additional formal M1 runs, and Q54 and Q55 dynamic comparisons. Includes the Q59 analysis of Q64. |
| `04-r1.zip` | 2,360 | 267.1 | First-revision data, including timing, motion, long runs, obstruction, installation checks, sensitivity analysis and membership stability. |
| `05-r2.zip` | 3,878 | 1220.0 | Second-revision six-method comparison, frozen controls, graphs, raw runs, aggregation, audit corrections and offline comparisons. |

The five ZIPs contain 171,167 members and total 3,700,811,782 bytes before extraction. The extracted contents total 3,850,851,543 bytes. Filesystem usage will be higher.

## Historical fields and sign conventions

All counts below refer to the preserved runs. The archive labels a missing observation separately from a measured zero.

| Record | Available information | How to use it |
| --- | --- | --- |
| Static same-cutoff diagnostic | 27 unavailable readings. Twelve lacked a replayable stop and 15 were limited by clock resolution. | Keep them missing and report the count of available pairs. These are diagnostic readings, not 27 lost instances. |
| Early Rp10 logs | 48 runs with 1,861 task launches. Run totals are available. The timestamps needed for individual task durations were not saved. | See `historical_rp10_missing.csv` in the first-revision archive. Do not impute a duration for each task from a run total. For corrected timing fields, use `R1_P0_本地补实验_20261221/local_units_corrected.csv`. Table 6 uses the original policy in `R1_本地补充实验_20261221/timing.csv`. |
| Migration trade-off in Figure 6 | In `q65.json`, `B.break_even` stores the historical sign convention. `break_even_note` gives the conversion. | The crossing for TRrs versus Rf64 under equally weighted M2 sizes is about +0.057795 s, displayed as 0.058 s. The plot script already converts the sign. Do not negate its output again. |
| R2 rebuild status | 322 launches, 319 settled tasks. Of the latter, 175 were fully accepted, 22 partly accepted and 122 rejected. | Historical `installed` counts settled tasks. Count only 197 as changes in membership. See `R2_六法严格闭环/audit/feedback/tr_rebuild_metadata_*`. |

## Reading the evidence

- Static comparisons use 1,125 retained instances from 1,200 generated Q51 and Q53 instances. Q60 holds a separate set. The optional same-cutoff diagnostic has 27 missing entries (12 without a replayable stop and 15 limited by time resolution). These remain missing.
- The main Q64 analysis uses 174 of 180 generated traces, three constraint groups each and 15 method/start combinations, giving 7,830 original-policy runs. The same initial partitions appear at both `srv_start` and `srv_test` for compatibility. Count them once. Keep the separate 348-trace analysis distinct.
- Table 6 uses the original controller timing in `R1_本地补充实验_20261221/timing.csv`. The additional timing experiment uses a different scheduling rule. Consult `R1_P0_本地补实验_20261221/local_units_corrected.csv` for corrected timing fields. The 48 historical Rp10 records listed in `historical_rp10_missing.csv` include 1,861 launches and aggregate timing only. Per-task durations were not recorded.
- Figure 8 uses the original installation policy in six M2 traces. The repeated strict-policy runs are separate.
- For Table 7 the 60 initial cases and 462 additional cases jointly give 522 cases with six methods per case. Use `R2_六法严格闭环/formal/tables/all/`. The first 60 are included once. The complete set contains 3,132 method logs and 174 graph archives.
- For TRrs rebuilds, the historical `installed` metadata counts 319 settled tasks out of 322 launched. Of those settled, 175 were fully accepted, 22 partly accepted and 122 rejected. A total of 197 changed membership. Consult the correction files under `R2_六法严格闭环/audit/feedback/tr_rebuild_metadata_*`.
- Archived computation times affect installation and subsequent state. Recompute reported values from archived runs. Fresh timings can yield different trajectories.

## Scope of the checksums

The per-ZIP files cover every released data member, including the scoped first-revision checksum lists. The R2 formal method logs retain their original compressed bytes. Their completion records and the `unit_methods.csv` table retain the corresponding raw file hashes. The controller snapshot in `formal/environment.json` is hashed as UTF-8 text with LF line endings. The per-ZIP manifest instead hashes the exact stored file bytes.

Machine host labels and local workstation or interpreter paths were anonymized in selected metadata. The release updates the corresponding Q60 completion hashes and Q59, Q64, Q65, Q66 and Q68 summary source hashes. The generic historical server paths in frozen configurations are retained to preserve configuration identity. They are provenance labels, not installation instructions. Use the per-ZIP manifests to check this release. Ancillary hashes within historical records may describe the original computation environment.

This selection omits internal correspondence, old packaging snapshots, machine process logs, early smoke runs, unrelated project outputs and general development sweeps. Configuration and selection records remain where needed for the reported comparisons. The files here support archived result analysis. No independent fresh timed replication is claimed.
