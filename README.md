# Clustering and Maintenance of UAV Swarms under Two-Sided Size Bounds and a Hop Limit

**Xingyang Wang, Dong Yin, Jing Fu and Haoyang Li** · *Drones*

[中文说明](README.zh-CN.md) · [v1.0.0 code and data](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/releases/tag/v1.0.0) · [Quick check ZIP, 5.42 MiB](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/releases/download/v1.0.0/quick-check.zip) · [Verification details](VERIFY.md)

How can a moving swarm keep a fixed number of clusters while each cluster stays within its size limits and each UAV can reach its cluster head in at most **H** hops? This repository contains the authors’ clustering and maintenance code, simulation records and analysis tools for the paper. For example, `L5U10H2` means 5–10 UAVs per cluster and at most two hops to the head.

## Which files do I need?

| Goal | Data | Tools |
| --- | --- | --- |
| Check Tables 2–7 and Figure 8 | Quick ZIP · 35 files · 5.42 MiB | Python 3.10+ standard library |
| Verify every archived file and 3,132 formal logs | Five ZIPs · 171,167 files · 3.70 GB plus checksums | Python 3.10+ standard library |
| Test the controller and state updates | Source and included fixtures only | Python 3.12 and [requirements.txt](requirements.txt) |

## 1. Get the matching source

[Download the v1.0.0 source ZIP](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/archive/refs/tags/v1.0.0.zip), extract it and open a terminal in the folder containing this README. With Git, use the following commands instead.

```sh
git clone --branch v1.0.0 --depth 1 https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones.git
cd UAV-Clustering-Drones
```

Run all remaining commands from that folder. The data are separate [release attachments](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/releases/tag/v1.0.0). They are publicly accessible without a GitHub account. The downloader verifies SHA-256 hashes against [the pinned list](docs/downloads.sha256) and reuses files that already match.

## 2. Check the numbers in the paper

```sh
python -I -B -X utf8 tools/download_data.py --quick
python -I -B -X utf8 tools/validate_tables.py --assets ../quick --csv checked_values.csv
```

The first command saves [quick-check.zip](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/releases/download/v1.0.0/quick-check.zip) in `../quick/`. The second reads the ZIP directly. It checks **597 table entries** against the author proof and **160 curve values and four bars** for Figure 8. The CSV lists the printed value, computed value and comparison result for each table entry. Figure 8 is reported in the terminal.

A successful run ends with `All requested checks passed.` See [expected output and rounding rules](VERIFY.md). The 35 inputs come unchanged from the full archives. They include summary tables and selected simulation records. This check does not run new simulations.

## 3. Verify the full archive

```sh
python -I -B -X utf8 tools/download_data.py --full
python -I -B -X utf8 tools/verify_assets.py --assets ../assets
python -I -B -X utf8 tools/validate_tables.py --assets ../assets --check-logs
```

The full set goes in `../assets/`. The second command verifies every archive member without extracting it. The last command repeats the numeric comparisons and checks the size, SHA-256 and gzip integrity of the 3,132 logs from **174 trajectories × 3 constraint settings × 6 methods**.

| Download and per-file checksums | Files | MiB | Contents |
| --- | ---: | ---: | --- |
| [01-static.zip](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/releases/download/v1.0.0/01-static.zip) · [SHA-256](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/releases/download/v1.0.0/01-static.sha256) | 6,697 | 46.0 | Static instances, partitions and exact-solver records |
| [02-dynamic-main.zip](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/releases/download/v1.0.0/02-dynamic-main.zip) · [SHA-256](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/releases/download/v1.0.0/02-dynamic-main.sha256) | 53,439 | 642.4 | Mobility traces, initial partitions and 7,830 original-policy runs |
| [03-dynamic-additional.zip](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/releases/download/v1.0.0/03-dynamic-additional.zip) · [SHA-256](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/releases/download/v1.0.0/03-dynamic-additional.sha256) | 104,793 | 1,353.9 | Additional motion experiments, dynamic comparisons and offline analyses |
| [04-r1.zip](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/releases/download/v1.0.0/04-r1.zip) · [SHA-256](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/releases/download/v1.0.0/04-r1.sha256) | 2,360 | 267.1 | Timing, obstruction, long runs, sensitivity and membership stability |
| [05-r2.zip](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/releases/download/v1.0.0/05-r2.zip) · [SHA-256](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/releases/download/v1.0.0/05-r2.sha256) | 3,878 | 1,220.0 | Six-method feedback experiment, logs, tables and offline comparisons |

**Manual download.** Keep the five full ZIPs, their five matching `.sha256` files, [DATA.md](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/releases/download/v1.0.0/DATA.md) and [SHA256SUMS](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/releases/download/v1.0.0/SHA256SUMS) together. Keep the quick ZIP and the source ZIP outside that folder. The quick ZIP repeats 35 inputs, so mixing it with the full set creates duplicate paths.

```text
project/
├── UAV-Clustering-Drones/    # source directory, run commands here
├── quick/                    # quick-check.zip only
└── assets/                   # five ZIPs, five .sha256 files, DATA.md, SHA256SUMS
```

For further analysis, add `--extract all` to the `verify_assets.py` command in a working copy. The files share one `reproduction/` directory. Preserve the UTF-8 filenames and use a short path on Windows. The [data guide](docs/DATA.md) explains extraction, historical fields and missing measurements.

## 4. Explore and test the code

| Path | What to look for |
| --- | --- |
| [1_环境与测试集](1_环境与测试集/README.md) | Instance and mobility generators, metrics and single-case drivers |
| [2_对比算法](2_对比算法/README.md) | Dynamic baselines, exact solvers and notes on excluded methods |
| [3_本文方法](3_本文方法/README.md) | Initial clustering (B3E+), regional repair and triggered rebuilding (TRrs) |
| [reproduction](reproduction/) | Archived batch programs, figure sources and analysis scripts |
| [scripts](scripts/) and [tools](tools/) | Source tests, six-method aggregation, downloads and data checks |

In an activated Python 3.12 virtual environment, run

```sh
python -m pip install -r requirements.txt
python -I -B -X utf8 scripts/check_source.py
```

This verifies 24 archived source files and eight fixtures and runs 13 tests. See the [reproduction guide](docs/REPRODUCE.md) for setup, aggregation and figures, and the [parameter map](docs/PARAMETERS.md) for method labels and settings.

## What can be reproduced?

The archived records support the numeric checks above. The distribution excludes the static comparison implementations J1–J4, Greedy ReCom and the J2 count variant. Some new simulations also call these modules for component allocation or fallback. See [third-party dependencies](docs/THIRD_PARTY.md) before attempting a fresh timed run. Computation time can change when a partition takes effect and influence later decisions.

The [historical notes](docs/HISTORICAL_DATA.md) distinguish missing measurements from zeros and explain how a completed rebuild differs from a change in cluster membership.

When citing these materials, include the paper title, authors, version **v1.0.0** and [the release link](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/releases/tag/v1.0.0).
