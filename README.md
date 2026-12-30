# Clustering and Maintenance of UAV Swarms under Two-Sided Size Bounds and a Hop Limit

Research code for the *Drones* article by Xingyang Wang, Dong Yin, Jing Fu and Haoyang Li.

The experiments divide a UAV swarm into a fixed number of clusters. Each cluster must meet lower and upper size bounds, and each member must be able to reach its cluster head within a prescribed number of hops. The code covers initial clustering, maintenance as the nodes move, and analysis of the recorded runs.

## Start with the code

Use Python 3.12 in a virtual environment. From the repository root, run

```sh
python -m pip install -r requirements.txt
python -I -B -X utf8 scripts/check_source.py
```

These checks need no experiment archives. They verify 24 frozen source files and eight small test fixtures, parse the implementation and reproduction modules, and run 13 tests of the controller and state updates. The [reproduction guide](docs/REPRODUCE.md) gives platform requirements and commands for specific experiments.

## Obtain the data

The authors provide the experimental data on request while preparing a versioned release on [GitHub Releases](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/releases). Please direct requests to the corresponding author listed in the article. The [data guide](docs/DATA.md) describes the five archives, the associated checksums and the scope of the records.

## Check the published results

Keep all five archives and their checksum lists from the same version in an `assets` directory alongside the source checkout. Python 3.10 or later can run the following checks using only the standard library.

```sh
python -I -B -X utf8 tools/verify_assets.py --assets ../assets
python -I -B -X utf8 tools/validate_tables.py --assets ../assets --check-logs
```

The first command checks 171,167 archive members. The second compares the archived results with Tables 2–7 and Figure 8 and checks the integrity of 3,132 formal logs. See [expected output](VERIFY.md) and [notes on historical records](docs/HISTORICAL_DATA.md). To extract the files for the original analysis scripts, add `--extract all` to the first command.

## Scope of reproduction

The source tree omits the static comparison implementations for J1–J4 and Greedy ReCom, plus the J2 count variant. [Third-party sources and exclusions](docs/THIRD_PARTY.md) identifies the affected modules. The archived results can be checked without these implementations. Some new simulations, including runs that use the original component allocation or fallback, require the excluded modules. Computation time also affects when a new partition takes effect, so a fresh run can follow a different trajectory.

## Explore the code

| Location | Contents |
| --- | --- |
| [1_环境与测试集](1_环境与测试集/README.md) | Instance and mobility generators, metric checks, timers and single-case drivers |
| [2_对比算法](2_对比算法/README.md) | Dynamic comparisons, exact solvers and notices for excluded methods |
| [3_本文方法](3_本文方法/README.md) | Static clustering, initial partitioning, regional repair and triggered rebuilding |
| [reproduction](reproduction/) | Batch programs in their original relative layout, including the R1 extensions, the R2 six-method experiment and figure sources |
| [scripts](scripts/) | Source checks and portable reaggregation of the six-method logs |
| [tools](tools/) | Archive verification, extraction and comparisons with the paper |

The first three directories share `layout.py`. They document the original single-case workflow. Calls to excluded routines stop explicitly. The archived batch programs use their own source and data paths under `reproduction/`. Keep these two layouts separate. The [original layout notes](docs/base-layout.zh.md) and the three directory guides are in Chinese.

- [Reproduction guide](docs/REPRODUCE.md) covers installation, source checks, analysis, figure generation and the scope of supported commands.
- [Parameter and record map](docs/PARAMETERS.md) connects experiment labels to the paper and describes the treatment of incomplete records.
- [Third-party sources](docs/THIRD_PARTY.md) identifies upstream methods, software and excluded code.
