# Reproduction guide

Run the commands from the source root unless a working directory is specified. Use short local paths and preserve UTF-8 names. The archive readers use assertions, so keep Python optimization disabled. The numeric checks in [VERIFY.md](../VERIFY.md) are independent of the solver environment.

The [distribution notes](THIRD_PARTY.md) list the excluded comparison modules and the impact on new simulations. The scripts below support analysis of existing records. Read the [historical data notes](HISTORICAL_DATA.md) before interpreting diagnostic fields.

## Environment and source check

Use CPython 3.12 in an isolated environment. Activate it before running the commands below. The archived analysis environment used NumPy 2.3.5, SciPy 1.17.0 and psutil 7.2.2.

```sh
python -m venv .venv
# Activate .venv using the procedure for your shell.
python -m pip install -r requirements.txt
python -I -B -X utf8 scripts/check_source.py
```

The source check parses the Python modules, checks 24 frozen R2 dependencies against [their recorded digests](frozen-r2.json), verifies eight small Q25 fixtures and runs 13 synthetic gate and state tests. It requires no ZIP files.

Install `highspy==1.11.0` for Q60 exact runs and Matplotlib for chart rendering. The solver timers use process affinity. Linux is required for the original Q64 timed runner, which samples `/proc/stat`. The archived R2 pipeline ran on Windows. Timing results may depend on processor, system load and numerical libraries.

## Recompute results from the logs

For the archived analysis programs, download the five full packages and extract them into the shared `reproduction/` tree. Run these commands in a working copy of the source directory.

```sh
python -I -B -X utf8 tools/download_data.py --full
python -I -B -X utf8 tools/verify_assets.py --assets ../assets --extract all
```

The [quick ZIP](../README.md) covers the numeric checks only. Original scripts often write into their own directories. Use a disposable copy for those procedures. Keep a separate, untouched archive for reference.

```sh
python -I -B -X utf8 scripts/aggregate_six.py --out out/recalculated
```

This command needs at least `02-dynamic-main` and `05-r2`. Supply a new output directory. It checks the completion records and file hashes, normalizes Windows separators in memory and calls the original R2 calculation routines. Compare the five CSV outputs with the corresponding files under `reproduction/R2_六法严格闭环/formal/tables/all/`. The script uses recorded run summaries and repeats the trajectory bootstrap. It does not replay new controller decisions.

The following optional samples check the static and original dynamic inputs. Choose an allowed logical CPU in place of 12 if needed. Omit `--sample` only in a working copy to produce new output files.

```sh
python -I -B -X utf8 reproduction/R2_六法严格闭环/offline/recount_static.py --cpu 12 --sample
python -I -B -X utf8 reproduction/R2_六法严格闭环/offline/recount_compliance.py --cpu 12 --sample
```

For the R1 window summaries, run the readers in the order below in a working copy with all archives installed. The second reads `window_units.csv` created by the first.

```sh
python -B -X utf8 reproduction/R1_综合修订决策_20261221/read_windows.py
python -B -X utf8 reproduction/R1_综合修订决策_20261221/read_intervals.py
```

## Render the figures

Install Matplotlib and a LaTeX distribution with `standalone`, `newpxtext`, `newpxmath` and TikZ. From `reproduction/figures/source/` in a working copy, run

```sh
pdflatex -jobname=fig1_en "\def\FIG{fig1}\input{wrap_en}"
python -I -B -X utf8 regional.py
python -I -B -X utf8 plot_results.py
python -I -B -X utf8 plot_obstruction.py
```

The TeX picture is saved in the working directory. The Python scripts write the English figures under `../figures/` and refresh source-side validation or value files. The plotting programs read the Q54 and Q65 summaries and the R1 obstruction records. The English rendering path supports local font fallback. Typography can vary by platform.

## New timed runs

A fresh static comparison or a dynamic run that calls the excluded component allocation or fallback cannot be completed from this snapshot alone. The original batch scripts and command records document the experiment design. They must not be used to claim a fresh end-to-end replication from this release. No alternative solver or initial assignment is substituted. Work in a separate directory to preserve the original logs.
