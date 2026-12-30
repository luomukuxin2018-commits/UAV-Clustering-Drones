# Parameter and record map

The batch paths below are relative to `reproduction/`. Find each Q directory by its numeric prefix under `代码文件/实验项目/BHCM_v10_实验/`. The manifests and configuration files carry the exact seeds, method settings and instance identities. The companion `DATA.md` lists all five input packages.

## Common identifiers

`N` is the number of UAVs. A static solution contains `K` clusters, each with between `L` and `U` members inclusive. `H` bounds hops to a head within the cluster. For example, `L5U10H2` specifies a size from 5 through 10 and at most two hops. The dynamic case identifier combines a trajectory with one constraint triple. Compare methods on the same identifier. The suffix `W` refers to a timed run, and `_r1` in a Q64 raw path marks replicate 1.

## Static clustering

The static implementation of Algorithm 1 is called B3E+ in the code. Q51 covers 100 and 200 UAVs and Q53 covers 400 and 500. Q54 reuses their manifests, with group A for Q51 and group B for Q53. Use the Q54 rerun values for the methods actually rerun there. See `Q54_统一测试集补跑/static/config_static.json` and `R2_六法严格闭环/offline/recount_static.py` for selection logic. The comparison budget is 30 CPU seconds with readings at 1, 5, 10 and 30 seconds.

| Label | Main parameters |
| --- | --- |
| J1 | Two samples, uncapacitated k-means selection, generation share 0.6 |
| J2 | Burst length 11, random spanning trees, one node repeat. The separate J2q21 setting uses length 2 and two repeats. |
| J3 | Maximal matching, coarsening ratio 5, initialization share 0.2, mixed-integer share 0.6 |
| J4 | Target growth threshold, α = 0.999, stopping window of n iterations without improvement, k-means++ initialization |
| G | Greedy ReCom, two trees and at most 250 attempts |

Q60 examines warm starts and difficult cases. Q67 counts fallback and timing events. Q68 evaluates returned partitions with the best feasible heads. A raw integer-program objective sums hops to the solver's chosen heads. A time-limited incumbent can improve after head reselection. Keep the raw objective distinct from the recomputed cost and check the normalization for the reported mean.

## Original dynamic experiment

See `Q64_新测试批_补充对比/config.json` and `traces_manifest_test.json`. The manifest covers 180 trajectories. The preselected exclusion is the 400-UAV Gaussian cluster family at target degree 8. The retained 174 trajectories yield 522 cases under three constraint settings. Fifteen methods yield 7,830 original-policy records. Q65 supplies the main reductions, Q66 the head-change and search counts. Q50, Q54 and Q55 contain additional comparisons and Q59 analyzes migration costs.

| Run label | Meaning |
| --- | --- |
| TRrs | Regional repair and triggered short-budget whole-graph rebuilding |
| TR | Regional controller with the original rebuilding budget |
| Rf64 | R-s, the short-budget whole-graph baseline |
| Rp10, Rp30 | Periodic rebuilding every 10 or 30 seconds |
| LRc | Local rule under the common constraints |
| R0 | No membership maintenance, with head reselection |
| V, O1, O2, O3 | VMaSC-A, DSWCA, CWCA-A and FWCA-A with their own starts |
| Vs, O1s, O2s, O3s | The same four controllers using the common start |

The common start uses the counted form of Algorithm 1 with `A1 = A2 = 200` and `m = 100`. In order of increasing size (100, 200, 400), the initial tree budgets are 3,160, 3,949 and 3,573. The corresponding short rebuild budgets are 49, 61 and 55. The Q64 settings include a horizon of 10, a 30 s regional budget, a trigger fraction of 0.8 over 10 ticks and γ of 4 for M1 or 0 for M2. Preserve the selection records and seed namespaces when comparing cases.

## R1 extensions

| Folder prefix | Use |
| --- | --- |
| `R1_本地补充实验` | `exact_v2.py` and `exact_hops.py` for exact checks, `timing.csv` for the five-trace timing summaries per motion and size (select TRrs), and `weights.csv` for alternative weightings |
| `R1_P0_本地补实验` | Detailed timing and audit. Use `local_units_corrected.csv` when reading task counts or maxima. `correct_archive.py` preserves missing observations. |
| `R1_闭环与400架压力` | Original-policy obstruction series in `stress_raw/` and the corresponding `stress_windows.csv`. Figure 8 uses six 400-UAV M2 trajectories, with the barrier window at steps 301–900. |
| `R1_严格逐簇闭环` | Initial strict-policy design, release records and shared routines needed by R2. The compact `run.log` keeps only the 60 scheduling weights read by R2. |
| `R1_M2持续失服机制` | Supplementary M2 diagnostics. `run_matrix.log` retains the completion marker and the archived count of 8,802 distinct new solves. |
| `R1_综合修订决策` | Window summaries and descriptive paired intervals. Run `read_windows.py` before `read_intervals.py`. |

The two compact log files are reader inputs. They omit operational logs. Some older Rp10 records contain only aggregate timing, so a missing task maximum must remain unavailable. Never substitute zero for an unavailable duration or cutoff.

## R2 strict feedback

`R2_六法严格闭环/` tests `Vs`, `O1s`, `O2s`, `O3s`, `TRrs` and `LRc` on the same starts. The initial 60 cases and remaining 462 give 522 cases, 3,132 method runs and 2,610 paired differences over 300 steps. Use `formal/tables/all/` for final estimates. The comparison groups observations by trajectory, averages the three constraint settings, averages trajectories within size and gives each size equal weight. The pointwise paired bootstrap resamples trajectories within motion and size using 10,000 replicates and seed 6261221.

Keep the case `test-q64-m2-n400-gauss_clusters-d12-i000-L8U12H3` with 386 initially covered UAVs. It is distinct from the excluded degree-8 stratum. In the rebuild metadata, `installed` historically counted settlements. Of 322 starts, 319 settled, with 175 full acceptances, 22 partial acceptances and 122 rejections. Thus 197 changed membership and three starts were outstanding. Use `audit/feedback/tr_rebuild_metadata_*` for the corrected interpretation.
