# 1 环境与测试集

> 本文记录完整实验时的目录与命令。此分发版已排除 J1–J4、Greedy ReCom、J2 计数版及共用分区模块的实现。涉及这些模块的全流程命令仅供查阅。归档数值可以独立核对。详见 [分发范围](../docs/THIRD_PARTY.md)。

这一类收的是测试集的生成程序和清单、指标和合法性检查、真实计时外壳，以及跑一个实例或一个单元的运行程序。运行程序都在这里，算法在 `2_对比算法/` 和 `3_本文方法/`。

## 测试集

测试集文件没有放进仓库（动态轨迹约 260 MB）。用下面的生成程序按固定种子重新生成，清单里有每个实例的内容哈希，可以逐个核对。

| 测试集 | 清单 | 生成程序 | 内容 | 论文中的用途 |
|---|---|---|---|---|
| Q51 静态批 | `静态/Q51_最优差距与簇数敏感性/inputs_manifest_test.json` | 同目录 `q51run.py gen` | 100、200 架各 300 个实例（100 张图 × 3 组约束） | 与精确最优的差距、簇数 K 偏离 K* 时的表现，并和 Q53 批一起用于静态对手比较 |
| Q53 静态批 | `静态/Q53_400与500架精确模型/inputs_manifest_test.json` | 同目录 `q53run.py gen` | 400、500 架各 300 个实例，其中 75 个按约束可判无解，不参加比较 | 400、500 架上的精确模型度量和静态对手比较 |
| Q60 静态批 | `静态/Q60_热启动与难实例/inputs_manifest_test.json` | 同目录 `q60run.py gen` | 400 架 60 个（A 组），以及更稀疏、H 更紧的 100、200 架各 60 个（B 组） | 算法 1 的解给精确模型作初始解，以及难实例 |
| Q64 动态批 | `动态/traces_manifest_test.json` | `动态/traces.py gen` | 180 条 301 拍的运动轨迹（M1 小幅运动、M2 自由运动 × 100/200/400 架），去掉 400 架 gauss_clusters 度 8 后共 522 个单元（轨迹 × 3 组约束） | 动态维护的主比较 |

`Q54_与对手对比/` 里的 `manifest_q51.json`、`manifest_q53.json` 是 Q51、Q53 两批清单的副本，静态对手比较用这 1,125 个实例。

生成的实例和轨迹写到 `数据/` 下面，保持原来实验文件夹的相对路径（例如 `数据/Q64_新测试批_补充对比/traces/test/`），所以清单里记录的路径不用改。

重新生成前先把清单移走：`traces.py gen` 遇到已有清单会停下，静态的 `gen` 会覆盖清单。生成后和原清单逐行比较 `trace_sha256`（动态）或 `content_sha256`（静态）。运行程序会核对清单的 SHA-256，比较完要把原清单放回。

## 文件

| 文件 | 作用 |
|---|---|
| `动态/traces.py` | 动态测试轨迹生成：时间 0 的图、两种运动模型、Gilbert-Elliott 链路过程、筛查，以及 `Trace` 读取类 |
| `动态/metrics.py` | 每拍读数：服务比例 A_node（簇合法，且簇头在 H 跳内到达每个成员）、换簇、换头等 |
| `动态/q41lib.py` | 单元编号、清单核对、读取轨迹、起点预算和种子 |
| `动态/q64run.py` | 动态运行程序：`start` 生成一个单元的共同起点，`run` 在真实计时下跑一个方法，写 `result.json`。对手方法经过 `arm_loop` 计时和排队，本文方法和整图重分参照在控制器里用同样的规则计时和排队 |
| `动态/config.json` | 各方法的参数（TRrs、TR、R0、R-s、定时重分、四个对手的自起点和同起点版本、LRc）和服务器设置 |
| `动态/selection/` | 开发轨迹上选定 TRrs（Q61）和同起点对手、LRc（Q62）的记录，`q41lib.selection_check` 核对 config 和它们一致 |
| `动态/checks/trigger_check.py` | 运行时核对触发重分的排队 |
| `静态/b3ep/q21run.py` | 静态实例生成（点位、半径、连边）、实例读取、合法性和平均跳数计算 |
| `静态/b3ep/q25run.py` | 静态统一外壳：每个方法 30 秒 CPU，在 1/5/10/30 秒读数，保存 30 秒的分簇。`arm_b3ep` 调本文算法 1，`arm_opp` 调 J1–J4 |
| `静态/b3ep/q28run.py` | 同一外壳下的 Greedy ReCom（G） |
| `静态/Q51_…/q51run.py` | Q51 批的生成和单个任务：精确模型（X）、算法 1（H）、簇数敏感性（K） |
| `静态/Q53_…/q53run.py` | Q53 批的生成和精确模型 600 秒、30 秒任务 |
| `静态/Q54_…/q54static.py` | 静态对手比较：在 Q51、Q53 批上跑 J1–J4 和 G |
| `静态/Q60_…/q60run.py` | Q60 批的生成，以及算法 1 解作初始解的精确模型任务 |
| `bhcm/io.py` | JSON、哈希、日志 |
| `bhcm/metrics.py` | 迁移计数和合法性检查（调 `3_本文方法/bhcm/vendor/maint.py` 里的 `Checker`） |
| `bhcm/graphs.py`、`bhcm/vendor/graphs.py` | 早期图生成和不可行证书（修复链用 `certified_infeasible`） |
| `bhcm/vendor/mobility.py` | Gilbert-Elliott 链路过程 |
| `bhcm/vendor/validation.py` | 独立的分簇合法性检查 |
| `bhcm/det/clock.py` | 计时器 `Clock`（真实计时，也支持按计算量折算的确定计数） |
| `数据/` | 生成和运行要读的小文件：Q25 标定的连边半径 `calibration.json`、500 架的 A4 次数 `a4cal_500.json`、对手 J2 的调参结果 `tuned.json` |

## 运行

在仓库根目录运行，Python 3.12，numpy 2.3.5，scipy 1.17.0，见根目录 `requirements.txt`。Q60 的精确模型另需 highspy。动态运行程序要绑定 CPU、读 `/proc/stat`，只能在 Linux 上运行。

```bash
python -I -B -X utf8 1_环境与测试集/静态/Q51_最优差距与簇数敏感性/q51run.py gen
python -I -B -X utf8 1_环境与测试集/静态/Q51_最优差距与簇数敏感性/q51run.py unit --group formal --task <实例编号>:H --out h.json
python -I -B -X utf8 1_环境与测试集/静态/Q54_与对手对比/q54static.py unit --group A --task <实例编号> --out a.json
python -I -B -X utf8 1_环境与测试集/动态/traces.py gen
python -I -B -X utf8 1_环境与测试集/动态/q64run.py start <单元编号> out
python -I -B -X utf8 1_环境与测试集/动态/q64run.py run <单元编号> TRrsW out --rep 1 --cpu 2
```

方法名后面的 W 表示真实计时。单元编号形如 `test-q64-m2-n100-uniform_rgg-d8-i000-L5U10H2`。
