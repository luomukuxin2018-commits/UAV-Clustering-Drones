# 3 本文方法

> 本文记录完整实验时的目录与命令。此分发版已排除 J1–J4、Greedy ReCom、J2 计数版及共用分区模块的实现。涉及这些模块的全流程命令仅供查阅。归档数值可以独立核对。详见 [分发范围](../docs/THIRD_PARTY.md)。

## 静态分簇：算法 1（实验中叫 B3E+）

`静态/b3ep/` 是论文静态部分用的版本（30 秒 CPU 预算）。入口是 `q24run.arm_b3ep`，由 `1_环境与测试集/静态/b3ep/q25run.py` 在统一外壳里调用。

| 文件 | 内容 |
|---|---|
| `q23run.py` | 起点（谱序切分和生成树切分两层、失败时的退路）和搜索规则 W2-2 |
| `q24run.py` | `arm_b3ep`：起点加搜索，按读数时刻记录 |
| `c1.py`、`a4_improve.py`、`alg1_a4.py` | 谱序切分 A4 和改进 |
| `c2_pairs.py`、`improve4.py`、`ils.py`、`step3.py`、`step5.py` | 生成树重切、相邻簇对改进、扰动搜索 |
| `q14lib.py`、`q20lib.py` | 共用函数：邻居、簇中心、BFS 距离、CPU 计时、簇头分配 S1 |

## 动态维护（论文方法 TRrs）

| 文件 | 内容 |
|---|---|
| `动态/multisite_q47w.py` | 维护控制器：受损区域、区域修复链、规则 G（把与大部队断开的 UAV 移出修复区域）、失稳触发整图重分。TRrs 的重分用 R-s 的短预算，参数在 `1_环境与测试集/动态/config.json` |
| `动态/r0.py` | 算法 1 的计数版（把 CPU 停止条件换成计数），生成起始分簇，也用于触发重分 |
| `动态/b3ep/` | 计数版用的算法 1 文本副本，改动列在 `EDITS.md` |
| `动态/lifelib.py` | 按预计链路寿命生成起点和修复候选 |
| `动态/j2_count.py` | 起点逐块切分时借用的 J2 外壳（计数版） |
| `动态/q38check.py` | 规则 G 的运行时核对 |
| `bhcm/maintenance2.py`、`bhcm/chain.py`、`bhcm/zone_repair.py` | 修复链：精确匹配、关键边代价、受损区域、区域内重切 |
| `bhcm/det/` | 修复链的计时版（每次读时钟都经过 `Clock`） |
| `bhcm/vendor/maint.py`、`gcf.py`、`internal_multistart.py`、`primitives.py`、`rooted_solver.py` | 修复链用的成员修复策略、GCF 构造、多起点构造、簇头选择、区域内的整数规划划分 |

`bhcm/vendor/maint.py` 里的 `Checker` 也被 `1_环境与测试集` 的指标程序用来判断簇是否合法、簇头是否在 H 跳内。
