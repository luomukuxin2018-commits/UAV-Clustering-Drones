# 2 对比算法

> 本文记录完整实验时的目录与命令。此分发版已排除 J1–J4、Greedy ReCom、J2 计数版及共用分区模块的实现。涉及这些模块的全流程命令仅供查阅。归档数值可以独立核对。详见 [分发范围](../docs/THIRD_PARTY.md)。

这一类收的是论文里所有对比方法的实现。它们都通过 `1_环境与测试集/` 里同一个外壳运行：静态方法用同样的 30 秒 CPU 预算和读数时刻，动态方法用同样的真实计时与队列。

## 静态分簇

| 论文中的名字 | 文件 | 说明 |
|---|---|---|
| J1 Fairmandering | `bhcm/baselines_partition.py`（类 `J1`） | Gurnee & Shmoys 2021，随机分层划分加主问题选簇 |
| J2 ReCom short bursts | `bhcm/baselines_partition.py`（类 `J2`） | Cannon 等 2023 / DeFord 等 2021 |
| J3 多层算法 | `bhcm/baselines_partition.py`（类 `J3`） | Swamy, King & Jacobson 2023 |
| J4 GSLO | `bhcm/baselines_partition.py`（类 `J4`） | Liu 等 2022 |
| G Greedy ReCom | `静态/greedy_recom.py` | Dobbs, King & Jacobson 2023 |
| 精确模型 | `bhcm/root_indexed.py` | 以簇头为下标的 H 跳整数规划（scipy 的 HiGHS），Q51、Q53 用 |
| 精确模型加初始解 | `静态/exact_hs.py` | 同一模型用 highspy 求解，可读入算法 1 的解作初始解，Q60 用 |

精确模型存档的 `objective` 是求解器返回的簇头下的跳数和。已证最优的解与论文第 3.2 节按最优簇头算的 J 相同，没证出最优的解可能偏大。论文第 6.1.5 节与算法 1 比较的数按最优簇头重算，重算程序随结果存档一起发布。

四个方法的目标都换成论文的平均跳数 J，原方法之外的每处改动都在代码里用 [Dn] 标出。`静态/b3ep/q22run.py` 读 J2 的调参结果（`1_环境与测试集/数据/Q21_同类约束分簇对比/tuned.json`）。

## 动态维护

| 论文中的名字 | 运行名 | 文件 | 说明 |
|---|---|---|---|
| DSWCA | O1 | `动态/methods.py`，核心在 `bhcm/baselines_bounded.py` | 自己的起始分簇和维护规则 |
| CWCA | O2 | `动态/methods.py`，核心在 `bhcm/baselines_native.py` | 同上 |
| FWCA | O3 | `动态/methods.py`，核心在 `bhcm/baselines_native.py` | 同上 |
| VMaSC-A | V | `动态/vmasc.py` | 多跳分簇的状态机，按论文对齐 |
| 同起点对手 | O1s、O2s、O3s、Vs | `动态/samestart.py` | 四个对手从本文的起始分簇出发，维护规则不变 |
| 局部规则基线 LRc | LRc | `动态/localrule.py` | 遵守三条约束的局部规则，依次是换头、裁剪大簇、处理小簇、加入，以及可选的新建簇 |
| 短预算整图重分 R-s | Rf64 | `动态/multisite_q44.py`（`repair='R'`） | 每拍在实际图上整图重分一次，用算法 1 计数版的短预算 |
| 定时重分 | Rp10、Rp30 | `动态/multisite_q44p.py` | 每 10 秒或 30 秒整图重分一次 |
| 不维护 R0 | R0 | `动态/multisite_q47.py`（修复关闭） | 起始分簇不再改动，只在簇头失效时重选簇头 |

整图重分用的分簇程序是本文算法 1 的计数版（`3_本文方法/动态/r0.py`）。`multisite_q47.py` 是本文控制器的上一版，这里只在修复关闭时用作 R0。
