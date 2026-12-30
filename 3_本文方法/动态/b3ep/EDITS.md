# b3ep 文本复制的改动清单

`b3ep_build.py` 从原文件按顶层节点逐字复制（见各模块首行注释的来源和节点名），之后只做下表的改动。`tests/test_b3ep_copy.py` 用语法树逐个比对，表中以外的节点和方法必须与原文相同。所有改动都只为把按 CPU 时间或墙钟停止的地方改成按次数停止（方案第 5 节"R0 的计数版"），算法步骤本身不变。

| 编号 | 模块与位置 | 原来 | 现在 | 方案对应 |
|---|---|---|---|---|
| E1 | `a4_improve.multistart_sched` | 20 秒墙钟阶段（`q20lib._WallStop`，读 `perf_counter`）和尝试次数上限两者先到者停 | 只按尝试次数上限 `A4_ATTEMPTS[N]` 停（新类 `_CountStop`）。原代码局部移动里的 `deadline - 1` 检查在 B3E+ 中 deadline 为无穷，从不触发，一并去掉 | 方案只列了三处，这是第四处，见报告"方案缺口" |
| E2 | `improve4.Arm.action_a` | 第一行检查 `self.used() >= CPU_CAP`（30 秒） | 去掉这一检查，只留"已到下界就不做"。`Arm.capped` 与 `Arm.action_b` 不复制（前者被 W2Arm 覆盖，后者 B3E+ 不用） | 第五处，见报告"方案缺口" |
| — | `ils.IlsArm.capped`、`step3.Step3Arm.solve` | 含 CPU 上限 | 不复制（被 W2Arm 覆盖或 B3E+ 不调用） | — |
| E3 | `q23run.fallback_j2init`（W1a） | J2 初始划分，CPU 预算 left | J2 计数版（`j2_count.J2Count`），全图合计最多 A1 次初始划分，记录是否用满 | 方案表第 1 行 |
| E4 | `q23run.fallback_own`（W1c） | 重试到 CPU 预算用完；单连通块时用常量 N（Q23 固定 400） | 最多 A2 次重试，记录是否用满；单连通块时用图的实际人数 | 方案表第 2 行 |
| E5 | `q23run.start` | kind 取 W1a、W1c、W1b 之一，B3E+ 只用 W1a | 先 W1a（上限 A1），W1a 得不到合格划分时再 W1c（上限 A2）。W1a 成功时与原 B3E+ 完全相同 | 方案表同时列了 W1a 和 W1c，原 B3E+ 只有 W1a，按串联理解，见 deviations.md D-12 |
| E6 | `q23run.W2Arm.capped` | `used() >= S.CPU_CAP` 或树重切次数达到 call_cap | 只按树重切次数 T（call_cap）停 | 方案表第 3 行 |
| E7 | `q23run.search` | 无 | 加"连续 m 轮（一轮 = 一次扰动加一次局部搜索）最好 J 没有严格下降即停"，记录停止原因（floor、T、shake_failed、m）；`arm_cls` 参数只供单元测试换回原 CPU 停止 | 方案表第 3 行的新规则 |
| — | `q21run.resolve` | — | 补复制（`q22run.j2_params` 要用），未改 | — |

起点的 A4 尝试次数仍按 `row['N']` 查表（R0 中 row N 取单元的 N，即 100、200 或 400），子图人数小于 N 时也如此。
