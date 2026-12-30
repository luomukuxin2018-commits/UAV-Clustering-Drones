# Third-party sources and excluded implementations

This snapshot omits the static comparison implementations for J1–J4, Greedy ReCom and the J2 count variant. J1 shares a module with J2–J4. We excluded the entire module, including the shared problem class, to keep the comparison code out of this distribution. These exclusions are a distribution choice. They do not imply that every cited project forbids redistribution.

The eleven paths below contain short notices written for this snapshot. They allow offline readers to import their dependencies. Calling an excluded method raises `NotImplementedError`. No substitute partition or solver is used. Some new runs of the authors’ own method also depend on these modules for component allocation or a fallback. A complete timed rerun requires the original adaptations. Simply installing an upstream package will not restore those adaptations.

The numerical outputs, controls, method names and [parameter map](PARAMETERS.md) remain available for independent analysis. Source hashes in the archived run metadata describe the original experiments. Use the repository checksum list to verify this distribution.

| Label | Algorithm and sources to consult | Provenance notes |
| --- | --- | --- |
| J1 | Fairmandering, Gurnee and Shmoys (2021) | Hierarchical sampling and a master selection problem adapted to the UAV objective |
| J2 | ReCom and short bursts, DeFord et al. (2021) and Cannon et al. (2023) | See [GerryChain v0.3.2](https://github.com/mggg/GerryChain/tree/v0.3.2) and its [BSD 3-Clause license](https://github.com/mggg/GerryChain/blob/v0.3.2/LICENSE) |
| J3 | Multilevel method, Swamy, King and Jacobson (2023) | [Upstream repository](https://github.com/rahul-swamy/Multi-Objective-Politically-Fair-Districting/tree/8bb9b231adfe79998054e1453860a4e7d3b7aa3d), revision `8bb9b231`. An explicit code license remains unconfirmed. |
| J4 | GSLO, Liu et al. (2022) | The implementation refers to [PRUC](https://github.com/Yongyi-Liu/PRUC), identified as GPL-3.0 upstream. The port is withheld. |
| G | Greedy ReCom, Dobbs, King and Jacobson (2023) | [Upstream repository](https://github.com/kierwynd/Flip_ReCom_LocalSearch/tree/5ca264401adb4ce3162e09b5d9c8e8910e116c59), revision `5ca26440`. An explicit code license remains unconfirmed. |

## Paths with notices in place of implementations

- `2_对比算法/bhcm/baselines_partition.py`
- `2_对比算法/静态/greedy_recom.py`
- `3_本文方法/动态/j2_count.py`
- `reproduction/代码文件/实验项目/BHCM_v10_实验/Q28_GreedyReCom对比/greedy_recom.py`
- `reproduction/代码文件/实验项目/BHCM_v10_实验/Q50_补充测试_对手加修复与部件消融/j2_count.py`
- `reproduction/代码文件/实验项目/BHCM_v10_实验/Q51_静态分簇最优差距与簇数敏感性/greedy_recom.py`
- `reproduction/代码文件/实验项目/BHCM_v10_实验/Q54_统一测试集补跑/j2_count.py`
- `reproduction/代码文件/实验项目/BHCM_v10_实验/Q54_统一测试集补跑/static/greedy_recom.py`
- `reproduction/代码文件/实验项目/BHCM_v10_实验/Q55_短预算重分与多跳对比/j2_count.py`
- `reproduction/代码文件/实验项目/BHCM_v10_实验/Q64_新测试批_补充对比/j2_count.py`
- `reproduction/代码文件/实验项目/BHCM_v10_实验/bhcm/baselines_partition.py`

## Other dependencies

The study's own implementations based on published descriptions of dynamic methods and its experiment infrastructure remain in the tree. The [method guide](../2_对比算法/README.md) lists their labels. NumPy, SciPy, psutil, HiGHS, Matplotlib, fonts and TeX are external dependencies. No separate software license is assigned by this snapshot.
