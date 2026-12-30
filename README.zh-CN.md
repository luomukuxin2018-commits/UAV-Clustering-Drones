# 无人机集群分簇与动态维护实验

**Clustering and Maintenance of UAV Swarms under Two-Sided Size Bounds and a Hop Limit**  
Xingyang Wang、Dong Yin、Jing Fu、Haoyang Li · *Drones*

[English](README.md) · [v1.0.0 发布页](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/releases/tag/v1.0.0) · [快速核验包，5.42 MiB](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/releases/download/v1.0.0/quick-check.zip) · [数据说明](docs/DATA.md)

在簇数固定的条件下，无人机不断移动时，怎样让每簇的无人机数量保持在规定范围内，同时让每架无人机在规定跳数内到达簇头？本仓库提供论文使用的初始分簇、动态维护、仿真实验与结果分析程序。例如，记录中的 `L5U10H2` 表示每簇有 5 至 10 架无人机，簇内成员到簇头最多经过 2 跳。

## 先选需要核验的内容

| 目标 | 下载内容 | 运行环境 |
| --- | --- | --- |
| 对照论文表 2 至表 7 和图 8 | 快速核验包，35 个文件，5.42 MiB | Python 3.10 及以上版本，仅用标准库 |
| 检查全部数据文件和 3,132 份正式日志 | 五个完整压缩包，共 171,167 个文件，约 3.70 GB，另附校验文件 | Python 3.10 及以上版本，仅用标准库 |
| 测试控制器和状态更新逻辑 | 源码及随附的小型测试样例 | Python 3.12 和 [依赖包](requirements.txt) |

## 1. 获取对应版本的代码

可以直接[下载 v1.0.0 源码](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/archive/refs/tags/v1.0.0.zip)，解压后在包含本文件的目录里打开终端。使用 Git 也可以运行以下命令。

```sh
git clone --branch v1.0.0 --depth 1 https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones.git
cd UAV-Clustering-Drones
```

以下命令都在源码根目录运行。实验数据单独存放在 [GitHub Releases](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/releases/tag/v1.0.0)，无需登录即可下载。下载脚本会逐个核对 [SHA-256 校验值](docs/downloads.sha256)。如果网络中断，重新运行相同命令即可跳过已经下载且校验通过的文件。

## 2. 快速核验论文数值

```sh
python -I -B -X utf8 tools/download_data.py --quick
python -I -B -X utf8 tools/validate_tables.py --assets ../quick --csv checked_values.csv
```

第一条命令将 [quick-check.zip](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/releases/download/v1.0.0/quick-check.zip) 下载到与源码目录同级的 `quick` 文件夹。第二条命令直接读取压缩包，不需要解压。

- **表 2 至表 7** 合计核对 597 个数值。生成的 `checked_values.csv` 逐项列出表号、行名、字段、论文校样值、计算值和核验结果。
- **图 8** 核对 160 个曲线点和 4 个柱形值，结果显示在终端。

末行出现 `All requested checks passed.` 表示本次检查全部通过。[核验说明](VERIFY.md) 列出了每张表的输入、数值精度和预期输出。快速核验包中的 35 个文件原样取自完整数据包，包含汇总表和部分仿真记录。核验过程使用已有记录，无需重新运行仿真。

## 3. 核对完整数据和日志

```sh
python -I -B -X utf8 tools/download_data.py --full
python -I -B -X utf8 tools/verify_assets.py --assets ../assets
python -I -B -X utf8 tools/validate_tables.py --assets ../assets --check-logs
```

第一条命令下载全套数据到 `../assets/`。第二条按清单校验 171,167 个文件。第三条核对论文数值，并检查 3,132 份正式日志的字节数、SHA-256 和 gzip 完整性。这些日志来自 **174 条轨迹 × 3 组约束 × 6 种方法**。

| 压缩包及包内文件校验清单 | 文件数 | 大小（MiB） | 主要内容 |
| --- | ---: | ---: | --- |
| [01-static.zip](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/releases/download/v1.0.0/01-static.zip) · [SHA-256](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/releases/download/v1.0.0/01-static.sha256) | 6,697 | 46.0 | 静态实例、分簇结果与精确求解记录 |
| [02-dynamic-main.zip](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/releases/download/v1.0.0/02-dynamic-main.zip) · [SHA-256](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/releases/download/v1.0.0/02-dynamic-main.sha256) | 53,439 | 642.4 | 移动轨迹、初始分簇和 7,830 次原策略运行记录 |
| [03-dynamic-additional.zip](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/releases/download/v1.0.0/03-dynamic-additional.zip) · [SHA-256](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/releases/download/v1.0.0/03-dynamic-additional.sha256) | 104,793 | 1,353.9 | 补充运动实验、动态方法对比和离线分析 |
| [04-r1.zip](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/releases/download/v1.0.0/04-r1.zip) · [SHA-256](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/releases/download/v1.0.0/04-r1.sha256) | 2,360 | 267.1 | 计时、遮挡、长时运行、敏感性与成员稳定性实验 |
| [05-r2.zip](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/releases/download/v1.0.0/05-r2.zip) · [SHA-256](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/releases/download/v1.0.0/05-r2.sha256) | 3,878 | 1,220.0 | 六种方法的闭环实验、运行日志、结果表及离线对比 |

**手动下载时**，把五个完整 ZIP 文件、各自的 `.sha256` 清单、[DATA.md](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/releases/download/v1.0.0/DATA.md) 和 [SHA256SUMS](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/releases/download/v1.0.0/SHA256SUMS) 一起放在 `assets` 中。快速核验包和完整包有 35 个同名文件，混放会触发重复路径检查。源码压缩包也请放在这两个数据目录之外。

```text
project/
├── UAV-Clustering-Drones/    # 源码目录，在这里运行命令
├── quick/                    # 仅放 quick-check.zip
└── assets/                   # 五个 ZIP、五个 .sha256、DATA.md 和 SHA256SUMS
```

如果要进一步分析，请在单独的工作副本里运行下列命令，将五包数据解压到同一个 `reproduction/` 目录。Windows 下建议使用较短的路径，保留中文文件名和目录结构。

```sh
python -I -B -X utf8 tools/verify_assets.py --assets ../assets --extract all
```

## 4. 查看和测试代码

| 目录 | 内容 |
| --- | --- |
| [1_环境与测试集](1_环境与测试集/README.md) | 实例与轨迹生成、指标计算和单例运行入口 |
| [2_对比算法](2_对比算法/README.md) | 动态对比方法、精确求解器和未分发实现的说明 |
| [3_本文方法](3_本文方法/README.md) | 初始分簇 B3E+、区域修复及触发重分 TRrs |
| [reproduction](reproduction/) | 保留实验时相对路径的批处理程序、绘图和分析脚本 |
| [scripts](scripts/) 和 [tools](tools/) | 源码测试、六种方法的汇总、数据下载和核验工具 |

在已激活的 Python 3.12 虚拟环境里运行以下命令。

```sh
python -m pip install -r requirements.txt
python -I -B -X utf8 scripts/check_source.py
```

脚本会核对 24 个存档源码文件和 8 个小型测试样例，运行 13 项测试。进一步操作见[复现指南](docs/REPRODUCE.md)、[实验参数与论文对应关系](docs/PARAMETERS.md)和[原始目录说明](docs/base-layout.zh.md)。

## 复现范围和注意事项

当前公开材料可以核对上述图表数值。仓库未分发静态对比方法 J1 至 J4、Greedy ReCom 和 J2 计数变体的实现。部分新仿真在分配连通分量或执行后备步骤时也需要这些模块。重新进行整套计时实验前，请查看[第三方实现与依赖说明](docs/THIRD_PARTY.md)。实际计算耗时会影响分簇方案生效的时刻，后续决策也可能随之变化。

[历史记录说明](docs/HISTORICAL_DATA.md)列出了缺失的诊断读数和早期计时字段。第二轮实验里共触发 322 次重分，其中 319 次结束，197 次实际改变了成员关系。读取历史字段 `installed` 时请注意这两个计数的区别。

引用本仓库时，建议注明论文题名、作者、版本 **v1.0.0** 和[固定版本链接](https://github.com/luomukuxin2018-commits/UAV-Clustering-Drones/releases/tag/v1.0.0)。
