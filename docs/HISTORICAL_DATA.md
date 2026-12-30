# Reading the historical data

All counts below refer to the preserved runs. The archive labels a missing observation separately from a measured zero.

| Record | Available information | How to use it |
| --- | --- | --- |
| Static same-cutoff diagnostic | 27 unavailable readings. Twelve lacked a replayable stop and 15 were limited by clock resolution. | Keep them missing and report the count of available pairs. These are diagnostic readings, not 27 lost instances. |
| Early Rp10 logs | 48 runs with 1,861 task launches. Run totals are available. The timestamps needed for individual task durations were not saved. | See `historical_rp10_missing.csv` in the first-revision archive. Do not impute a duration for each task from a run total. For corrected timing fields, use `R1_P0_本地补实验_20261221/local_units_corrected.csv`. Table 6 uses the original policy in `R1_本地补充实验_20261221/timing.csv`. |
| Migration trade-off in Figure 6 | In `q65.json`, `B.break_even` stores the historical sign convention. `break_even_note` gives the conversion. | The crossing for TRrs versus Rf64 under equally weighted M2 sizes is about +0.057795 s, displayed as 0.058 s. The plot script already converts the sign. Do not negate its output again. |
| R2 rebuild status | 322 launches, 319 settled tasks. Of the latter, 175 were fully accepted, 22 partly accepted and 122 rejected. | Historical `installed` counts settled tasks. Count only 197 as changes in membership. See `R2_六法严格闭环/audit/feedback/tr_rebuild_metadata_*`. |

The 60 initial cases of the strict six-method comparison are part of the total of 522 cases. The other 462 are additional cases. The 3,132 method logs belong to this comparison. See [the parameter map](PARAMETERS.md) and [verification instructions](../VERIFY.md).
