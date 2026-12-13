# JUST 曝光建议指南的示例与输出

压缩包中的 `examples/` 存放命令行输入，`output/` 存放运行记录，`replay/` 存放两张科学图使用的数据。单独阅读输出不需要安装 JUST ETC。运行示例还需要本项目当前源码和 desi 环境，入口为仓库根目录的 `examples/advise_exposure.py`。

| 输入 | 对应的输出 |
|---|---|
| realtime_conditions.jsonl，默认参考条件，要求 S/N=5 | snr5.jsonl |
| 同一条件序列，使用 realtime_dark_reference.json，要求 180 个参考秒 | ref180.jsonl |
| reference180_events.jsonl，稳定条件，使用相同暗夜参考，要求 180 个参考秒 | reference180_output.jsonl。180 s 达标，182 s 外部关闸。 |
| 上一个输入的前两行，另设最长快门 120 s | shutter_limit_output.jsonl。开闸时报告 limit。 |

前两项是合成条件的演示。稳定条件的完整周期也属人工例子。回放 CSV 使用 DESI 相机相对变化驱动 JUST 模型，其中的 S/N 和等价参考秒均为模型计算。光谱提取、实测校准、实际快门控制未包含在这些文件里。

replay 目录中的 reference_180s_replay.csv 和 reference_180s_constant.csv 分别是变化条件和固定开闸条件下的 180 参考秒例子（r₀=19.5）。just_advice.csv 和 constant_opening_conditions.csv 对应 S/N=5 的例子（r₀=18.0）。模型条件与汇总在 design.json 及 just_replay_summary.json 中。导星与天空数据来自 DESI DR1 的 tile 20654、EXPID 88360。
