# 中文入门

`just_etc` 是上海交通大学光谱望远镜（JUST）的曝光时间计算器（ETC）Python 包，内置 Numba 加速物理引擎、冷湖 4300 m 参考与动态天空模型、一维正向 LSF 模拟、实时曝光建议器、命令行工具以及 40 条示例 FITS 光谱模板。

## 安装和运行

在科研计算环境中执行：

```sh
git clone https://github.com/JUST-MOS/just_etc.git
cd just_etc
python -m pip install .
just-etc --help
just-etc --mag 21.5 --texp 900 --nexp 4 --target point
```

`--texp` 为单次曝光时间（秒），上述示例总曝光为 3600 s，输出为每像元信噪比（S/N）。
`--target point` 仅指定点源空间轮廓，默认 SED 仍是星暴星系模板；模拟恒星时请通过 `--template` 提供对应恒星光谱。首次运行时 Numba 需要编译数值核，耗时稍长。

### 常用新选项

- **天空背景**：默认采用冷湖 4300 m 暗夜参考天空（`--sky-model lenghu-dark`）；半月参考使用 `--sky-model lenghu-half-moon`；需要随天顶距、月相/月距、水汽（PWV）或气辉动态计算时，使用 `--sky-model lenghu-dynamic`（详见 [冷湖天空模型说明](lenghu_sky.md)）。
- **一维仪器 LSF 模拟**：对未经过仪器展宽的输入源谱，可显式指定 `--spectral-model just_lsf`（Python 中传 `spectral_model="just_lsf"`）开启亚像元积分、理论光学 LSF 卷积与 DESI DIA 格式分辨率矩阵输出。

Python 基本调用示例：

```python
from just_etc import JUSTExposureTimeCalculator, load_template, normalize_to_mag

wave, flux = load_template("galaxy/elliptical_001.fits")
flux, scale = normalize_to_mag(wave, flux, target_mag=21.5, band="r")
etc = JUSTExposureTimeCalculator(calc_mode="fast")
result = etc.compute_snr(wave, flux, t_exp=900, n_exp=4)
```

模板、天空表和默认 `spec.dat` 均随包安装，可在任意工作目录下直接调用。输入波长单位为 Å，流量密度为 erg s⁻¹ cm⁻² Å⁻¹；曝光时间求解器的参考波长单位为 nm。注意 `normalize_to_mag` 使用近似波段窗口，不等同于真实滤光片响应曲线的合成测光。

## 开发、实时建议与验证

- **开发安装与测试**：`python -m pip install -e '.[test]'`，随后运行 `python -m pytest py/just_etc/test`。
- **实时曝光预测**：详见 [实时曝光预测与观测指南](realtime_observing_zh.md) 及示例脚本 `examples/advise_exposure.py`。
- **科研示例**：位于 `examples/`，默认将输出写入当前目录下的 `output/`。
- **延伸文档**：[API 与物理约定](usage.md)、[冷湖天空模型](lenghu_sky.md)、[2026-12 验证总览](validation_summary_20261213.md)、[更新日志](../CHANGELOG.md) 以及 [Git 维护说明](development.md)。
