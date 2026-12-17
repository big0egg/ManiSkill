# Flow Matching 动作轨迹生成

记录原始 `FlowDP3.predict_action()` 的采样过程，展示同一次预测的初始噪声、中间态和最终动作。训练入口、损失、模型结构及正式评估代码均不需要修改。

## 论文使用的RGB点图

当前论文图为RGB背景，三图显示归一化生成进度t=0、0.5、1，对应实际求解时间约0.010、0.505、1.000。只画8个理想目标圆点和当前末端星形，点间不连线，不显示推理更新或实际TCP轨迹；图例只有“目标轨迹”“当前末端”，右侧色条表示动作步。

```bash
bash visual/run.sh flow-rgb \
  --input-dir visual/outputs/2026-12-17v1/cache/action_flow/pickcube \
  --output-dir visual/outputs/pickcube-action-rgb-redraw
```

首次导出按保存的前缀动作恢复同一状态，核对输入和状态指纹。展示相机保持原位姿/FOV，以1024分辨率辅助渲染，原始256观测也保留；展示图不参与策略推理。已存RGB标定后可直接重绘。三图共享背景、标定和裁切范围，投影数组和核验记录随图保存。

四任务图集固定seed10000，按首次交互定位动作块，选帧独立于成功失败。见 [本轮报告](../outputs/2026-12-17v1/report.md)。以下是早期样例与保留的三维诊断功能，其连线和箭头不用于当前论文RGB图。

## 早期三维样例

```bash
bash visual/run.sh action_flow/collect.py \
    --checkpoint .runtime/flow_dp3/pickcube-ablation-001/runs/D/seed_42/best_success.pt \
    --device cpu --scene-seed 2003 --policy-seed 42 --decision-step 24 \
    --output-dir visual/outputs/pickcube-action-flow-20261213

bash visual/run.sh action_flow/plot.py \
    --input-dir visual/outputs/pickcube-action-flow-20261213
```

当前保留的 PickCube D 组 `best_success.pt` 来自第30,000步。第一版使用CPU，可改为`--device cuda:0`使用ROCm显卡。种子2003是既有正式末轮评估记录中的首个成功场景种子，用于展示一个定性案例；决策步24在生成图片前固定。一次8步动作块的执行结果不代表整局任务成功。

`--decision-step` 必须落在真实动作块边界，例如0、8、16、24。前缀由原策略真实闭环执行，保留实际最近两帧观测；首个决策按原运行器重复初始观测。此后冻结仿真，记录一次预测。每个采样阶段都共享同一观测和初始噪声。`--device cpu` 可使用CPU；实际设备会记录到manifest。默认EMA，`--raw-weights`选择原权重。

绘图可完全从缓存重做，不加载模型或仿真器：

```bash
bash visual/run.sh action_flow/plot.py \
    --input-dir visual/outputs/pickcube-action-flow-20261213 \
    --output-dir visual/outputs/pickcube-action-flow-redraw
```

已有图片时使用新的输出目录。采集入口同样拒绝覆盖非空目录。

## 三张图的含义

| 图 | 当前正式配置的采样位置 |
| --- | --- |
| 01_noise | 第0次更新前，t=0.010 |
| 02_midpoint | 第5次更新后，t=0.505 |
| 03_final | 第10次更新后，t=1.000 |

`t`为推理时间；色条表示未来控制步1–8。当前模型输出16步动作，实际切片为`[1:9]`，第0槽不能当作未来动作执行。完整16步×全部动作维数均保存。

主图的彩色连线是**理想平移目标轨迹**：逆训练动作归一化 → 按真实动作范围裁剪 → 按实际控制器尺度转换平移增量 → 从当前TCP累积。这依赖每一步到达上一目标的理想假设。末端控制器实际基于当前位姿反馈，旋转、IK、接触及动力学会影响真实轨迹。第一版支持基座系平移增量控制器；其他坐标语义明确报错。

最终图的粉色虚线是原动作块真实执行8步后的TCP轨迹，缓存也保存每一步实际控制器目标。姿态和夹爪动作完整记录，三维主图只展示平移部分。初始噪声可能超出动作边界，原始值及裁剪比例均保留。

细箭头是相邻采样状态在理想轨迹投影中的变化，初始图用0→1，中间图用5→6，最终图用9→10。它不表示执行先后，也不代表三维工作空间中任意位置的速度场。真正的高维动作速度张量保存在`velocity`字段。

所有采样状态直接取自原函数的网络输入，以及逆归一化前的最终状态。采集前后分别运行相同输入/随机状态下的原始预测，核对完整动作、执行动作块和随机状态推进。额外预测只用于校验；实际采样仍是10次网络调用。捕获结束或异常时均移除hook与临时方法包装。

默认放大统一的局部视野，以全部11个采样阶段的理想目标和真实TCP路径的并集确定范围，三图使用相同范围；背景点仅按此范围筛选显示。完整场景保留在缓存中，`plot.py --full-scene`可导出全场景视野。

## 产物

| 文件 | 内容 |
| --- | --- |
| 01_noise、02_midpoint、03_final 的PNG/PDF | 三张独立图，154 mm宽、PNG 300 dpi |
| comparison.png、comparison.pdf | 相同坐标范围和视角的三联图 |
| trace.npz | 11个归一化采样状态、10个速度张量、完整逆归一化动作、执行切片及裁剪后动作、理想轨迹、真实TCP/控制器目标、输入观测及CPU/CUDA随机状态 |
| decision_state.npz | 所选决策时刻的仿真物理/控制器状态字段 |
| manifest.json | checkpoint指纹、权重类型、任务契约、控制器尺度、种子、前缀/执行诊断及数值一致性检查 |
| plot_checks.json | 统一显示范围、原数据指纹、字号/布局及导出记录 |
| report.md | 图片预览、数值检查、映射含义与适用范围 |

白底、轴名间距、左侧Z轴、右侧色条和下方图例沿用visual统一设置。字体选择与缺失时的回退说明见上一级的`THESIS_FIGURES.md`。

## 检查

```bash
bash visual/run.sh action_flow/test_trace.py -v
```

检查调用真实采样方法的轻量速度网络：输出/RNG一致、11个状态与时间点、随机consistency采样、异常清理，以及执行切片/裁剪/物理尺度。正式模型采集与出图另做真实运行核验。
