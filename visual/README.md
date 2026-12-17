# ManiSkill3 论文可视化

论文绘图代码、共享样式、配置和产物统一放在本目录。四个模块分别为观测构建、视角对照、B/D t-SNE、RGB动作生成；原有多机位和SA1/SA2覆盖图仍保留。

最新七机位图片见 [2026-12-17v2/report.md](outputs/2026-12-17v2/report.md)，历史单机位版仍保留。跨仿真复用提示词见 [paint.md](paint.md)。

## 结构与入口

```text
visual/
  cli.py、run.sh          统一入口与本机运行环境
  configs/paper_v2.json   四任务、七机位、模型、取样和正文候选配置
  shared/                样式、CloudFrame、相机投影、交互选帧
  observation/           同帧原始点云、FPS、部分/全部矢量
  projection/            视角对照、多机位布置与SA覆盖
  tsne/                  特征采集、单组绘图、B/D组合
  action_flow/           采样记录、RGB点图、三维诊断
  paper/                 图集构建、清单、报告和核验
  tools/                 历史预览重绘和检查
  tests/                 坐标、取样、特征路径检查
  fonts/                 可选字体文件
  outputs/               图片、缓存和报告（Git忽略）
```

旧的pointcloud.py、coverage.py、common.py、style.py、restyle.py、review.py、test_visual.py保留为兼容入口，实际实现位于上述模块，共用一份逻辑。

从项目根目录运行：

```bash
bash visual/run.sh --help
bash visual/run.sh paper --config visual/configs/paper_v2.json \
  --output-dir visual/outputs/2026-12-17v2 --device cpu --resume
bash visual/run.sh check --input-dir visual/outputs/2026-12-17v2
```

首次安装依赖使用 `bash visual/setup_env.sh`。run.sh使用.runtime/visual-venv、CPU PhysX、Mesa软件Vulkan和本地资产。模型采集可选择 `--device cuda:0`；本轮使用CPU。训练、数据集、权重和原始推理算法保持原有逻辑。

paper默认使用paper_v2.json，输出当天的outputs/YYYY-MM-DDv2；也支持显式指定v1配置。非空目录需要--resume，复用完成缓存和图片，不混用配置。--tasks pickcube pullcube可分批完成，全部完成后自动核验。v2复用v1的数值缓存并核对SHA-256，全部论文图片按指定字体重绘。旧输出保留。

## 四类论文图

| 模块 | 每任务独立图 | 组合布局 | 命令 |
| --- | --- | --- | --- |
| 01_observation | 原始点云、FPS512、32矢量叠加、全部512矢量 | 2×2 | pointcloud |
| 02_projection | C0-C5和Corner各含采集视角点云、三维点云、采集视角矢量、三维矢量，另加机位布置 | 每机位2×2 | multiview |
| 03_tsne | B/D各含来源、环境步时段、末局成败 | 两行三列 | tsne-collect、tsne-compare |
| 04_action_flow | 第0/5/10次采样状态映射到当前RGB | 一行三列 | flow-collect、flow-rgb |

四任务为PickCube、PickSingleYCB（固定sugar box）、PullCube、LiftPegUpright。v2共40组组合图、164幅独立子图、4张机位布置图，即208对PNG/PDF。tasks/是完整图集，paper_main/是8组正文候选，appendix/是其余32组组合图及4张布置图的原尺寸副本。figure_index.csv逐项索引，manifest.json保留来源，checks.json记录核验。

专家固定episode 0，取首次交互前一帧：推拉为物体XY首次平移至少1 cm，其余为首次抓取。无事件则明确记录最近TCP距离回退。模块1与模块2的C0使用同点和矢量；其余机位在同一冻结状态下独立成像和采样，七机位及模块1统一展示范围和色标。

C1/C2相对C0世界Z−/+0.10 m，C3/C4为世界X−/+0.10 m，C5为世界Y+0.10 m，五机位保持C0朝向；Corner使用原覆盖实验的任务特定位姿及朝向。采集核对C0逐点复现、全部机位物理状态指纹、TCP、相机实际位置与像素投影。机位参数直接读取原sampling_plan.json。

t-SNE使用配对10条训练专家、3个完整闭环初态10000–10002，噪声seed42、抽样seed0、perplexity30；同组共用坐标，B/D独立嵌入，零样本类别标(0)，检查点步数逐图标注。独立二维坐标和不同特征尺度不能用于定量比较编码器优劣。3局是可视化取样，不代替正式成功率评测。

动作图取D组同一固定评测场景的真实决策。t=0/0.5/1是归一化进度，对应实际求解时间约0.010/0.505/1.000。RGB只显示离散目标点和当前末端星形，图例只有“目标轨迹”“当前末端”；无点间连线、更新箭头或实际轨迹。目标点是控制器尺度下的理想平移目标。见 [动作模块说明](action_flow/README.md)。

## 单模块使用

已缓存数据可直接重绘到新目录：

```bash
bash visual/run.sh pointcloud \
  --frame-data visual/outputs/2026-12-17v1/cache/observations/pickcube/frame.npz \
  --no-html --output-dir visual/outputs/pickcube-cloud-redraw
bash visual/run.sh views \
  --frame-data visual/outputs/2026-12-17v1/cache/observations/pickcube/frame.npz \
  --output-dir visual/outputs/pickcube-views-redraw
bash visual/run.sh multiview \
  --frame-data visual/outputs/2026-12-17v2/cache/observations/pickcube/frame.npz \
  --cache-dir visual/outputs/2026-12-17v2/cache/projection/pickcube \
  --output-dir visual/outputs/pickcube-seven-views-redraw
bash visual/run.sh tsne-compare \
  --input-dir visual/outputs/2026-12-17v1/cache/tsne/pickcube \
  --output-dir visual/outputs/pickcube-tsne-redraw
bash visual/run.sh flow-rgb \
  --input-dir visual/outputs/2026-12-17v1/cache/action_flow/pickcube \
  --output-dir visual/outputs/pickcube-rgb-redraw
```

pointcloud也支持--dataset、--episode、--frame直接读取专家，--raw-source定位迁移后的raw状态；在线重放核验state/XYZ/distance。--export-ply导出PLY，--no-html关闭默认交互图。

```bash
bash visual/run.sh tsne-collect \
  --training-root .runtime/flow_dp3/pickcube-ablation-001/runs \
  --task PickCube-v1 --groups B D --checkpoint best_success \
  --expert-episodes 10 --episodes 3 --eval-seed 10000 --policy-seed 42 \
  --random-seed 0 --batch-size 4 --device cpu \
  --output-dir visual/outputs/pickcube-tsne-new
```

tsne-plot保留单组三栏及多perplexity诊断；tsne-compare生成B/D组合。完整特征、样本CSV、初态指纹、真实动作和原空间近邻统计均保留。flow-collect的参数与记录含义见动作模块说明；flow-plot保留早期三维诊断，论文默认使用flow-rgb。

多机位、布置图和SA覆盖仍可使用：

```bash
bash visual/run.sh coverage \
  --experiment .runtime/flow_dp3/maniskill-pointcloud-coverage-20261123 \
  --task PickCube-v1 --episode 58 --frame 52 \
  --output-dir visual/outputs/pickcube-coverage-new
```

输出各机位点云/矢量、paired_views、camera_positions、sa_coverage_C0及可回溯SA索引。--cameras C0 C1 Corner选择机位，--html追加交互图。历史预览仍支持restyle与review命令。

## 字体与最终尺寸

共享设置见 [shared/style.py](shared/style.py)，学院审查表依据见 [THESIS_FIGURES.md](THESIS_FIGURES.md)。默认宽154 mm、10.5 pt、PNG 300 dpi，另有PDF。色条右侧，三维Z轴左侧，轴名距刻度外侧2 pt，图例与分图题在下方。

指定字体已下载到fonts/并由绘图进程自动注册：SimSun 5.16和Times New Roman 2.82。v2明确要求指定字体，并核验每个PDF实际嵌入SimSun与TimesNewRoman。来源和SHA-256见[字体记录](fonts/manifest.json)。v1保留替代字体历史预览。每组manifest记录实际字体，字体二进制不进入Git。

确定论文最终图宽后，用 `--width-mm 140 --font-size 10.5` 重新排版到新目录，明确采用小五时可用9 pt。Word整体缩小与缩放带文字位图拼版会改变字号，PDF也一样。paper --resume保留已完成图片；改尺寸应新建版本或单模块重绘。

## 核验

```bash
bash visual/run.sh test_visual.py -v
bash visual/run.sh action_flow/test_trace.py -v
bash visual/run.sh check --input-dir visual/outputs/2026-12-17v2
```

检查坐标/矢量、采样、特征路径、配对初态、预测输出及RNG一致、采样时冻结状态、RGB标定、图例边界、图幅/DPI、完整数量和链接。源代码与文档受Git管理，outputs及生成缓存保持忽略。
