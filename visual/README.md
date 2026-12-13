# ManiSkill3 可视化

前三个模块对应参考项目 introduce.md 第10章，另提供Flow Matching动作轨迹生成可视化。使用ManiSkill3的专家HDF5、FlowDP3 checkpoint和相机覆盖记录，脚本及输出都放在visual/下。

| 模块 | 入口 | 输入 | 输出 |
| --- | --- | --- | --- |
| 单帧点云与末端矢量 | pointcloud.py | 专家 HDF5 和对应 raw HDF5，或缓存 frame.npz | 原始点云、FPS、32 条矢量叠加、512 条纯矢量，PNG、PDF、交互 HTML 和 PLY |
| t-SNE 编码特征 | tsne/collect.py、tsne/plot.py | 模型和训练专家数据，真实闭环观测 | 64 维特征、样本索引、动作、三栏分布图和原空间距离统计 |
| 相机与 SA1/SA2 | coverage.py | 已完成的同状态多机位覆盖实验 | 七机位四联图、采集视角与三维视角配图、机位图、SA 覆盖图 |
| Flow Matching动作生成 | action_flow/collect.py、action_flow/plot.py | 正式模型、同一次预测的真实采样过程 | 初始噪声/中间态/最终动作三图、三联图、推理缓存和实际8步TCP轨迹 |

## 环境与检查样例

从项目根目录运行。run.sh 使用 .runtime/visual-venv，复用本地 ROCm 主环境和已有资产，并设置 CPU PhysX、Mesa 软件 Vulkan 和单线程计算环境。首次部署依赖可运行下面的命令。

~~~bash
bash visual/setup_env.sh
~~~

本机的预览输出在 [outputs/pickcube-v1-preview-20261130](outputs/pickcube-v1-preview-20261130/)。从 [检查报告](outputs/pickcube-v1-preview-20261130/report.md) 进入三个模块的图和核验记录。

三个模块已按学院格式审查表第15项调整为白底、中文标注、下置分图题和“名称/单位”坐标。静态图原生宽154 mm，PNG为300 dpi，图内文字统一10.5 pt。字体优先使用宋体与Times New Roman；当前本机与参考项目一样使用Noto Serif CJK SC及Liberation Serif作为替代，严格字体要求尚需补齐对应字体。具体条目、字体配置和论文排版事项见 [论文插图格式](THESIS_FIGURES.md)。

所有距离色条统一竖直放在整幅图的右侧。默认三维展示方位角改为-135度，使Z轴的轴线和刻度位于左侧，Y轴位于底部左侧，X轴位于底部右侧；静态图和HTML初始视角保持对应。更新仅改变展示角度，原始XYZ、距离、相机标定和采集视角的投影保持一致。

静态三维图的轴名跟随实际轴线投影定位，在对应刻度文字外侧留2 pt间距；X/Y轴名横排，Z轴名在左侧竖排。单图、四联图、SA三联图和相机布置图共用此规则，缩放坐标框或更换图幅后会重新定位。导出时检查轴名不与刻度重叠，也不超出图片边界。

已有样例可直接从缓存重绘，保留原数值文件与t-SNE二维坐标；脚本替换图前会备份旧目录。

~~~bash
bash visual/run.sh restyle.py \
    --input-dir visual/outputs/pickcube-v1-preview-20261130
bash visual/run.sh review.py \
    --input-dir visual/outputs/pickcube-v1-preview-20261130
~~~

## 1. 单帧点云与末端矢量

以下选取 PickCube-v1 的第 58 条已准备示范、第 52 帧。episode 和 frame 从 0 开始。四张图来自同一帧，坐标以机器人基座为原点，距离单位为米。原始点云通过已保存的 EE 动作重放后获取，采样点使用数据集中的独立 XYZ，并逐点核对重放结果。

~~~bash
bash visual/run.sh pointcloud.py \
    --dataset .runtime/flow_dp3/pickcube-ablation-001/demos.h5 \
    --episode 58 --frame 52 --vectors 32 --export-ply \
    --output-dir visual/outputs/pickcube-pointcloud-review
~~~

| 文件 | 内容 |
| --- | --- |
| 01_raw.png、01_raw.pdf、01_raw.html | 有效点过滤之后、crop 和预采样之前的原始点云 |
| 02_fps.* | 数据集保存的 512 点 |
| 03_overlay.* | 512 点、同帧 TCP 和 32 条等距离排序间隔抽取的矢量 |
| 04_vectors.* | TCP 到全部 512 个点的真实长度矢量 |
| comparison.png、comparison.pdf | 相同展示视角、相同坐标范围的 2×2 图 |
| frame.npz | 原始点、采样点、TCP、距离、像素索引和标定，用于直接重绘 |
| camera.json | 三维展示的 elev、azim、坐标范围和 HTML 初始视角 |
| manifest.json | 数据源、帧号、点数、显示范围内点数、矢量索引和逐点核验误差 |
| raw.ply、fps.ply | 带 --export-ply 时导出的基座系 XYZ |

交互 HTML 支持旋转、缩放和读取点坐标，使用同目录内的 plotly.min.js。复制 HTML 时一并保留该文件。--no-html 只导出静态图，--dpi 控制 PNG 分辨率，--vectors 控制叠加图的线段数量。纯矢量图始终展示全部采样点对应的矢量。

已缓存的帧可以直接在 CPU 上重绘。--display-camera 可以引用先前保存的 camera.json，使不同数据共用展示范围。修改 camera.json 的 limits 可查看更多原始背景，manifest.json 同时记录全体原始点数和展示范围内的点数。

~~~bash
bash visual/run.sh pointcloud.py \
    --frame-data visual/outputs/pickcube-v1-preview-20261130/pointcloud/frame.npz \
    --display-camera visual/outputs/pickcube-v1-preview-20261130/pointcloud/camera.json \
    --output-dir visual/outputs/pickcube-pointcloud-redraw
~~~

更换任务时设置对应的 --dataset。原数据迁移后可用 --raw-source 指定原始 raw HDF5。脚本用数据集元数据定位 raw 轨迹，恢复其初态并执行 EE 动作。到选中帧时核对 state、pointcloud_xyz、pointcloud_distance，随后生成四图。

## 2. t-SNE 点云编码特征

采集在同一个模型内对比训练专家和闭环推理。取 distance_encoder.output_projection 的 64 维输出，每个决策时刻使用观测窗口最新一帧。该位置对应参考项目中与状态拼接之前的点云条件特征。

专家轨迹按 checkpoint 的 seed 和 val_ratio 重建实际训练划分，并以模型 n_action_steps 为间隔取观测。首次采集将同一观测分别送入离线 condition 和真实 predict_action，核对点云编码向量。闭环端直接记录策略预测时的编码输出，并调用原 rollout_policy 完成每局原任务步数。

~~~bash
bash visual/run.sh tsne/collect.py \
    --training-root .runtime/flow_dp3/pickcube-ablation-001/runs \
    --task PickCube-v1 --groups D --train-seed 42 --checkpoint last \
    --expert-episodes 20 --episodes 5 --eval-seed 10000 \
    --device cuda:0 --output-dir visual/outputs/pickcube-tsne-review

bash visual/run.sh tsne/plot.py \
    --input-dir visual/outputs/pickcube-tsne-review \
    --perplexity 30 15 50
~~~

--device cpu 可用于 CPU 推理。采集默认选 EMA，--raw-weights 选择原模型。--expert-episodes 0 使用全部训练专家，正整数则用 --random-seed 确定性抽取相应数量。--batch-size 仅控制离线专家特征提取。

--checkpoint 支持 last 和 best_success，--checkpoint-file 可指定单组的任意 checkpoint。默认从 checkpoint 旁的 run.json 找到数据路径，--data-path 可指定迁移后的同一份数据，SHA-256 必须与 checkpoint 一致。

四组对比使用 --groups A B C D，模型依次加载。采集检查四组的专家帧列表、数据指纹、任务和评测初态一致。last 模式还要求相同训练步数，best_success 模式在元数据中分别记录各组实际步数。

| 文件 | 内容 |
| --- | --- |
| D/features.npz | N×64 的 float32 特征 |
| D/samples.csv | 每行向量的来源、专家 HDF5 帧或闭环 episode/step/seed、末局与曾经成功标记 |
| D/run.json | 模型指纹、步数、EMA/原权重、提取误差、专家划分及闭环结果 |
| D/initial_states.json | 闭环重置初态和指纹，支持多组配对核验 |
| D/predicted_actions.h5 | 各决策时刻预测动作块、实际执行动作及首次策略输入 |
| figures/D_p30.png、.pdf、.svg | 来源、环境步时段、末局成败三个视图 |
| figures/embedding.csv | t-SNE 二维坐标和对应原始样本索引 |
| figures/distance_summary.csv | 全部 64 维样本到同一时段专家的近邻距离统计 |
| figures/manifest.json | 平衡抽样数量、perplexity、随机种子和近邻设置 |

绘图在每组内部将专家与闭环样本一起拟合 t-SNE。按相同环境步数对两个来源等量抽样，三个视图共用二维坐标。Early/Middle/Late 依据原任务步数上限的三等分定义。原空间距离使用同一时段的 k 个最近专家，专家参照排除自身整条轨迹，k 默认 5。样本不够的时段在 CSV 中记录有效数量为 0。

每个子图的图例横向居中放在坐标轴下方的独立一行，分图题位于图例下方。导出时核对图例与散点区、坐标文字和分图题的边界，避免重叠；manifest.json中的figure_layouts记录各图例的位置。

已有 features.npz 和 samples.csv 时只需执行 plot.py。输出目录必须为空，重新绘图时可用 --output-dir 指定新目录。二维图用于展示局部结构，距离统计和闭环成败可共同解释分布。

## 3. 相机位置与 SA1/SA2

本模块直接读取 2026-11-23 的覆盖实验原始记录、采样点和 frame_metrics.csv，并核对关键点计数。选择的 episode 使用覆盖 HDF5 中 ep_XXXXX 对应的专家 episode ID。

~~~bash
bash visual/run.sh coverage.py \
    --experiment .runtime/flow_dp3/maniskill-pointcloud-coverage-20261123 \
    --task PickCube-v1 --episode 58 --frame 52 \
    --output-dir visual/outputs/pickcube-coverage-review
~~~

默认绘制记录中的全部机位。--cameras C0 C1 Corner 可选择部分机位，C0 的 SA 图始终生成。省略 --episode 和 --frame 时选择首条覆盖轨迹及其接触事件帧。其他帧号可从 formal/<任务>.h5 中的 ep_XXXXX/f_XXXX 查阅。

| 文件 | 内容 |
| --- | --- |
| C0/ 至 Corner/ 的 01_raw、02_fps、03_overlay、04_vectors | 各机位的 PNG 和 PDF 四图，--html 可追加可旋转预览 |
| 各相机 comparison.png、.pdf | 同机位四联图，七机位共用展示角度、坐标范围和距离色标 |
| 各相机 paired_views.png、.pdf | 左列为采集机位，右列为统一三维展示视角，上排为原始点，下排为同一批 512 点和 32 条矢量 |
| camera_positions.png、.pdf | 相机实测世界位置、朝向和当前操作物体 |
| sa_coverage_C0.png、.pdf | FPS 输入、SA1 和 SA2，灰点为输入，蓝色空心圈为中心，红点为可回溯的关键部位点 |
| sa_indices_C0.npz | 原实现的中心、有效邻居、mask 和输入覆盖布尔数组 |
| manifest.json | 实测标定、投影误差、关键点覆盖、半径、中心与邻居数 |

采集视角的原始点使用记录的像素索引定位，叠加图使用实测内外参重投影。SAPIEN 保存的 position 纹理具有毫米量化，几何重投影与像素中心可存在亚像素差异。原始记录中相机深度非正的点单独计数为 unprojectable_raw_points，原始 XYZ 仍在 frame.npz 中保留，三维展示范围由 camera.json 决定。

SA 使用项目的 farthest_point_indices 和 ball_query_indices。覆盖先追踪 SA1 的有效邻居及直接使用的中心，再沿 SA2 邻居回溯到同一批 512 点，并按输入索引去重。图中中心数量和关键点覆盖分别记录。PickCube 当前半径为 0.05/0.12 m，中心 128/32，邻居上限 32/32，实际参数从对应实验行读取。

## 4. Flow Matching动作轨迹生成

同一次真实10步推理取第0/5/10次更新后的状态，三图分别对应t=0.010/0.505/1.000。共享同一观测、场景、视角和坐标范围；默认使用EMA，完整记录16步预测，主图突出实际执行的8步。

~~~bash
bash visual/run.sh action_flow/collect.py \
    --checkpoint .runtime/flow_dp3/pickcube-ablation-001/runs/D/seed_42/best_success.pt \
    --device cpu --scene-seed 2003 --policy-seed 42 --decision-step 24 \
    --output-dir visual/outputs/pickcube-action-flow-20261213
bash visual/run.sh action_flow/plot.py \
    --input-dir visual/outputs/pickcube-action-flow-20261213
~~~

彩线为动作平移部分的理想累计目标轨迹，最终图另叠加真实执行8步的TCP轨迹。细箭头表示相邻推理状态的投影更新，完整高维速度场保存在缓存中。初始噪声原值、动作裁剪比例、控制器尺度和数值一致性均有记录。详细含义、换任务方法和产物见[action_flow/README.md](action_flow/README.md)。

## 核验

~~~bash
bash visual/run.sh test_visual.py -v
~~~

检查距离与 XYZ/TCP 同帧对齐、单位缩放、缓存往返、坐标投影、SA 路径计数、编码 hook 的最新帧选择、按步平衡抽样和专家整轨迹排除。真实样例的点云重放、CSV 计数和模型提取核验见检查报告。
