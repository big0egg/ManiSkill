# 当前版本与验证范围

## 2026-11-20：训练中闭环评测与成功率模型选择

FlowDP3训练默认每10000次优化器更新暂停并用当前EMA完整评测20局，固定验证场景与策略种子，完成后继续训练。独立evaluate入口复用同一评测逻辑，成功条件和任务时长保持原定义。

训练只写`last.pt`与`best_success.pt`；val loss继续记录但不再用于选checkpoint。新checkpoint记录评测协议、完成步数和最佳成功率，恢复时核对并沿用。评测异常保留恢复点且明确报告，不伪装成零成功率。

训练中的成功率与耗时写入同一个W&B训练run，`rollout/*`横轴为`global_step`；online实时上传，offline保留SDK记录供同步，本地JSONL始终保存。

本机验收：

- 49项回归测试通过，覆盖10k/20默认协议、完整轨迹统计、首次零分/同分选择、随机状态隔离、评测失败后在同一步重试，以及断点恢复。
- RX 7700 XT、FP32、batch size 2：烟雾网络真实评测20局，每局200步，生成首局201帧视频，随后恢复至第3步；独立evaluate入口也完成真实仿真。
- 完整主干`[512,1024,2048]`、512点、batch size 2完成“训练2步→完整评测1局→继续第3步”。PyTorch峰值allocated约5.86GiB、reserved约5.89GiB；整卡采样峰值约7.65GiB，包含桌面等占用，仅代表本次短流程。
- 真实GPU的“评测后恢复训练”和“不插入评测连续训练”在第3步的原始模型、EMA最大绝对差均为0，训练采样器及CPU/GPU随机状态一致；输出checkpoint仅last与best_success。
- 解码真实W&B离线文件，确认同一训练run在`global_step=2`记录20局的`rollout/success_end_rate`及`rollout/success_once_rate`。没有代登录或向云端上传，online路径需使用者登录后运行。
- 6个Python文件语法、文档中17段shell命令语法及diff空白检查通过。现有环境的huggingface-hub/click依赖冲突另见README第3.4节，本轮未调整依赖。

完整短流程记录见[.runtime/flow_dp3/training-rollout-validation-20261120-051416/validation.json](.runtime/flow_dp3/training-rollout-validation-20261120-051416/validation.json)。本次缩短触发间隔只验收流程，不代表正式10k/20或30k训练的收敛与成功率；未做多种子性能实验。模型、优化器更新、EMA公式、数据划分和仿真成功阈值保持原样。

## 2026-11-13：EE单控制与四组点云接口

按用户要求清理旧实验数据、权重、日志和报告。保留本机Python/ROCm/Mesa环境及依赖缓存。

策略移除joint及双分支录制，只保留各任务原有EE控制。PickCube采用7维末端位姿动作；其他任务保持各自7/4/3维动作。专家内部关节规划、关节状态观测和EE动作转换保留。

新增独立基座XYZ存储、统一表示构造、PointNet++ SSG编码器、C的同构XYZ变体，以及A/B/C/D配置、训练入口和v2 checkpoint契约。旧数据和权重不迁移。

接口与限制见[ABLATION.md](examples/baselines/flow_dp3/ABLATION.md)，运行命令见[introduce.md](introduce.md)。新验收产物位于`.runtime/flow_dp3/ablation-validation/`，仅用于验证接口、训练恢复和视频链路。

当前任务接口为PickCube、PushCube、StackCube、PegInsertionSide、DrawTriangle、LiftPegUpright、PlaceSphere、PullCube、PullCubeTool和固定糖盒PickSingleYCB，各自独立训练。任务已注册不等于正式性能已验证。其他任务的本机完整链路、完整模型长训练、多种子和正式成功率实验尚须执行。

本轮未修改仿真动力学、奖励、成功阈值、评估统计、损失、优化器、EMA、训练/验证划分或状态/动作归一化统计来源。
