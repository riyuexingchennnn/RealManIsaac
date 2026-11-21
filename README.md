# RealMan RM65 双臂模仿学习

本项目实现双 RM65 仿真任务的场景生成、专家示范采集、LeRobot 数据集导出、基础 Diffusion Policy 训练，以及三项双臂进阶任务。场景和动作接口按 20 Hz 控制，策略只接收俯视 RGB 图像与 14 维关节和夹爪状态。物体真值只用于专家控制和成功判定。

当前工作区已在 Ubuntu 24.04、Python 3.12、Isaac Sim 6.2.0、PyTorch 2.11.0+cu130 和 RTX 5070 Ti 上验证。作业说明基准为 Isaac Sim 6.0.1，复现实验时应记录实际使用的版本。仿真夹爪是教学用程序模型，不代表校准过的 RealMan 夹爪。

## 场景与任务

`prepare_robot.py` 从仓库内的 RealMan RM65 URDF 和网格生成带双指教学夹爪的 URDF。`isaac_env.py` 通过 Isaac Sim URDF importer 生成 USD 场景，显式启用 USD 的 PhysX `physics` 变体。提交目录包含场景包 `assets/generated/rm65_course_scene.usdz`，目标电脑也可从已包含的源 URDF 和网格重新生成场景。

基础任务 `sort` 要求左臂把红块放入左格，右臂把蓝块放入右格。进阶任务包括 `sync_sort`，两臂同步完成抓放；`central_stage`，两臂把各自物块放入中央托盘的前后格；`handoff_sort`，左臂把红块交给右臂，右臂再完成红块前右格与蓝块后右格的放置。每个任务的初始分布、自然语言指令、允许动作、成功与失败判据及超时定义见 `advanced_tasks.py`。

每个控制步包含 6 个 1/120 秒物理子步。关节目标以 rad 表示，夹爪开度归一化到 0–1。仿真关节使用位置驱动，碰撞与摩擦设置位于 `isaac_env.py`。成功要求物块完成规定的提升、落入对应目标区域、夹爪释放、物块稳定 0.5 秒且机械臂撤离。

## 环境准备

在项目根目录运行。`ISAAC_SIM` 指向已安装的 Isaac Sim 6.2.0 目录。

```bash
export ISAAC_SIM=/home/cmc/develop/isaac-sim-standalone-6.2.0-linux-x86_64
"$ISAAC_SIM/python.sh" prepare_robot.py
"$ISAAC_SIM/python.sh" -u run_task.py --mode view
"$ISAAC_SIM/python.sh" -u run_task.py --headless --no-rgb --mode hold --max-steps 2 --output outputs/smoke
```

新建隔离训练环境时，保留 Isaac Sim 自带的 CUDA PyTorch，并安装本项目训练依赖。不要把训练依赖装入 Isaac Sim 的 Python。

```bash
"$ISAAC_SIM/python.sh" -m venv --system-site-packages .venv_train
.venv_train/bin/python -m pip install -r requirements-learning.txt
.venv_train/bin/python check_learning_env.py
```

便携场景可用 Isaac Sim 打开 `assets/generated/rm65_course_scene.usdz`。从源码生成同一场景包可运行：

```bash
"$ISAAC_SIM/python.sh" prepare_robot.py
"$ISAAC_SIM/python.sh" -u run_task.py --headless --mode hold --no-rgb --max-steps 2 \
  --export-scene assets/generated/rm65_course_scene.usdz --output outputs/scene_smoke
```

外部 RM65 描述包来源和固定版本见 `assets/ros2_rm_robot.source.json`。LeRobot v0.6.0 源码位于 `third_party/lerobot/src`，来源记录见 `third_party/lerobot.source.json`。项目运行时从该源码导入，不需要安装 Hub 客户端。

## 基础数据与训练

先用少量种子验证专家，再用不与评测集重叠的种子采集。成功回合会保存压缩 NPZ。失败回合仍保留在 `results.json`，不写入示范文件。

```bash
"$ISAAC_SIM/python.sh" -u run_task.py --headless --mode expert --episodes 5 --seed 100 --output outputs/expert_check
"$ISAAC_SIM/python.sh" -u run_task.py --headless --mode expert --record --episodes 105 --seed 1000 --output outputs/demos_base
.venv_train/bin/python tools/merge_episodes.py --output datasets/raw_base_sort outputs/demos_base
.venv_train/bin/python tools/summarize_collection.py datasets/raw_base_sort
.venv_train/bin/python export_lerobot.py --input datasets/raw_base_sort --root datasets/course_sort --repo-id course/course_sort
```

合并工具拒绝覆盖目标目录、拒绝重复种子，并在映射表中保留源批次、原回合编号和成功状态。导出脚本检查图像、状态、动作的形状、帧率、有限值和非空回合，并将源文件路径写成项目相对路径。

基础策略使用 LeRobot Diffusion Policy。默认配置位于 `configs/train_dp.json`，包括 2 帧观察、16 步动作窗口、每次执行 8 步和 DDIM 20 步推理。

```bash
.venv_train/bin/python train.py --config_path=configs/train_dp.json \
  --dataset.root=datasets/course_sort \
  --dataset.repo_id=course/course_sort \
  --steps=2000 --output_dir=outputs/train/course_dp
```

## 进阶数据与策略

每项任务采集至少 50 条成功示范，批次种子与评测种子分开。同步任务和中央托盘任务各有 50 条成功示范。交接任务第一批 50 次尝试得到 41 条成功示范，第二批继续 20 次尝试后累计 61 条成功示范，失败记录保留在各批 `results.json`。

```bash
"$ISAAC_SIM/python.sh" -u run_task.py --headless --mode expert --task sync_sort --record --episodes 50 --seed 6000 --output outputs/adv_sync
"$ISAAC_SIM/python.sh" -u run_task.py --headless --mode expert --task central_stage --record --episodes 50 --seed 6100 --output outputs/adv_central
"$ISAAC_SIM/python.sh" -u run_task.py --headless --mode expert --task handoff_sort --record --episodes 50 --seed 6200 --output outputs/adv_handoff_seed6200
"$ISAAC_SIM/python.sh" -u run_task.py --headless --mode expert --task handoff_sort --record --episodes 20 --seed 6300 --output outputs/adv_handoff_seed6300
.venv_train/bin/python tools/merge_episodes.py --output datasets/raw_advanced/sync_sort outputs/adv_sync
.venv_train/bin/python tools/merge_episodes.py --output datasets/raw_advanced/central_stage outputs/adv_central
.venv_train/bin/python tools/merge_episodes.py --output datasets/raw_advanced/handoff_sort outputs/adv_handoff_seed6200 outputs/adv_handoff_seed6300
.venv_train/bin/python export_lerobot.py --input datasets/raw_advanced --root datasets/course_multitask --repo-id course/course_multitask
```

`train_multitask.py` 提供轻量级语言条件视觉动作策略 LCVA。图像卷积编码、状态编码和任务词嵌入共同预测 14 维动作。模型从头训练，没有加载预训练 VLA 权重。训练按任务均衡抽样，另外为三个进阶任务各训练一份 2,000 步 Diffusion Policy 对照检查点。

```bash
.venv_train/bin/python train_multitask.py --input datasets/raw_advanced \
  --output outputs/train/lcva_generalist --task all --steps 5000 --seed 42
.venv_train/bin/python train.py --config_path=configs/train_dp.json \
  --dataset.root=datasets/course_sync_sort --dataset.repo_id=course/sync_sort \
  --steps=2000 --output_dir=outputs/train/dp_sync_sort
```

三个进阶 Diffusion Policy 检查点分别对应 `datasets/course_sync_sort`、`datasets/course_central_stage` 和 `datasets/course_handoff_sort`。训练控制台日志与损失保存在 `outputs/experiment_logs/train_dp_<task>.log`。

## 评测

基础评测种子固定为 20000–20049，每个种子只运行一次。`serve_dp.py` 在训练环境加载检查点，仿真通过 `policy_client.py` 发送相机图像、关节状态和任务指令。

```bash
.venv_train/bin/python serve_dp.py --checkpoint outputs/train/course_dp/checkpoints/002000/pretrained_model
"$ISAAC_SIM/python.sh" -u run_task.py --headless --mode policy \
  --policy-plugin policy_client:create --episodes 50 --seed 20000 \
  --record-trajectories --no-snapshots \
  --output results/eval_course_dp
```

多任务模型使用同一检查点分别评测三个任务。设置 `REALMAN_DISABLE_TASK_TEXT=1` 可进行去任务指令消融。

```bash
REALMAN_GENERALIST_CHECKPOINT=outputs/train/lcva_generalist/model.pt \
  "$ISAAC_SIM/python.sh" -u run_task.py --headless --mode policy \
  --policy-plugin generalist_policy:create --task sync_sort --episodes 20 --seed 30000 \
  --record-trajectories --no-snapshots \
  --output results/lcva_full_sync_sort
```

三个进阶任务的同分布评测分别固定使用种子 30000、30100 和 30200。任务专用 DP、多任务 LCVA 和去指令消融复用各任务的同一组 20 个种子。分布外评测使用 `--distribution outer`，将方块放在训练区域外缘，并采用新种子。策略不使用专家纠偏。`results.json` 保存逐回合结果、错误、终态物体状态、关节位置和轨迹文件名。`--record-trajectories` 保存逐帧 RGB、状态及执行动作，失败轨迹不会进入示范数据集。

[提交目录中的视频](doc/2120260479_RM65大作业/视频演示)包含基础排序、同步排序、中央托盘和物块交接四条专家成功演示，以及基础 Diffusion Policy 首个失败回合。五条视频均以 Isaac Sim 原生 1920 x 1080 分辨率、H.264 和 20 fps 渲染，保留真实运行速度并标注任务、控制器和结果。`tools/render_demo.py` 分开执行物理控制和高分辨率渲染，并在生成视频前复核完整回合结果。训练日志、检查点、逐回合结果和错误轨迹均留在 `outputs/` 与 `results/`。自动化测试使用 `.venv_train/bin/python -m pytest -q tests`。

## 提交材料

`doc/实践大作业说明.pdf` 是原始作业要求。[提交目录](doc/2120260479_RM65大作业)按清单的八项材料归档。[复现说明](doc/2120260479_RM65大作业/源码/README.md)提供启动和评测命令。在提交目录运行 `sha256sum -c 实验结果/文件清单.sha256` 可核对文件。

LaTeX 入口为 [report.tex](doc/reports/report_resources/report.tex)。进入 `doc/reports/report_resources` 后运行 `tectonic report.tex`，或执行两次 `xelatex report.tex`，即可编译报告。
