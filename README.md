# RealMan RM65 双臂模仿学习

基础实验使用任务专用的视觉行为克隆完成红蓝分格排序。进阶实验使用同一份 SmolVLA 0.45B 完成空中交接、共同搬运和悬持装填。两部分共用固定相机与左右 Link6 腕部相机的安装位姿。基础俯视 RGB 单独保存为 128 × 128，腕部图像各为 128 × 96，采集、推理、记录频率均为 20 Hz。进阶策略接收 384 × 384 的三视图拼图，在 5 Hz 下更新关节目标，物理判定频率为 20 Hz。两部分均使用 14 维关节和夹爪状态。仿真器的物块位姿供专家和评测器读取。

实际环境为 Ubuntu 24.04、Isaac Sim 6.2.0、Python 3.12、LeRobot v0.6.0、PyTorch 2.11.0+cu130 和 RTX 5070 Ti。源码入口为 `run_task.py`（基础排序，会按任务名分派）与 `run_cooperation.py`（三项进阶）。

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

便携场景可用 Isaac Sim 打开 `assets/generated/sort_rig.usdz`。从源码生成同一场景包可运行：

```bash
"$ISAAC_SIM/python.sh" prepare_robot.py
"$ISAAC_SIM/python.sh" -u run_task.py --headless --mode hold --max-steps 2 \
  --export-scene assets/generated/sort_rig.usdz --output outputs/scene_smoke
```

外部 RM65 描述包来源和固定版本见 `assets/ros2_rm_robot.source.json`。LeRobot v0.6.0 源码位于 `third_party/lerobot/src`，来源记录见 `third_party/lerobot.source.json`。项目运行时从该源码导入，不需要安装 Hub 客户端。

## 基础排序复现

左右机械臂各自夹持并将相应色块底面抬高至少 5 cm，红入左格、蓝入右格。两块完全入格，双爪张开并撤离，连续稳定 0.5 s 才计成功。30 s 超时。完整操作的动作为限速后的六个关节目标和归一化夹爪开度，先左后右。

下列采集、导出和训练命令用于新工程。恢复提交包后可直接使用随附检查点，把评测输出指定到新目录。每项正式评测均使用 20000–20049，开发和训练种子独立。

```bash
"$ISAAC_SIM/python.sh" -u run_task.py --headless --mode expert --record --episodes 5 --seed 100 --output outputs/sort_rig_check
"$ISAAC_SIM/python.sh" -u run_task.py --headless --mode expert --record --no-snapshots --episodes 100 --seed 1000 --output outputs/sort_rig_demos
.venv_train/bin/python tools/summarize_collection.py outputs/sort_rig_demos
.venv_train/bin/python export_lerobot.py --streaming-encoding --input outputs/sort_rig_demos --root datasets/sort_rig --repo-id course/sort_rig
mkdir -p outputs/train/sort_rig_bc results/sort_rig
.venv_train/bin/python tools/check_sort_dataset.py datasets/sort_rig results/sort_rig/export_audit.json
for view in head rig; do
  .venv_train/bin/python visual_bc_policy.py outputs/sort_rig_demos "outputs/train/sort_rig_bc/$view.npz" --views "$view"
  REALMAN_VISUAL_BC_CHECKPOINT="outputs/train/sort_rig_bc/$view.npz" "$ISAAC_SIM/python.sh" -u run_task.py --headless --mode policy --camera-profile sort_rig --policy-plugin visual_bc_policy:create --no-task-text --no-snapshots --record-reference --episodes 50 --seed 20000 --output "results/sort_rig/$view"
done
REALMAN_VISUAL_BC_CHECKPOINT="outputs/train/sort_rig_bc/rig.npz" "$ISAAC_SIM/python.sh" -u run_task.py --headless --mode policy --camera-profile sort_rig --policy-plugin visual_bc_policy:create --no-task-text --no-snapshots --distribution outer --record-reference --episodes 5 --seed 22500 --output results/sort_rig/outer
REALMAN_VISUAL_BC_CHECKPOINT="outputs/train/sort_rig_bc/rig.npz" "$ISAAC_SIM/python.sh" -u run_task.py --headless --mode policy --camera-profile sort_rig --policy-plugin visual_bc_policy:create --no-task-text --no-snapshots --blackout-policy-rgb --record-reference --episodes 5 --seed 22600 --output results/sort_rig/blackout
.venv_train/bin/python tools/summarize_sort_rig.py results/sort_rig
.venv_train/bin/python tools/sort_rollout_video.py results/sort_rig/rig outputs/sort_videos
```

两份基础检查点保存了训练得到的视觉特征中心、阶段时长和目标回归权重。训练时按回合留出最后 10%，曲线显示不同训练示范数下的训练和留出动作误差。单视图使用俯视图，三视图还使用各臂自身腕相机里的方块像素。两者均根据实测关节状态控制夹爪切换。

## 进阶三项协作

任务标识为 `air_handoff`、`tray_carry`、`hold_fill`。相机安装在 `rig_cameras.py`，刚体场景、专家和有序成功判据在 `cooperative_env.py`、`cooperative_expert.py` 和 `cooperative_tasks.py`。每项采用前 50 条成功轨迹，其中前 45 条用于微调、后 5 条留出。统一模型在每项 20 个正式起点上分别接收完整和空指令，另在每项 5 个独立外缘起点上复测。逐任务对照复用基础排序的视觉行为克隆，分别在各任务的同一批 45 条轨迹上拟合独立权重。两种方法在同分布与外缘条件下逐种子配对。

```bash
for entry in 'air_handoff 40000 50' 'tray_carry 41000 50' 'hold_fill 42000 50' 'hold_fill 42100 16'; do
  read -r task seed count <<< "$entry"
  batch="$task"
  if [ "$seed" = 42100 ]; then batch=hold_fill_extra; fi
  "$ISAAC_SIM/python.sh" -u run_cooperation.py --task "$task" --record --video --episodes "$count" --seed "$seed" --output "outputs/coop_demos/$batch"
done
.venv_train/bin/python -m pip install 'transformers==5.10.4' 'num2words==0.5.14'
.venv_train/bin/python - <<'PYTHON'
from huggingface_hub import snapshot_download
snapshot_download("lerobot/smolvla_base", revision="5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6")
snapshot_download("HuggingFaceTB/SmolVLM2-500M-Video-Instruct", revision="4cde9d208e19519c36917aa170fffc7e381aa0ad",
                  allow_patterns=["*.json", "*.jinja", "*.txt", "*.model"])
PYTHON
.venv_train/bin/python tools/train_cooperation.py
.venv_train/bin/python tools/train_coop_visual_bc.py
for task in air_handoff tray_carry hold_fill; do
  .venv_train/bin/python tools/evaluate_cooperation.py "$task" --isaac "$ISAAC_SIM/python.sh"
  .venv_train/bin/python tools/evaluate_cooperation.py "$task" --method visual_bc --isaac "$ISAAC_SIM/python.sh"
done
.venv_train/bin/python tools/summarize_cooperation.py
```

评测脚本默认写入新目录；复测时可加 `--output results/recheck`，完成所有组后以该路径调用汇总脚本。单独重新拟合时，可给 `tools/train_coop_visual_bc.py` 传入新的 `--output` 路径，再按任务用 `--checkpoint` 指定该目录下的权重。

每回合重置模型状态，SmolVLA 按回合种子生成策略噪声。两个指令条件复用同一检查点、同一起点和物理判据。外缘种子改变工作件初始位置。正式带指令组为 17/20、18/20、17/20，空指令组均为 0/20，SmolVLA 外缘组为 4/5、1/5、3/5。逐任务视觉行为克隆同分布为 16/20、20/20、17/20（宏平均 88.3%），外缘为 5/5、4/5、3/5（80.0%）。

[提交材料](doc/2120260479_RM65大作业) · [LaTeX 报告与编译说明](doc/reports/README.md)
