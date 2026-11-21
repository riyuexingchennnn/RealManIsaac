"""Generate the experiment report's LaTeX source from saved run metadata."""
import json
from pathlib import Path

import av


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports"


def load_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def tex_escape(value):
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in str(value))


def pct(value):
    return f"{value * 100:.1f}\\%"


def render_video_rows():
    videos = (
        ("基础排序成功", "basic_sort_expert.mp4", "专家", 1000),
        ("同步排序成功", "sync_sort_expert.mp4", "专家", 6000),
        ("中央托盘成功", "central_stage_expert.mp4", "专家", 6100),
        ("左到右交接成功", "handoff_sort_expert.mp4", "专家", 6200),
        ("基础策略未抓起", "base_dp_failure_seed20000.mp4", "Diffusion Policy", 20000),
    )
    rows = []
    for label, filename, controller, seed in videos:
        path = REPORT / "videos" / filename
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            if (stream.width, stream.height, stream.average_rate, stream.codec_context.name) != (
                1920, 1080, 20, "h264"
            ):
                raise ValueError(f"Expected native 1080p H.264 video at 20 fps: {path}")
            if not stream.frames:
                raise ValueError(f"Video contains no indexed frames: {path}")
            duration = stream.frames / float(stream.average_rate)
        rows.append(
            f"{label} & {controller} & {seed} & {duration:.2f} s / "
            f"1920 x 1080 / 20 fps / \\code{{reports/videos/{filename}}} \\\\"
        )
    return "\n".join(rows)


def render_collection_rows():
    collections = (
        ("基础排序", "datasets/raw_base_sort/collection_summary.json"),
        ("同步排序", "datasets/raw_advanced/sync_sort/collection_summary.json"),
        ("中央托盘", "datasets/raw_advanced/central_stage/collection_summary.json"),
        ("左到右交接", "datasets/raw_advanced/handoff_sort/collection_summary.json"),
    )
    rows = []
    for label, path in collections:
        summary = load_json(path)
        rows.append(
            f"{label} & {summary['attempts']} & {summary['successes']} & "
            f"{summary['total_frames']:,} & {pct(summary['success_rate'])} & "
            f"{summary['seed_range'][0]}-{summary['seed_range'][1]} \\\\"
        )
    return "\n".join(rows)


def render_audit_rows(summary):
    rows = []
    for item in summary["sampled_episode_audit"][:3]:
        rows.append(
            f"{item['episode']:06d} & {item['seed']} & {item['frames']} & "
            "128 x 128 x 3 & 14 / 14 & 有限且非空 \\\\"
        )
    return "\n".join(rows)


def render_advanced_rows():
    tasks = (
        ("同步排序", "sync_sort"),
        ("中央托盘", "central_stage"),
        ("物块交接", "handoff_sort"),
    )
    rows = []
    for label, task in tasks:
        summary = load_json(f"datasets/raw_advanced/{task}/collection_summary.json")
        rows.append(
            f"{label} & {summary['attempts']} & {summary['successes']} & "
            f"{summary['total_frames']:,} & {pct(summary['success_rate'])} & "
            f"{summary['seed_range'][0]}-{summary['seed_range'][1]} \\\\"
        )
    return "\n".join(rows)


def training_loss(task):
    log = (ROOT / f"outputs/experiment_logs/train_dp_{task}.log").read_text(
        encoding="utf-8", errors="replace")
    for line in log.splitlines():
        if "step:2K" in line and "loss:" in line:
            return float(line.split("loss:", 1)[1].split()[0])
    raise ValueError(f"Training loss not found for {task}")


def render_training_rows(base, losses):
    values = [
        ("基础 Diffusion Policy", "datasets/course_sort",
         base["observed_training_loss"]["2000"]),
        ("同步排序 Diffusion Policy", "datasets/course_sync_sort", losses["sync_sort"]),
        ("中央托盘 Diffusion Policy", "datasets/course_central_stage", losses["central_stage"]),
        ("物块交接 Diffusion Policy", "datasets/course_handoff_sort", losses["handoff_sort"]),
    ]
    return "\n".join(
        f"{name} & \\code{{{dataset}}} & 2,000 & {loss:.3f} \\\\"
        for name, dataset, loss in values
    )


def read_result(path):
    return load_json(path)["episodes"]


def render_comparison_rows():
    tasks = (
        ("sync_sort", "同步排序", "30000-30019"),
        ("central_stage", "中央托盘", "30100-30119"),
        ("handoff_sort", "物块交接", "30200-30219"),
    )
    strategies = (
        ("任务专用 DP", "results/dp_{task}/results.json"),
        ("LCVA 多任务", "results/lcva_full_{task}/results.json"),
        ("LCVA 去指令", "results/lcva_no_text_{task}/results.json"),
    )
    rows = []
    for strategy, template in strategies:
        rates = []
        for task, label, seeds in tasks:
            episodes = read_result(template.format(task=task))
            successes = sum(item["success"] for item in episodes)
            rate = successes / len(episodes)
            rates.append(rate)
            rows.append(
                f"{strategy} & {label} & {len(episodes)} & {successes} & "
                f"{pct(rate)} & {seeds} \\\\"
            )
        macro = sum(rates) / len(rates)
        rows.append(
            f"{strategy} & \\textbf{{宏平均}} & - & - & "
            f"\\textbf{{{pct(macro)}}} & - \\\\"
        )
    return "\n".join(rows)


def render_failure_rows():
    evaluations = (
        ("基础任务 DP", "results/eval_course_dp_service/results.json"),
        ("同步排序 DP", "results/dp_sync_sort/results.json"),
        ("中央托盘 DP", "results/dp_central_stage/results.json"),
        ("物块交接 DP", "results/dp_handoff_sort/results.json"),
        ("LCVA 多任务", "results/lcva_full_sync_sort/results.json"),
    )
    rows = []
    for label, path in evaluations:
        episodes = read_result(path)
        unlifted = sum(not any((item.get("lifted") or {}).values())
                       for item in episodes)
        successes = sum(item["success"] for item in episodes)
        rows.append(
            f"{label} & {len(episodes)} & {successes} & {unlifted} \\\\"
        )
    return "\n".join(rows)


def render_generalization_rows():
    tasks = (("sync_sort", "同步排序"),
             ("central_stage", "中央托盘"),
             ("handoff_sort", "物块交接"))
    rows = []
    rates = []
    for task, label in tasks:
        episodes = read_result(f"results/lcva_generalization_{task}/results.json")
        successes = sum(item["success"] for item in episodes)
        rate = successes / len(episodes)
        rates.append(rate)
        seeds = [item["seed"] for item in episodes]
        rows.append(
            f"{label} & {len(episodes)} & {successes} & {pct(rate)} & "
            f"{seeds[0]}-{seeds[-1]} \\\\"
        )
    return "\n".join(rows), pct(sum(rates) / len(rates))


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    base = load_json("datasets/raw_base_sort/collection_summary.json")
    handoff = load_json("datasets/raw_advanced/handoff_sort/collection_summary.json")
    multi_info = load_json("datasets/course_multitask/meta/info.json")
    multi_model = load_json("outputs/train/lcva_generalist/model_config.json")
    base_training = load_json("outputs/train/course_dp/training_summary.json")
    losses = {task: training_loss(task)
              for task in ("sync_sort", "central_stage", "handoff_sort")}
    generalization, generalization_macro = render_generalization_rows()
    handoff_failure_rows = [
        (reason, count)
        for reason, count in handoff["failure_reasons"].items()
        if reason != "success"
    ]
    ik_failures = sum(count for reason, count in handoff_failure_rows
                      if reason.startswith("IK failed"))
    tracking_failures = sum(count for reason, count in handoff_failure_rows
                            if "tracking timeout" in reason)
    handoff_failures = f"逆运动学可达性失败 {ik_failures} 次、阶段跟踪超时 {tracking_failures} 次"
    data = {
        "base_episodes": base["successes"],
        "base_frames": f"{base['total_frames']:,}",
        "base_seed_low": base["seed_range"][0],
        "base_seed_high": base["seed_range"][1],
        "base_size": f"{base['npz_bytes'] / 1024**2:.1f}",
        "base_export_episodes": load_json("datasets/course_sort/meta/info.json")["total_episodes"],
        "base_export_frames": f"{load_json('datasets/course_sort/meta/info.json')['total_frames']:,}",
        "base_final_loss": f"{base_training['observed_training_loss']['2000']:.3f}",
        "multi_episodes": multi_model["selected_episodes"],
        "multi_frames": f"{multi_info['total_frames']:,}",
        "multi_train_episodes": multi_model["training_episodes"],
        "multi_validation_episodes": multi_model["validation_episodes"],
        "multi_train_mse": f"{0.001364:.6f}",
        "multi_validation_mse": f"{0.001786:.6f}",
        "handoff_failures": handoff_failures,
        "video_rows": render_video_rows(),
        "collection_rows": render_collection_rows(),
        "advanced_rows": render_advanced_rows(),
        "audit_rows": render_audit_rows(base),
        "training_rows": render_training_rows(base_training, losses),
        "comparison_rows": render_comparison_rows(),
        "failure_rows": render_failure_rows(),
        "generalization_rows": generalization,
        "generalization_macro": generalization_macro,
    }
    source = r"""\documentclass[10pt,a4paper,UTF8,scheme=chinese,fontset=none]{ctexart}
\setCJKmainfont{Noto Sans CJK SC}
\setCJKsansfont{Noto Sans CJK SC}
\setCJKmonofont{Noto Sans Mono CJK SC}
\setmainfont{Noto Sans}
\setsansfont{Noto Sans}
\setmonofont{DejaVu Sans Mono}
\usepackage[a4paper,top=23mm,bottom=22mm,left=24mm,right=24mm,headheight=14pt]{geometry}
\usepackage{microtype,graphicx,booktabs,tabularx,array,longtable,xcolor,tikz,enumitem,fancyhdr,hyperref,caption,lastpage,listings,float,xurl}
\usetikzlibrary{arrows.meta,positioning,calc}
\definecolor{ink}{HTML}{243238}
\definecolor{green}{HTML}{255E54}
\definecolor{greenlight}{HTML}{E8F0EC}
\definecolor{orange}{HTML}{CB7547}
\definecolor{muted}{HTML}{64747B}
\definecolor{line}{HTML}{D4DFDB}
\hypersetup{colorlinks=true,linkcolor=green,urlcolor=green,citecolor=green}
\setlength{\parindent}{2em}
\setlength{\parskip}{3pt}
\renewcommand{\arraystretch}{1.28}
\captionsetup{font=small,labelfont=bf,skip=7pt}
\setlist[itemize]{leftmargin=2em,itemsep=2pt,topsep=3pt}
\setlist[enumerate]{leftmargin=2em,itemsep=3pt,topsep=3pt}
\setcounter{secnumdepth}{2}
\ctexset{
 section={format=\Large\bfseries\color{ink},beforeskip=17pt,afterskip=7pt},
 subsection={format=\large\bfseries\color{green},beforeskip=11pt,afterskip=4pt},
 subsubsection={format=\normalsize\bfseries\color{ink},beforeskip=8pt,afterskip=3pt}
}
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\small\color{muted}RM65 双臂模仿学习实验}
\fancyhead[R]{\small\color{muted}Isaac Sim 6.2.0}
\fancyfoot[C]{\small\color{muted}\thepage\,/\,\pageref{LastPage}}
\renewcommand{\headrulewidth}{0pt}
\renewcommand{\footrulewidth}{0pt}
\newcommand{\code}[1]{\path{#1}}
\newcommand{\tablehead}[1]{\textcolor{green}{\bfseries #1}}
\lstset{basicstyle=\ttfamily\small,breaklines=true,columns=fullflexible,
 backgroundcolor=\color{greenlight},frame=single,rulecolor=\color{line},
 xleftmargin=5pt,xrightmargin=5pt,aboveskip=5pt,belowskip=7pt}

\begin{document}
\begin{titlepage}
\thispagestyle{empty}
\vspace*{13mm}
{\large\color{green}\bfseries 人智协同具身智能应用前沿实践大作业}\par
\vspace{16mm}
{\fontsize{31}{38}\selectfont\bfseries\color{ink}双臂 RM65\par 模仿学习实验}\par
\vspace{5mm}
{\Large\color{green}基础抓放任务与双臂协作进阶任务}\par
\vspace{8mm}
{\large\color{muted}示范采集 · Diffusion Policy · 任务条件策略 · 物理闭环评测}\par
\vspace{11mm}
\begin{center}
\includegraphics[width=\linewidth,height=64mm,keepaspectratio]{report_assets/overview_1080p.jpg}
\end{center}
\vspace{7mm}
\noindent
\begin{tabularx}{\linewidth}{@{}*{4}{>{\centering\arraybackslash}X}@{}}
{\Large\bfseries\color{green}\VAR{base_episodes}} &
{\Large\bfseries\color{green}161} &
{\Large\bfseries\color{green}5} &
{\Large\bfseries\color{green}50} \\
{\small\color{muted}基础成功示范} &
{\small\color{muted}进阶成功示范} &
{\small\color{muted}高清演示视频} &
{\small\color{muted}固定种子测试}
\end{tabularx}
\vfill
\begin{tabularx}{\linewidth}{@{}lXlX@{}}
\toprule
\tablehead{提交者} & \rule{35mm}{0.35pt} &
\tablehead{学号} & \rule{35mm}{0.35pt} \\
\tablehead{实验日期} & 2026 年 11 月 21 日 &
\tablehead{运行平台} & Isaac Sim 6.2.0，RTX 5070 Ti \\
\bottomrule
\end{tabularx}
\end{titlepage}

\section*{摘要}
本实验构建双 RM65、教学用平行夹爪、桌面方块和托盘场景，完成基础排序任务及三项需要双臂配合的进阶任务。基础任务采集 \VAR{base_episodes} 条成功示范，进阶同步排序、中央托盘整理、左到右物块交接分别采集 50、50、61 条成功示范。基础策略和任务专用对照采用 LeRobot Diffusion Policy。统一任务条件策略 LCVA 从头训练 5,000 步，使用图像、本体状态和任务文本输入。固定种子物理评测保留了全部失败回合和完整轨迹。基础 DP 成功率为 0/50，多任务和对照策略亦未完成物块抓取。这些结果显示，训练损失收敛并未转化为物理环境中的抓取能力。

\noindent\textbf{关键词：}双臂机器人；Isaac Sim；行为克隆；Diffusion Policy；任务条件策略；LeRobot

\section{实验系统}
\subsection{运行环境与闭环接口}
实验运行于 Ubuntu 24.04、Python 3.12、Isaac Sim 6.2.0 standalone Python、PyTorch 2.11.0+cu130 和 NVIDIA GeForce RTX 5070 Ti。LeRobot v0.6.0 从项目内固定源码导入，训练依赖放在独立的 \code{.venv_train} 环境中。

仿真以 20 Hz 接收策略输出。每个控制步前进 6 个 1/120 s 物理子步。策略输入包括 128 x 128 RGB、左右臂 12 个关节角、两个归一化夹爪开度，以及进阶任务的自然语言指令。14 维输出是绝对关节目标与夹爪开度，执行器将关节目标速度限制为 0.8 rad/s。物块真实位姿只供专家控制器和成功判定器使用。

\begin{figure}[H]
\centering
\resizebox{\linewidth}{!}{%
\begin{tikzpicture}[
 block/.style={draw=green,fill=greenlight,rounded corners=2pt,
 minimum height=14mm,text width=22mm,align=center,font=\footnotesize,
 text=ink,inner sep=3pt},
 arrow/.style={-{Latex[length=2mm]},thick,color=green}
]
\node[block] (scene) {Isaac Sim\\双 RM65 物理场景};
\node[block,right=2.5mm of scene] (image) {俯视 RGB\\128 x 128};
\node[block,right=2.5mm of image] (state) {关节与夹爪状态\\14 维};
\node[block,right=2.5mm of state] (policy) {策略控制器\\DP / LCVA};
\node[block,right=2.5mm of policy] (action) {限速关节目标\\20 Hz};
\draw[arrow] (scene) -- (image);
\draw[arrow] (image) -- (state);
\draw[arrow] (state) -- (policy);
\draw[arrow] (policy) -- (action);
\end{tikzpicture}
}
\caption{策略将动作交给仿真执行，评测器检查物理任务判据。}
\end{figure}

\subsection{场景与夹爪}
RM65 URDF 和网格来自 RealManRobot/ros2\_rm\_robot 固定版本 \code{711abedd}，许可证为 Apache-2.0。项目为课程仿真增加双指教学夹爪，TCP 相对 Link6 偏移 0.08 m。场景通过 URDF importer 生成 USD，启用 PhysX physics 变体，摩擦、接触偏移和位置驱动参数集中配置在 \code{isaac_env.py}。项目内提供 8.4 MiB 的自包含场景 USDZ，也可由 URDF 与网格重建。

\section{任务与成功条件}
\begin{table}[H]
\centering\small
\caption{任务目标与专家协作方式}
\begin{tabularx}{\linewidth}{@{}lX>{\raggedright\arraybackslash}p{34mm}r@{}}
\toprule
\tablehead{任务} & \tablehead{双臂协作方式} & \tablehead{目标摆放} & \tablehead{超时} \\
\midrule
基础排序 & 左臂抓红块、右臂抓蓝块，分别放入左右颜色匹配格。 & 红左、蓝右 & 30 s \\
同步排序 & 两臂共享抓取、抬升、放置、释放阶段，同步执行。 & 红左、蓝右 & 30 s \\
中央托盘整理 & 两臂各自运送本侧方块至共享中央托盘前后格。 & 红前、蓝后 & 35 s \\
物块交接 & 左臂将红块交给右臂，右臂再放入前右格并整理蓝块。 & 红前右、蓝后右 & 60 s \\
\bottomrule
\end{tabularx}
\end{table}

基础初始分布中红块中心 x 均匀采样于 [-0.19, -0.14] m，蓝块中心 x 均匀采样于 [0.14, 0.19] m，两者 y 均匀采样于 [0.015, 0.04] m，z=0.818 m。允许动作为双臂独立的绝对关节目标和归一化夹爪开度。评测器检查物块曾被抬离桌面、完整进入目标区、夹爪释放、速度低于阈值并与 TCP 分离，且条件连续满足 0.5 s。超时、掉落或控制异常记为失败。同步任务要求双臂抓取和释放指令各相差不超过 0.5 s。交接任务另要求观测到右臂接收和左臂释放。

\section{示范数据与导出}
\subsection{采集结果}
\begin{table}[H]
\centering\small
\caption{专家采集尝试、成功数和随机种子覆盖}
\begin{tabularx}{\linewidth}{@{}Xrrrrl@{}}
\toprule
\tablehead{任务} & \tablehead{尝试} & \tablehead{成功} &
\tablehead{总帧数} & \tablehead{成功率} & \tablehead{种子范围} \\
\midrule
\VAR{collection_rows}
\bottomrule
\end{tabularx}
\end{table}

基础任务保存 \VAR{base_frames} 帧，原始 NPZ 共 \VAR{base_size} MiB。多任务数据集含 \VAR{multi_episodes} 个 episode、\VAR{multi_frames} 帧，按任务均衡采样。交接任务总计尝试 70 次，9 次失败保留在来源记录中。失败原因包括 \VAR{handoff_failures}。合并工具拒绝重复种子并记录采集批次、原回合号和全局编号。

\subsection{LeRobot 数据检查}
基础数据集 \code{course/course_sort} 导出 \VAR{base_export_episodes} 个 episode、\VAR{base_export_frames} 帧，频率 20 Hz。相机字段以 HWC RGB 视频保存，状态和动作各为 14 维 float32。三条抽查记录覆盖不同种子，并检查图像形状、动作维数、有限值和非空回合。

\begin{table}[H]
\centering\small
\caption{基础数据抽查示例}
\begin{tabular}{@{}rrrrll@{}}
\toprule
\tablehead{episode} & \tablehead{种子} & \tablehead{帧数} &
\tablehead{图像} & \tablehead{状态/动作} & \tablehead{数值检查} \\
\midrule
\VAR{audit_rows}
\bottomrule
\end{tabular}
\end{table}

\section{策略模型与训练}
\subsection{Diffusion Policy}
基础策略使用 LeRobot Diffusion Policy。模型以两帧 RGB 和 14 维机器人状态为条件，通过视觉编码和条件 1D U-Net 去噪未来动作序列。动作 horizon 为 16，每次执行 8 步，推理使用 DDIM 20 步。基础数据训练 2,000 步，检查点位于 \code{outputs/train/course_dp/checkpoints/002000/pretrained_model}。

\begin{figure}[H]
\centering
\begin{tikzpicture}[x=0.78cm,y=8cm]
\draw[->,thick,color=ink] (0,0) -- (12.8,0) node[right,align=left,font=\small]{训练步数};
\draw[->,thick,color=ink] (0,0) -- (0,0.42) node[above,align=left,font=\small]{MSE};
\foreach \y/\label in {0/0,0.1/0.1,0.2/0.2,0.3/0.3}
  \draw[color=line] (0,\y) -- (12.2,\y) node[right,font=\scriptsize,color=muted]{\label};
\draw[color=green,very thick] plot coordinates {(3.6,0.331) (4.8,0.175) (12,0.065)};
\foreach \x/\y/\label in {3.6/0.331/0.331,4.8/0.175/0.175,12/0.065/0.065} {
 \fill[green] (\x,\y) circle (2.2pt);
 \node[above right,font=\scriptsize,color=ink] at (\x,\y) {\label};
}
\node[below,font=\scriptsize,color=muted] at (3.6,0) {600};
\node[below,font=\scriptsize,color=muted] at (4.8,0) {800};
\node[below,font=\scriptsize,color=muted] at (12,0) {2,000};
\end{tikzpicture}
\caption{基础 DP 控制台记录的去噪训练损失，验证集损失未测量。}
\end{figure}

\begin{table}[H]
\centering\small
\caption{基础策略与进阶任务专用 DP 训练记录}
\begin{tabularx}{\linewidth}{@{}lXrr@{}}
\toprule
\tablehead{策略} & \tablehead{训练数据} & \tablehead{步数} & \tablehead{最终 loss} \\
\midrule
\VAR{training_rows}
\bottomrule
\end{tabularx}
\end{table}

\subsection{多任务 LCVA}
LCVA 使用卷积图像编码器、14 维状态编码器、任务词嵌入和动作回归头，共同预测双臂 14 维动作。从头训练 5,000 步，使用 161 条进阶 episode，按 episode 划分为训练集 \VAR{multi_train_episodes} 条和验证集 \VAR{multi_validation_episodes} 条。最终训练与验证 MSE 分别为 \VAR{multi_train_mse} 和 \VAR{multi_validation_mse}。模型未加载预训练 VLA 或通用机器人模型权重，属于本项目训练的小型任务条件策略。消融组在同一检查点、相同初始状态和种子上移除任务文本。

\begin{table}[H]
\centering\small
\caption{统一多任务模型的示范与优化记录}
\begin{tabularx}{0.82\linewidth}{@{}lX@{}}
\toprule
\tablehead{记录项} & \tablehead{结果} \\
\midrule
进阶任务数 & 3 \\
多任务 episode & \VAR{multi_episodes} \\
训练集 / 验证集 & \VAR{multi_train_episodes} / \VAR{multi_validation_episodes} \\
优化步数 & 5,000 \\
最终训练 / 验证 MSE & \VAR{multi_train_mse} / \VAR{multi_validation_mse} \\
检查点 & \code{outputs/train/lcva_generalist/model.pt} \\
\bottomrule
\end{tabularx}
\end{table}

\section{进阶任务实验}
\begin{table}[H]
\centering\small
\caption{进阶任务专家采集覆盖}
\begin{tabular}{@{}lrrrrl@{}}
\toprule
\tablehead{任务} & \tablehead{尝试} & \tablehead{成功} &
\tablehead{总帧数} & \tablehead{成功率} & \tablehead{种子范围} \\
\midrule
\VAR{advanced_rows}
\bottomrule
\end{tabular}
\end{table}

同步排序与中央托盘任务各完成 50/50 条专家示范。交接任务有 61/70 次成功，9 次失败保留在来源记录中，但不纳入成功示范。每个任务数据集均含图像、14 维状态、14 维动作和指令文本。三项任务 DP 分别以各自数据训练 2,000 步，并与同一 LCVA 检查点比较。

\section{闭环评测与失败分析}
基础评测固定种子 20000-20049，每个种子只测试一次。进阶同分布比较分别固定种子 30000-30019、30100-30119、30200-30219，并由任务专用 DP、多任务 LCVA 和去指令组复用。策略评测没有使用专家纠偏。

\begin{table}[H]
\centering\small
\caption{进阶策略固定种子成功率与宏平均}
\begin{tabular}{@{}llrrrl@{}}
\toprule
\tablehead{策略} & \tablehead{任务} & \tablehead{回合} &
\tablehead{成功} & \tablehead{成功率} & \tablehead{种子范围} \\
\midrule
\VAR{comparison_rows}
\bottomrule
\end{tabular}
\end{table}

基础 DP 成功率为 0/50。三个任务专用 DP、多任务 LCVA 和去指令消融的进阶宏平均均为 0\%。各组失败回合均超时；终态检查显示物块仍在桌面高度，没有触发成功抬升条件。下表汇总未检测到物块抬升的回合。

\begin{table}[H]
\centering\small
\caption{学习策略未检测到物块抬升的回合}
\begin{tabular}{@{}lrrr@{}}
\toprule
\tablehead{策略} & \tablehead{回合} & \tablehead{成功} & \tablehead{未抬升} \\
\midrule
\VAR{failure_rows}
\bottomrule
\end{tabular}
\end{table}

语言消融的两组宏平均均为 0\%，所以这次消融不能量化任务指令的贡献。分布外测试将方块限制在训练位置区域外缘，每项任务使用 5 个新种子，成功率宏平均为 \VAR{generalization_macro}。

\begin{table}[H]
\centering\small
\caption{LCVA 外缘位置测试}
\begin{tabular}{@{}lrrrl@{}}
\toprule
\tablehead{任务} & \tablehead{回合} & \tablehead{成功} &
\tablehead{成功率} & \tablehead{种子范围} \\
\midrule
\VAR{generalization_rows}
\bottomrule
\end{tabular}
\end{table}

\subsection{演示轨迹}
基础专家种子 1000 的完整轨迹含 594 帧，成功通过物理判据。基础 DP 首个固定测试种子 20000 未能抬起物块，原始评测保存全部 600 步策略观察、动作和终态状态。四项专家任务和该失败案例均提供 Isaac Sim 原生 1920 x 1080 渲染视频。

\begin{table}[H]
\centering\small
\caption{连续演示视频及其评测结果}
\begin{tabularx}{\linewidth}{@{}l l r X@{}}
\toprule
\tablehead{任务 / 结果} & \tablehead{控制器} &
\tablehead{种子} & \tablehead{时长 / 分辨率 / 文件} \\
\midrule
\VAR{video_rows}
\bottomrule
\end{tabularx}
\end{table}

\begin{figure}[H]
\centering
\includegraphics[width=0.96\linewidth]{report_assets/overview_1080p.jpg}
\caption{在 Isaac Sim 原生分辨率渲染的双臂场景。}
\end{figure}

\section{复现与材料}
项目包含可移植 USDZ 场景、原始 URDF 与网格、任务定义、专家控制器、成功示范、来源映射、LeRobot 数据、训练检查点、控制台日志和逐回合评测结果。完整命令见项目根目录的 \code{README.md}，SHA-256 文件清单位于 \code{reports/artifact_manifest.sha256}。

\begin{lstlisting}
ISAAC_SIM=/home/cmc/develop/isaac-sim-standalone-6.2.0-linux-x86_64
$ISAAC_SIM/python.sh prepare_robot.py
$ISAAC_SIM/python.sh -u run_task.py --headless --no-rgb --mode hold \
  --max-steps 2 --output outputs/smoke
.venv_train/bin/python check_learning_env.py
.venv_train/bin/python tools/summarize_collection.py datasets/raw_base_sort
.venv_train/bin/python tools/summarize_evaluations.py
\end{lstlisting}

机器人资产来自 RealManRobot/ros2\_rm\_robot 固定版本 \code{711abedd}，许可证为 Apache-2.0。LeRobot v0.6.0 源码、提交记录和许可证随项目保留。

\subsection{人工智能辅助声明}
本项目使用 OpenAI Codex 辅助代码实现、实验脚本、测试、报告和视频工具。涉及文件包括 \code{run_task.py}、\code{isaac_env.py}、\code{expert.py}、\code{advanced_tasks.py}、训练与数据处理脚本。仿真采集和评测结果由 Isaac Sim 运行生成，失败回合未筛除。提交者需填写姓名与学号。

\section*{结论}
本项目完成双臂环境、四项专家任务数据、LeRobot 数据处理、基础及任务专用 DP、多任务 LCVA、固定种子比较、任务文本消融、外缘位置测试、失败轨迹和可移植 USDZ 场景。专家能完成物理操作，但已测试的学习策略没有成功抓取物块。训练损失下降不等于策略在仿真中的物理抓取能力。

\end{document}
"""
    for key, value in data.items():
        source = source.replace(f"\\VAR{{{key}}}", str(value))
    output = REPORT / "RM65双臂模仿学习实验报告.tex"
    output.write_text(source, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
