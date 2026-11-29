# Go2Run

Go2Run 是基于标准 uv `src` 布局、可安装的 Isaac Lab 下游任务包。

已注册的任务：
- `Go2run-lv0`：平地速度跟踪和跌倒恢复。
- `Go2run-lv1`–`Go2run-lv3`：逐步增加观测噪声、物理随机化和跌倒姿态范围。
- `Go2run-lv4`：参考 Isaac Lab 官方 Go2 rough-terrain 示例配置独立奖励项、Go2 尺寸地形和地形难度课程，训练复杂地形行走。**不含任何步态奖励项**，作为步态优化的基线。
- `Go2run-lv5`：继承 `Go2run-lv4` 的全部配置，额外加入两个步态奖励项（`feet_gait` 与 `feet_air_time_l2`），专门用于优化行走姿态、抑制「三条腿走路」。
- `Go2run-lv4-demo`：直接继承 Isaac Lab 官方 Go2 rough-terrain 任务，并叠加 Go2Run 的观测噪声、姿态/速度重置、外力随机化和 Lv0–Lv4 速度命令。
- 所有级别均使用 Isaac Lab 的高度扫描器，将机器人周围地形高度网格作为策略观测，并添加均匀随机噪声。

## 安装

先安装 [uv](https://docs.astral.sh/uv/getting-started/installation/)，再创建项目环境。默认环境使用 Newton
物理后端，不会安装 Isaac Sim：

```bash
uv sync
```

本项目的 `pyproject.toml` 通过可编辑的相对路径引用 Isaac Lab 源码仓库。如果任一目录位置发生变化，请更新
`[tool.uv.sources]`。

本项目转发了所依赖的 Isaac Lab 包声明的所有可选 extra，包括物理、渲染、可视化、强化学习、遥操作和开发功能。
完整列表见 `pyproject.toml`；使用 `uv run` 时需传入所需的 extra：

```bash
# 独立版 OV PhysX
uv run --extra ovphysx isaaclab random_agent --task <TASK_NAME> physics=ovphysx

# 使用 PhysX 和 RTX 渲染的 Isaac Sim
uv run --extra isaacsim isaaclab random_agent --task <TASK_NAME> physics=isaacsim_physx

# 使用 Rerun 可视化工具的 Isaac Sim
uv run --extra isaacsim --extra rerun isaaclab random_agent --task <TASK_NAME> --viz rerun
```

`all` extra 会转发 Isaac Lab 的 `all` 选项。`ov` extra 会同时安装 `ovphysx` 和 `ovrtx` 运行时，也可以单独选择其中
一个。请一并提交 `pyproject.toml` 和 `uv.lock`，确保协作者使用相同的环境。

## 运行任务

将下方命令中的占位符替换为上方列出的任务名称和所选强化学习库。

```bash
# 列出本项目的环境及可用预设
uv run isaaclab list_envs --show_presets

# 在没有训练策略的情况下运行环境
uv run isaaclab zero_agent --task <TASK_NAME> --num_envs 16
uv run isaaclab random_agent --task <TASK_NAME> --num_envs 16

# 训练 Go2 在平地从跌倒姿态恢复并继续行走
uv run isaaclab train --rl_library rsl_rl --task Go2run-lv0
uv run isaaclab play --rl_library rsl_rl --task Go2run-lv0 --checkpoint latest

# 训练并运行复杂地形行走策略
uv run isaaclab train --rl_library rsl_rl --task Go2run-lv4
uv run isaaclab play --rl_library rsl_rl --task Go2run-lv4 --checkpoint latest

# 训练并运行带步态奖励的复杂地形行走策略（抑制三条腿走路）
uv run isaaclab train --rl_library rsl_rl --task Go2run-lv5
uv run isaaclab play --rl_library rsl_rl --task Go2run-lv5 --checkpoint latest

# 基于官方 Go2 rough-terrain demo 训练并运行叠加随机化的策略
uv run isaaclab train --rl_library rsl_rl --task Go2run-lv4-demo
uv run isaaclab play --rl_library rsl_rl --task Go2run-lv4-demo --checkpoint latest

# 分布式训练
uv run isaaclab train_multigpu --rl_library <RL_LIBRARY> --task <TASK_NAME> --num_gpus 2

# 测试启动、运行、训练或策略执行性能
uv run isaaclab benchmark runtime --task <TASK_NAME> --num_envs 16 --num_steps 1000
uv run isaaclab benchmark training --rl_library <RL_LIBRARY> --task <TASK_NAME> --max_iterations 10
```

使用 `physics=<PRESET>` 可选择 `isaaclab list_envs` 显示的物理预设。

## 实验记录：抑制「三条腿走路」

四足策略在粗糙地形速度跟踪任务中经常收敛到**三条腿步态**：一条腿被锁定在支撑相或被拖行，
其余三条腿承载身体。这类解在分布内跟踪效果良好，但能量浪费、机械磨损不对称，且侧向扰动下
鲁棒性差。

### 奖励项设计

两个步态奖励项均定义在 `src/Go2Run/tasks/go2/config/Go2/Lv5.py` 中，`Lv4.py` 保持为不含
步态奖励的基线。

| 奖励项 | 实现 | 权重 | 作用 |
| --- | --- | --- | --- |
| `feet_gait` | `velocity_mdp.feet_air_time_positive_biped` | `0.25` | 官方单脚支撑步态奖励，奖励抬脚时间并强制任意时刻仅一只脚支撑 |
| `feet_air_time_l2` | `DiyReward.feet_air_time_l2` | `-1.0e2` | 自定义方差惩罚，惩罚四条腿腾空/支撑时长不均衡 |

`feet_air_time_l2` 的核心思想：对称步态的特征不在于每只脚**腾空多久**，而在于这些时长在
各腿之间的**离散程度**。三条腿步态中着地腿的 `t_air ≈ 0` 而其余腿 `t_air ≈ T`，方差被放大
到 $T^2$ 量级，因此惩罚恰好在该失效模式中增大。

> **注意**：`feet_gait` 的单脚支撑约束会禁止对角小跑，与 `feet_air_time_l2` 的目标冲突。
> 做消融实验时应分别启用，不要同时开启。

### 实验流程

**第一步：训练基线策略（`Go2run-lv4`，不含步态奖励）**

```bash
uv run isaaclab train \
  --rl_library rsl_rl \
  --task Go2run-lv4 \
  --num_envs 14514
```

产出 `logs/rsl_rl/go2_recovery_flat/2026-11-24_12-11-54/model_19999.pt`。该策略能完成
粗糙地形速度跟踪，但存在明显的三条腿步态。

**第二步：以基线为起点二次训练（`Go2run-lv5`，含步态奖励）**

```bash
uv run isaaclab train \
  --rl_library rsl_rl \
  --task Go2run-lv5 \
  --checkpoint /home/zhenai/AI/RL/Go2Run/logs/rsl_rl/go2_recovery_flat/2026-11-24_12-11-54/model_19999.pt \
  --num_envs 14514
```

### 已观察到的效果

| 配置 | 日志 | 观察结果 |
| --- | --- | --- |
| `feet_air_time_l2` 权重 `-100` | `2026-11-27_22-24-20` | 约 **3800 次迭代**后三条腿走路明显减少 |
| `feet_air_time_l2` 权重 `-100` | `2026-11-28_18-23-44` | 微调 5000 次迭代，方差惩罚从 `-0.553` 单调衰减到 `-0.315`（降幅 43%），跟踪性能保持 |

### 待验证的调整

1. **提高权重到 `-1e3`**：测试 5000 次迭代后的步态效果，观察是否进一步加速对称化，以及是否
   因惩罚过强导致步态僵硬或跟踪性能下降。
2. **测试官方 `feet_gait` 的表现**：单独启用 `feet_air_time_positive_biped`，与方差惩罚做对比，
   评估单脚支撑约束在四足上的实际效果。

### 计算效率观察

训练耗时存在明显差异，可能原因如下：

- **四脚朝天（翻倒）情况**：机器人翻倒后 `feet_air_time` 持续累积变得很大，可能导致相关计算
  耗时增加；也可能是读取 `feet_air_time` 本身开销较大。
- **从预训练模型二次训练**：由于起点策略已能稳定行走、不会出现四脚朝天，计算效率正常，
  预计总耗时约为从零训练的一半（**10–12 小时**）。

> 结论：`feet_air_time_l2` 应放在 `Lv5` 中专门用于优化行走姿态，而 `Lv4` 保持为干净的基线，
> 便于对比与复现。
「如果你发现在2026-11-28_18-44这个日志中显示的task为Go2run-lv4,那是因为我还没有来得及吧相关的奖励独立到lv5.」

## 项目结构

任务系列位于 `src/Go2Run/tasks`。在基于 Manager 的任务系列中，任务共用的 MDP 项位于 `mdp`，机器人专属的场景、
注册信息和智能体配置位于 `config/Go2`。新增机器人时，可创建与 `config/Go2` 同级的目录；新增任务时，可创建新的
任务系列目录。

## 项目资源

请将项目自有的 USD 文件及相关数据放在 `src/Go2Run/assets/data` 下。资源模块提供了一个稳定路径，在可编辑的源码
检出目录和已安装的 wheel 中均可使用：

```python
from Go2Run.assets import GO2RUN_ASSETS_DIR

robot_usd_path = GO2RUN_ASSETS_DIR / "robots" / "my_robot.usd"
```

请将资源配置放在 `Go2Run.assets` 包中，并将 `str(robot_usd_path)` 传给要求字符串类型的配置字段。项目的
`.gitattributes` 已为 USD 文件配置 Git LFS；添加大型二进制资源前，请先安装 Git LFS。

## 开发

通过项目环境运行注册测试和代码质量检查：

```bash
uv run pytest
uv run pre-commit run --all-files
```

Isaac Lab 仓库中 `source/isaaclab_tasks/test` 下的测试辅助工具不属于已安装的 `isaaclab_tasks` 包。请将测试夹具保留
在本项目中，并使用 Isaac Lab 的公开 API。如果复制 `env_test_utils.py`，它就会成为本项目的 vendored 代码，需要自行
跟踪其上游变化。

配置 VS Code 或 Cursor 时，请运行 `setup_python_env` 任务，或直接执行对应命令：

```bash
uv run isaaclab --editor
```

该命令会选择当前解释器并生成一个被 Git 忽略的 `pyrightconfig.json`。生成的配置继承项目中已提交的 Pyright 设置，
并添加 Isaac Sim 扩展、本项目的 `src` 根目录，以及在当前 Python 环境中找到的 Isaac Lab 包。VS Code 中的 Pylance
和 Cursor 中的 basedpyright 均可使用此配置。

在 VS Code 中使用 Pylance，并选择运行上述设置命令时使用的解释器。在 Cursor 中，请安装
[basedpyright 扩展](https://marketplace.visualstudio.com/items?itemName=detachhead.basedpyright)来替代 Pylance，
选择相同的解释器，然后重新加载窗口。两个语言服务器都会读取 `pyrightconfig.json`。

使用 `isaacsim` extra 时，生成编辑器配置也要包含该 extra，以便命令找到 Isaac Sim 安装目录：

```bash
uv run --extra isaacsim isaaclab --editor
```

如果 Isaac Sim 二进制安装目录不在项目环境中，请显式提供其路径：

```bash
# Linux
uv run isaaclab --editor --isaac_path <isaac-sim-path>

# Windows
uv run isaaclab --editor --isaac_path <isaac-sim-path>
```

## Isaac Sim UI 扩展

将项目根目录添加到 Isaac Sim Extension Manager 的搜索路径中，刷新后在 `Third Party` 下启用该扩展。通过项目的
`isaacsim` extra 启动 Isaac Sim，以确保 UI 依赖可用。Kit 会通过 `config/extension.toml` 加载
`src/Go2Run/ui_extension_example.py`。

## 故障排查

如果 Pylance 或 basedpyright 无法解析模块，请确认当前选择的解释器与运行设置命令时使用的解释器一致，然后重新加载
编辑器窗口。若需添加缺失的扩展或减少索引内存占用，请编辑根目录 `pyrightconfig.json` 中的 `extraPaths` 数组，并移除
本项目不使用的模拟器扩展目录。
