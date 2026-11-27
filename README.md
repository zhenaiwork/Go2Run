# Go2Run

Go2Run 是基于标准 uv `src` 布局、可安装的 Isaac Lab 下游任务包。

已注册的任务：
- `Go2run-lv0`：平地速度跟踪和跌倒恢复。
- `Go2run-lv1`–`Go2run-lv3`：逐步增加观测噪声、物理随机化和跌倒姿态范围。
- `Go2run-lv4`：参考 Isaac Lab 官方 Go2 rough-terrain 示例配置独立奖励项、Go2 尺寸地形和地形难度课程，训练复杂地形行走。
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
