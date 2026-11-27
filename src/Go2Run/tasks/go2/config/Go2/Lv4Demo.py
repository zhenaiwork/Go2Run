# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity.config.go2.rough_env_cfg import UnitreeGo2RoughEnvCfg
from isaaclab_tasks.core.velocity.velocity_env_cfg import EventsCfg as RoughEventsCfg

from ... import mdp
from .Lv3 import CommandsCfg as Go2RunCommandsCfg


@configclass
class Go2Lv4DemoEventsCfg(RoughEventsCfg):
    """
    Go2机器人Lv4级别演示事件配置类
    继承自RoughEventsCfg，用于定义高级别的机器人事件配置
    """
    # 重置基础事件配置：将机器人重置到随机位置和姿态
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (1.5, 2.5),
                "roll": (-math.pi / 3, math.pi / 3),
                "pitch": (-math.pi / 3, math.pi / 3),
                "yaw": (-math.pi, math.pi),
            },
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (-0.5, 0.5),
                "roll": (-0.5, 0.5),
                "pitch": (-0.5, 0.5),
                "yaw": (-0.5, 0.5),
            },
        },
    )
    # 添加外部随机推力
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(2.0, 5.0),
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "velocity_range": {"x": (-1.0, 1.0), "y": (-1.0, 1.0)},
        },
    )


@configclass
class Go2Lv4DemoEnvCfg(UnitreeGo2RoughEnvCfg):
    """Official Go2 rough-terrain task with Go2Run Lv0-Lv4 randomizations."""

    events: Go2Lv4DemoEventsCfg = Go2Lv4DemoEventsCfg()
    commands: Go2RunCommandsCfg = Go2RunCommandsCfg()
