# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Go2 Lv5：在 Lv4 的基础上，把「步态奖励项」单独抽离出来。

本文件只负责步态相关的两个奖励项：
  1. ``feet_gait``          —— 官方单脚支撑步态奖励（默认关闭，见下方注释）
  2. ``feet_air_time_l2``   —— 自定义四腿腾空时间方差惩罚，抑制「三条腿走路」

其余奖励项（速度跟踪、正则化等）全部继承自 ``Lv4.Go2Lv4RewardsCfg``，
因此修改步态策略时只需改动本文件，不会影响 Lv4 的基线配置。
"""

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity import mdp as velocity_mdp

from . import DiyReward
from .Lv4 import Go2Lv4EnvCfg, Go2Lv4RewardsCfg


@configclass
class Go2Lv5RewardsCfg(Go2Lv4RewardsCfg):
    """Lv4 奖励配置 + 独立的步态奖励项。

    继承 ``Go2Lv4RewardsCfg`` 后，所有非步态奖励项（速度跟踪、力矩/加速度/动作变化率
    正则化、关节限位等）自动沿用 Lv4 的取值，无需重复声明。
    """

    # ------------------------------------------------------------------
    # 步态奖励项 1：官方单脚支撑步态奖励（默认关闭）
    # ------------------------------------------------------------------
    # 奖励抬脚时间，并保证任意时刻只有一只脚处于支撑相（单脚支撑）。
    # 注意：单脚支撑约束对四足机器人会禁止对角小跑，通常不建议启用，
    # 此处保留以便做消融对比实验。
    feet_gait = RewTerm(
        func=velocity_mdp.feet_air_time_positive_biped,
        weight=0.25,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "command_name": "base_velocity",
            "threshold": 0.4,
        },
    )

    # ------------------------------------------------------------------
    # 步态奖励项 2：自定义四腿腾空时间方差惩罚（抑制「三条腿走路」）
    # ------------------------------------------------------------------
    # 惩罚四条腿抬脚时间不均衡。方差越小越好，故权重为负。
    # 实现见 ``DiyReward.feet_air_time_l2``。
    feet_air_time_l2 = RewTerm(
        func=DiyReward.feet_air_time_l2,
        weight=-1.0e2,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "command_name": "base_velocity",
            "max_time": 0.5,
        },
    )


@configclass
class Go2Lv5EnvCfg(Go2Lv4EnvCfg):
    """Go2 粗糙地形速度跟踪环境（Lv4）+ 独立步态奖励配置。"""

    rewards: Go2Lv5RewardsCfg = Go2Lv5RewardsCfg()
