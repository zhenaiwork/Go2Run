# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg


from ... import mdp
from .Lv1 import Go2Lv1EnvCfg


@configclass
class EventCfg:
    # 物理材质配置项
    # 使用随机化刚体材质函数，在启动时执行
    # 配置参数包括机器人实体、摩擦系数和恢复系数的范围，以及分桶数量
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),  # 机器人实体配置，匹配所有身体部位
            "static_friction_range": (0.8, 0.8),
            "dynamic_friction_range": (0.6, 0.6),  # 恢复系数范围
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )
    # 基座重置配置项
    # 使用均匀分布重置根状态函数，在重置时执行
    # 配置参数包括位置和姿态的范围，以及线速度和角速度的范围
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {  # 位置和姿态范围
                "x": (-0.5, 0.5),  # X轴位置范围
                "y": (-0.5, 0.5),  # Y轴位置范围
                "roll": (-math.pi / 3, math.pi / 3),
                "pitch": (-math.pi / 3, math.pi / 3),  # 俯仰角范围
                "yaw": (-math.pi, math.pi),  # 偏航角范围
            },
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (-0.5, 0.5),  # Z轴速度范围
                "roll": (-0.5, 0.5),
                "pitch": (-0.5, 0.5),
                "yaw": (-0.5, 0.5),  # 偏航角速度范围
            },
        },
    )
    # 机器人关节重置配置项
    # 使用按比例重置关节函数，在重置时执行
    # 配置参数包括机器人实体、位置缩放范围和速度范围
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "position_range": (0.5, 1.5),
            "velocity_range": (0.0, 0.0),
        },
    )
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
class Go2Lv2EnvCfg(Go2Lv1EnvCfg):
    """Go2Run's standalone Go2 recovery and flat-ground walking environment."""
    events: EventCfg = EventCfg()
    def __post_init__(self) -> None:

        """初始化后处理方法，用于设置仿真环境的各种参数"""
        self.decimation = 4  # 每个回合的持续时间（秒）  # 降采样率，控制仿真步数
        self.episode_length_s = 40.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.use_newton_actuators = True
        if self.scene.terrain is not None:
            self.sim.physics_material = self.scene.terrain.physics_material
        else:
            self.sim.physics_material = self.scene.ground.spawn.physics_material
        self.scene.contact_forces.update_period = self.sim.dt
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(12, 12, 6), lookat=(2, 2, 0.5))
