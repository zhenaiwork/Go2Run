
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg
from isaaclab_physx.physics import PhysxCfg


from ... import mdp
from .Lv2 import Go2Lv2EnvCfg

@configclass
class CommandsCfg:

    """
    命令配置类，用于设置机器人运动命令的参数
    """
    # 基础速度命令配置
    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot",  # 指定控制的机器人资产名称
        resampling_time_range=(10.0, 10.0),  # 命令重新采样的时间范围
        rel_standing_envs=0.25,  # 相对站立环境参数
        rel_heading_envs=1.0,  # 相对朝向环境参数
        heading_command=True,  # 是否启用朝向命令
        heading_control_stiffness=0.5,  # 朝向控制刚度
        debug_vis=True,  # 是否启用可视化调试
        ranges=mdp.UniformVelocityCommandCfg.Ranges(  # 速度命令的范围配置
            lin_vel_x=(-1.0, 5.0),  # x方向线速度范围
            lin_vel_y=(-1.0, 1.0),  # y方向线速度范围
            ang_vel_z=(-1.0, 1.0),  # z方向角速度范围
            heading=(-math.pi, math.pi),  # 朝向角度范围（-π到π）
        ),
    )



@configclass
class EventCfg:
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
                "z": (1.5, 2.5),  # 默认高度0.4米上加偏移，使初始高度范围为0至1.5米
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


@configclass
class Go2Lv3EnvCfg(Go2Lv2EnvCfg):
    """Go2Run's standalone Go2 recovery and flat-ground walking environment."""
    events: EventCfg = EventCfg()
    def __post_init__(self) -> None:

        """初始化后处理方法，用于设置仿真环境的各种参数"""
        self.sim.physics = PhysxCfg(gpu_max_rigid_patch_count=100 * 2**15)
        self.decimation = 4  # 每个回合的持续时间（秒）  # 降采样率，控制仿真步数
        self.episode_length_s = 60.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.use_newton_actuators = True
        if self.scene.terrain is not None:
            self.sim.physics_material = self.scene.terrain.physics_material
        else:
            self.sim.physics_material = self.scene.ground.spawn.physics_material
        self.scene.contact_forces.update_period = self.sim.dt
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(12, 12, 6), lookat=(2, 2, 0.5))
