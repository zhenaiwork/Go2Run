# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import copy
import math

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg
from isaaclab_physx.physics import PhysxCfg

from isaaclab_tasks.core.velocity import mdp as velocity_mdp

from ... import mdp
from .Lv0 import Go2SceneCfg
from .Lv3 import Go2Lv3EnvCfg

GO2_ROUGH_TERRAINS_CFG = copy.deepcopy(ROUGH_TERRAINS_CFG)
GO2_ROUGH_TERRAINS_CFG.sub_terrains["boxes"].grid_height_range = (0.025, 0.1)
GO2_ROUGH_TERRAINS_CFG.sub_terrains["random_rough"].noise_range = (0.01, 0.06)
GO2_ROUGH_TERRAINS_CFG.sub_terrains["random_rough"].noise_step = 0.01
GO2_ROUGH_TERRAINS_CFG.sub_terrains["pyramid_stairs"].step_height_range = (0.025, 0.12)
GO2_ROUGH_TERRAINS_CFG.sub_terrains["pyramid_stairs_inv"].step_height_range = (0.025, 0.12)


@configclass
class Go2Lv4SceneCfg(Go2SceneCfg):
    ground: AssetBaseCfg | None = None
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=GO2_ROUGH_TERRAINS_CFG,
        max_init_terrain_level=5,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
    )


@configclass
class Go2Lv4RewardsCfg:
    # 跟踪线速度xy的指数奖励项
    track_lin_vel_xy_exp = RewTerm(
        func=velocity_mdp.track_lin_vel_xy_exp,  # 使用的函数
        weight=10.0,  # 权重值
        params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
    )
    # 跟踪角速度z的指数奖励项
    track_ang_vel_z_exp = RewTerm(
        func=velocity_mdp.track_ang_vel_z_exp,
        weight=7.5,
        params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
    )
# 创建多个奖励项，每个项包含一个函数、权重和可能的参数
# 线性速度Z轴的L2范数奖励项，权重为-2.0，用于惩罚垂直方向的速度
    lin_vel_z_l2 = RewTerm(func=velocity_mdp.lin_vel_z_l2, weight=-2.5e-7)
# 角速度XY平面的L2范数奖励项，权重为-0.05，用于惩罚水平方向的角速度
    ang_vel_xy_l2 = RewTerm(func=velocity_mdp.ang_vel_xy_l2, weight=-0.05)
# 关节力矩的L2范数奖励项，权重为-0.0002，用于惩罚关节力矩
    dof_torques_l2 = RewTerm(func=velocity_mdp.joint_torques_l2, weight=-0.0002)
# 关节加速度的L2范数奖励项，权重为-2.5e-7，用于惩罚关节加速度
    dof_acc_l2 = RewTerm(func=velocity_mdp.joint_acc_l2, weight=-2.5e-7)
# 动作变化率的L2范数奖励项，权重为-0.005，用于惩罚动作的快速变化
    action_rate_l2 = RewTerm(func=velocity_mdp.action_rate_l2, weight=-0.005)
# 脚部悬空时间的奖励项，权重为0.01，用于奖励脚部悬空时间
    feet_air_time = RewTerm(
        func=velocity_mdp.feet_air_time,
        weight=0.25,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "command_name": "base_velocity",
            "threshold": 0.5,
        },
    )
    # 注意：步态相关奖励项（feet_gait / feet_air_time_l2）已抽离到 Lv5.py，
    # 本文件仅保留基础奖励项，作为不含步态奖励的基线配置。
    # 初始化不需要的联系人变量为None
    undesired_contacts = None
    # 创建一个关于方向L2范数的奖励项，初始权重为0.0
    # 该奖励项使用velocity_mdp中的flat_orientation_l2函数
    flat_orientation_l2 = RewTerm(func=velocity_mdp.flat_orientation_l2, weight=0.0)
    # 创建一个关于关节位置限制的奖励项，初始权重为0.0
    # 该奖励项使用velocity_mdp中的joint_pos_limits函数
    dof_pos_limits = RewTerm(func=velocity_mdp.joint_pos_limits, weight=-1.0)
    # 创建一个关于基座高度L2范数的奖励项，初始权重为0.0
    # 该奖励项使用mdp中的base_height_l2函数，并设置了目标高度和传感器配置参数
    base_height_l2 = RewTerm(
        func=mdp.base_height_l2,
        weight=0.0,
        params={"target_height": 0.4, "sensor_cfg": SceneEntityCfg("height_scanner")},
    )


@configclass
class CurriculumCfg:
    terrain_levels = CurrTerm(func=velocity_mdp.terrain_levels_vel)


# @configclass
# class Go2Lv4TerminationsCfg:
#     time_out = DoneTerm(func=mdp.time_out, time_out=True)
#     base_contact = DoneTerm(
#         func=velocity_mdp.illegal_contact,
#         params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"), "threshold": 1.0},
#     )


@configclass
class Go2Lv4EnvCfg(Go2Lv3EnvCfg):
    """Go2 velocity-tracking environment for rough terrain."""

    scene: Go2Lv4SceneCfg = Go2Lv4SceneCfg(num_envs=4096 * 3, env_spacing=2.5)
    rewards: Go2Lv4RewardsCfg = Go2Lv4RewardsCfg()
    # terminations: Go2Lv4TerminationsCfg = Go2Lv4TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self) -> None:
        self.sim.physics = PhysxCfg(gpu_max_rigid_patch_count=100 * 2**15)
        self.decimation = 4
        self.episode_length_s = 80.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.use_newton_actuators = True
        self.sim.physics_material = self.scene.terrain.physics_material
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.terrain.terrain_generator.curriculum = self.curriculum.terrain_levels is not None
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(24, 24, 6), lookat=(2, 2, 0.5))
