# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab.visualizers import VisualizerCfg

from ... import mdp
from .Lv0 import Go2Lv0EnvCfg


@configclass
class ObservationsCfg:

    @configclass
    class PolicyCfg(ObsGroup):
    # 基线线性速度观测项，添加噪声范围在[-0.1, 0.1]之间
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1))
    # 基线角速度观测项，添加噪声范围在[-0.2, 0.2]之间
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
    # 投影重力观测项，添加噪声范围在[-0.05, 0.05]之间
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
    # 速度命令观测项，使用generated_commands函数，参数为base_velocity
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
    # 关节位置观测项，添加噪声范围在[-0.01, 0.01]之间
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
    # 关节速度观测项，添加噪声范围在[-1.5, 1.5]之间
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5))
    # 动作观测项，使用last_action函数
        actions = ObsTerm(func=mdp.last_action)
        height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            noise=Unoise(n_min=-0.1, n_max=0.1),
            clip=(-1.0, 1.0),
        )

        def __post_init__(self) -> None:
        # 启用数据损坏功能
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class Go2Lv1EnvCfg(Go2Lv0EnvCfg):
    """Go2Run's standalone Go2 recovery and flat-ground walking environment."""
    observations: ObservationsCfg = ObservationsCfg()

    def __post_init__(self) -> None:
        self.decimation = 4
        self.episode_length_s = 40.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.use_newton_actuators = True
        self.sim.physics_material = self.scene.ground.spawn.physics_material
        self.scene.contact_forces.update_period = self.sim.dt
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(12, 12, 6), lookat=(2, 2, 0.5))
