# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.physics import PhysxAutoCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab.visualizers import VisualizerCfg
from isaaclab_newton.physics import KaminoPADMMSolverCfg, MJWarpSolverCfg, NewtonCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_physx.physics import PhysxCfg

from isaaclab_tasks.utils import PresetCfg

from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG

from ... import mdp


@configclass
class Go2PhysicsCfg(PresetCfg):
    """物理配置类，用于配置Go2机器人的物理引擎参数"""
    # IsaacSim PhysX配置
    isaacsim_physx: PhysxCfg = PhysxCfg()
    # Omniverse PhysX配置
    ovphysx: OvPhysxCfg = OvPhysxCfg()
    # PhysX自动配置，基于IsaacSim和Omniverse的PhysX配置
    physx: PhysxAutoCfg = PhysxAutoCfg(isaacsim_physx=isaacsim_physx, ovphysx=ovphysx)
    # Newton引擎的MJWarp求解器配置
    newton_mjwarp: NewtonCfg = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            njmax=196,             # 提高约束容量，避免nefc溢出
            nconmax=35,
            cone="pyramidal",      # 锥体类型
            impratio=1.0,          # 改进比率
            integrator="implicitfast",  # 积分器类型
        ),
        num_substeps=2,        # 调试模式开关
        debug_mode=False,
        use_cuda_graph=True,     # 是否使用CUDA图加速
    )
    # Newton引擎的Kamino PADMMSolver配置
    newton_kamino: NewtonCfg = NewtonCfg(
        solver_cfg=KaminoPADMMSolverCfg(max_contacts_per_world=64),
        debug_mode=False,
        use_cuda_graph=True,
    )
    default: NewtonCfg = newton_mjwarp


@configclass
class Go2SceneCfg(InteractiveSceneCfg):

    """
    Go2机器人的场景配置类，继承自InteractiveSceneCfg。
    用于定义Go2机器人仿真环境中的各种元素和参数。
    """
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(
            size=(100.0, 100.0),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=1.0,
                dynamic_friction=1.0,
            ),
        ),
    )
    # 地形配置，可以是TerrainImporterCfg类型或None
    terrain: TerrainImporterCfg | None = None
    # 机器人配置，使用预定义的UNITREE_GO2_CFG，并设置prim_path
    robot: ArticulationCfg = UNITREE_GO2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    # 接触传感器配置，用于监测机器人与环境的接触
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/[^/]*",
        history_length=3,
        track_air_time=True,
    )
    # 高度扫描器配置，用于测量机器人周围的高度信息
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
    )
    # 穹顶光源配置，用于场景照明
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.9), intensity=500.0),
    )


@configclass
class CommandsCfg:

    """
    命令配置类，用于设置机器人运动命令的参数
    """
    # 基础速度命令配置
    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot",  # 指定控制的机器人资产名称
        resampling_time_range=(10.0, 10.0),  # 命令重新采样的时间范围
        rel_standing_envs=0.02,  # 相对站立环境参数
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
class ActionsCfg:
    """Joint position targets for all Go2 leg joints."""

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        scale=0.25,
        use_default_offset=True,
    )


@configclass
class ObservationsCfg:

    @configclass
    class PolicyCfg(ObsGroup):
    # 基线线性速度观测项，添加噪声范围在[-0.1, 0.1]之间
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
    # 基线角速度观测项，添加噪声范围在[-0.2, 0.2]之间
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
    # 投影重力观测项，添加噪声范围在[-0.05, 0.05]之间
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
    # 速度命令观测项，使用generated_commands函数，参数为base_velocity
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
    # 关节位置观测项，添加噪声范围在[-0.01, 0.01]之间
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
    # 关节速度观测项，添加噪声范围在[-1.5, 1.5]之间
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
    # 动作观测项，使用last_action函数
        actions = ObsTerm(func=mdp.last_action)
        # 创建一个观测终端(ObsTerm)对象，用于高度扫描功能
        height_scan = ObsTerm(
            # 指定观测函数为mdp模块中的height_scan函数
            func=mdp.height_scan,
            # 设置函数参数，包含一个场景实体配置，名称为"height_scanner"
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            # 添加噪声参数，噪声值在-0.1到0.1之间均匀分布
            noise=Unoise(n_min=-0.1, n_max=0.1),
            # 设置观测值的裁剪范围，最小值为-1.0，最大值为1.0
            clip=(-1.0, 1.0),
        )

        def __post_init__(self) -> None:
        # 启用数据损坏功能
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()

@configclass
class RewardsCfg:

    """
    奖励配置类，用于定义各种奖励项及其权重参数。
    每个奖励项都使用RewTerm类进行实例化，包含函数、权重和参数。
    """
    # 跟踪线速度XY方向的指数奖励项
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp,  # 奖励计算函数
        weight=1.5,
        params={"command_name": "base_velocity", "std": math.sqrt(0.25)},  # 函数参数
    )
    # 跟踪角速度Z方向的指数奖励项
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp,
        weight=0.75,
        params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
    )
# 使用RewTerm类定义多个奖励项，每个项都包含一个函数、权重和可能的参数
    # 定义平面方向L2惩罚项，权重为-2.5，用于控制机器人的平面方向
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-2.5)
    # 定义基础高度L2惩罚项，权重为-10.0，目标高度设置为0.4，用于控制机器人基础高度
    base_height_l2 = RewTerm(func=mdp.base_height_l2, weight=-10.0, params={"target_height": 0.4})
    # 定义线性速度Z方向L2惩罚项，权重为-2.0，用于控制机器人在Z方向上的线性速度
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
    # 定义角速度XY平面L2惩罚项，权重为-0.05，用于控制机器人在XY平面上的角速度
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    # 定义关节扭矩L2惩罚项，权重为-0.0002，用于控制机器人的关节扭矩
    dof_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=-0.0002)
    # 定义关节加速度L2惩罚项，权重为-2.5e-7，用于控制机器人的关节加速度
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    # 定义动作变化率L2惩罚项，权重为-0.005，用于控制机器人动作的变化率
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.005)
    # 定义关节位置限制项，权重为0.0，用于确保关节位置在允许范围内
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-1.0)


@configclass
class TerminationsCfg:
    # 定义超时终止条件
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # 定义不良方向终止条件
    # 参数设置：限制角度为150度（转换为弧度）
    bad_orientation = DoneTerm(
        func=mdp.bad_orientation,
        params={"limit_angle": math.radians(150.0)},
    )


@configclass
class Go2Lv0EnvCfg(ManagerBasedRLEnvCfg):
    """Go2Run's standalone Go2 recovery and flat-ground walking environment."""

    sim: SimulationCfg = SimulationCfg(physics=Go2PhysicsCfg())
    scene: Go2SceneCfg = Go2SceneCfg(num_envs=4096*3, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:
        self.sim.physics = PhysxCfg(gpu_max_rigid_patch_count=100 * 2**15)
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.use_newton_actuators = True
        if self.scene.terrain is not None:
            self.sim.physics_material = self.scene.terrain.physics_material
        else:
            self.sim.physics_material = self.scene.ground.spawn.physics_material
        self.scene.contact_forces.update_period = self.sim.dt
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(12, 12, 3), lookat=(0, 0, 0))
