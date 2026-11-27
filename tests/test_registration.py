# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the project's task registrations."""

import math
from importlib import import_module

import gymnasium as gym

import Go2Run.tasks  # noqa: F401


def test_task_registrations():
    """The project tasks must expose valid environment and agent entry points."""
    expected = {
        "Go2run-lv0": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "Go2Run.tasks.go2.config.Go2.Lv0:Go2Lv0EnvCfg",
            "default_agent": "rsl_rl",
        },
        "Go2run-lv1": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "Go2Run.tasks.go2.config.Go2.Lv1:Go2Lv1EnvCfg",
            "default_agent": "rsl_rl",
        },
        "Go2run-lv2": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "Go2Run.tasks.go2.config.Go2.Lv2:Go2Lv2EnvCfg",
            "default_agent": "rsl_rl",
        },
        "Go2run-lv3": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "Go2Run.tasks.go2.config.Go2.Lv3:Go2Lv3EnvCfg",
            "default_agent": "rsl_rl",
        },
        "Go2run-lv4": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "Go2Run.tasks.go2.config.Go2.Lv4:Go2Lv4EnvCfg",
            "default_agent": "rsl_rl",
        },
        "Go2run-lv4-demo": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "Go2Run.tasks.go2.config.Go2.Lv4Demo:Go2Lv4DemoEnvCfg",
            "default_agent": "rsl_rl",
        },
    }

    for task_id, expected_values in expected.items():
        spec = gym.spec(task_id)
        assert spec.entry_point == expected_values["entry_point"]
        assert spec.kwargs["env_cfg_entry_point"] == expected_values["env_cfg_entry_point"]
        module_name, class_name = expected_values["env_cfg_entry_point"].split(":")
        assert hasattr(import_module(module_name), class_name)
        if "default_agent" in expected_values:
            assert spec.kwargs["default_agent"] == expected_values["default_agent"]


def test_all_levels_use_height_scan_and_lv4_uses_rough_terrain():
    """All task levels expose terrain height scans; Lv4 adds generated rough terrain."""
    for level in range(5):
        module = import_module(f"Go2Run.tasks.go2.config.Go2.Lv{level}")
        env_cfg = getattr(module, f"Go2Lv{level}EnvCfg")()
        assert env_cfg.scene.height_scanner.ray_alignment == "yaw"
        assert env_cfg.scene.height_scanner.pattern_cfg.resolution == 0.1
        assert env_cfg.scene.height_scanner.pattern_cfg.size == [1.6, 1.0]
        assert env_cfg.observations.policy.height_scan.params["sensor_cfg"].name == "height_scanner"
        assert env_cfg.observations.policy.height_scan.noise.n_min == -0.1
        assert env_cfg.observations.policy.height_scan.noise.n_max == 0.1

        if level == 4:
            assert env_cfg.scene.terrain.terrain_type == "generator"
            assert env_cfg.scene.terrain.terrain_generator.sub_terrains
            assert env_cfg.curriculum.terrain_levels.func.__name__ == "terrain_levels_vel"
            assert env_cfg.scene.terrain.max_init_terrain_level == 5
            assert env_cfg.scene.terrain.terrain_generator.curriculum
            terrains = env_cfg.scene.terrain.terrain_generator.sub_terrains
            assert terrains["boxes"].grid_height_range == (0.025, 0.1)
            assert terrains["random_rough"].noise_range == (0.01, 0.06)
            assert terrains["random_rough"].noise_step == 0.01
            assert terrains["pyramid_stairs"].step_height_range == (0.025, 0.12)
            assert terrains["pyramid_stairs_inv"].step_height_range == (0.025, 0.12)


def test_lv4_uses_standalone_rough_terrain_rewards():
    """Lv4 reward terms match the official Go2 rough-terrain task without Lv0 inheritance."""
    from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG

    from Go2Run.tasks.go2.config.Go2.Lv0 import RewardsCfg
    from Go2Run.tasks.go2.config.Go2.Lv4 import Go2Lv4EnvCfg, Go2Lv4RewardsCfg

    env_cfg = Go2Lv4EnvCfg()
    rewards = env_cfg.rewards

    assert not issubclass(Go2Lv4RewardsCfg, RewardsCfg)
    assert rewards.track_lin_vel_xy_exp.weight == 10.0
    assert rewards.track_ang_vel_z_exp.weight == 7.5
    assert rewards.feet_air_time.weight == 0.01
    assert rewards.feet_air_time.params["sensor_cfg"].body_names == ".*_foot"
    assert rewards.undesired_contacts is None
    assert rewards.dof_torques_l2.weight == -0.0002
    assert rewards.action_rate_l2.weight == -0.005
    assert rewards.base_height_l2.weight == 0.0
    assert rewards.base_height_l2.params["sensor_cfg"].name == "height_scanner"
    assert ROUGH_TERRAINS_CFG.sub_terrains["boxes"].grid_height_range == (0.05, 0.2)


def test_lv4_demo_inherits_official_rough_task_and_combines_randomizations():
    """Lv4 demo keeps the official rough task and layers in Go2Run reset randomizations."""
    from isaaclab_tasks.core.velocity.config.go2.rough_env_cfg import UnitreeGo2RoughEnvCfg

    from Go2Run.tasks.go2.config.Go2.Lv4Demo import Go2Lv4DemoEnvCfg

    cfg = Go2Lv4DemoEnvCfg()
    events = cfg.events

    assert isinstance(cfg, UnitreeGo2RoughEnvCfg)
    assert cfg.scene.terrain.max_init_terrain_level == 5
    assert cfg.scene.terrain.terrain_generator.curriculum
    assert events.physics_material is not None
    assert events.add_base_mass is not None
    assert events.base_com is not None
    assert events.reset_robot_joints is not None
    assert events.reset_base.params["pose_range"]["z"] == (1.5, 2.5)
    assert events.reset_base.params["pose_range"]["roll"] == (-math.pi / 3, math.pi / 3)
    assert events.reset_base.params["pose_range"]["pitch"] == (-math.pi / 3, math.pi / 3)
    assert events.reset_base.params["velocity_range"]["z"] == (-0.5, 0.5)
    assert events.push_robot.interval_range_s == (2.0, 5.0)
    assert events.push_robot.params["velocity_range"] == {"x": (-1.0, 1.0), "y": (-1.0, 1.0)}

    command = cfg.commands.base_velocity
    assert command.ranges.lin_vel_x == (-1.0, 5.0)
    assert command.ranges.lin_vel_y == (-1.0, 1.0)
    assert command.ranges.ang_vel_z == (-1.0, 1.0)
    assert command.ranges.heading == (-math.pi, math.pi)
    assert command.rel_standing_envs == 0.25

    assert cfg.observations.policy.base_lin_vel.noise.n_min == -0.1
    assert cfg.observations.policy.base_ang_vel.noise.n_min == -0.2
    assert cfg.observations.policy.height_scan.noise.n_max == 0.1
