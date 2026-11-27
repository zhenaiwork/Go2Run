# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""自定义奖励函数集合(DIY rewards)。

本文件用于存放项目自研的奖励项，避免污染 Isaac Lab 官方 mdp 模块。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors import ContactSensor


def feet_air_time_l2(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    max_time: float = 0.5,
    command_threshold: float = 0.1,
) -> torch.Tensor:
    """惩罚四条腿抬脚时间不均衡（用于抑制“三条腿走路”）。

    思路：正常四足动物的四条腿在空中停留的时间比较接近，因此四条腿的
    ``last_air_time`` 之间的方差应当很小。若某条腿长期不抬起（三条腿走路），
    该腿的抬脚时间会明显小于其它腿，方差随之变大。这里以方差作为惩罚项，
    配合负权重即可抑制“抬起单条腿/拖着一条腿走”的行为。

    Args:
        env: 环境实例。
        command_name: 速度命令名称，用于在零命令（站立）时关闭该惩罚。
        sensor_cfg: 接触传感器配置，``body_names`` 需覆盖全部四条腿的足端。
        max_time: 抬脚时间的截断上限 [s]，避免个别超长腾空主导方差。
        command_threshold: 线速度命令范数阈值，低于该值视为站立，惩罚置零。

    Returns:
        形状为 ``(num_envs,)`` 的惩罚值（非负），使用时请配置负权重。

    Raises:
        RuntimeError: 当 ``sensor_cfg`` 解析出的刚体数量少于 2 时（方差无意义）。
    """
    # 取出接触传感器
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    # 每条腿最近一次腾空时长 [num_envs, num_feet]
    last_air_time = contact_sensor.data.last_air_time.torch[:, sensor_cfg.body_ids]
    # 每条腿最近一次触地时长 [num_envs, num_feet]
    last_contact_time = contact_sensor.data.last_contact_time.torch[:, sensor_cfg.body_ids]

    # body_ids 可能是切片，按实际解析出的刚体数量判断
    num_feet = last_air_time.shape[1]
    if num_feet < 2:
        raise RuntimeError(
            f"'feet_air_time_l2' 至少需要两个刚体来计算方差，但 '{sensor_cfg.name}' 只解析到 {num_feet} 个。"
            " 请把 sensor_cfg 的 body_names 覆盖到全部足端。"
        )

    # 抬脚时间与触地时间分别截断后求方差，二者相加作为不均衡程度
    penalty = torch.var(torch.clip(last_air_time, max=max_time), dim=1) + torch.var(
        torch.clip(last_contact_time, max=max_time), dim=1
    )

    # 站立（零命令）时不施加惩罚
    penalty *= torch.linalg.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > command_threshold
    return penalty
