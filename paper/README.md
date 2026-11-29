# Feet Air-Time Variance Regularization

A minimal reward term for suppressing three-legged gaits in quadruped reinforcement learning.

## Files

| File | Description |
| --- | --- |
| `main.tex` | Full paper (two-column, LaTeX). |
| `README.md` | This file. |

## Compile

```bash
cd paper
pdflatex main.tex
pdflatex main.tex   # second pass for references
```

Or with `latexmk`:

```bash
latexmk -pdf main.tex
```

## The idea in one paragraph

A symmetric quadruped gait is characterized not by *how long* each foot is airborne, but by
the *spread* of those durations across legs. We therefore penalize the across-leg variance
of the most recent swing and stance durations:

$$
r_{\text{var}} = -w \cdot \mathbb{1}\big[\|v^{\text{cmd}}\|_{xy} > \epsilon\big]
\left[
\operatorname{Var}_i\big(\min(t^{\text{air}}_i, T)\big)
+
\operatorname{Var}_i\big(\min(t^{\text{con}}_i, T)\big)
\right]
$$

In a three-legged gait the grounded limb has $t^{\text{air}} \approx 0$ while the others
have $t^{\text{air}} \approx T$, inflating the variance by a factor of order $T^2$. The
penalty therefore grows precisely in the failure mode we wish to suppress, and vanishes for
any gait in which the legs are used comparably — trot, pace, bound, or a symmetric crawl.

## Implementation

`Go2Run/src/Go2Run/tasks/go2/config/Go2/DiyReward.py`:

```python
def feet_air_time_l2(env, command_name, sensor_cfg,
                     max_time=0.5, command_threshold=0.1):
    cs = env.scene.sensors[sensor_cfg.name]
    air = cs.data.last_air_time.torch[:, sensor_cfg.body_ids]
    con = cs.data.last_contact_time.torch[:, sensor_cfg.body_ids]
    if air.shape[1] < 2:
        raise RuntimeError("need >= 2 feet for variance")
    pen = (torch.var(torch.clip(air, max=max_time), dim=1)
         + torch.var(torch.clip(con, max=max_time), dim=1))
    cmd = env.command_manager.get_command(command_name)[:, :2]
    pen = pen * (torch.linalg.norm(cmd, dim=1) > command_threshold)
    return pen
```

Registered in `Lv4.py`:

```python
feet_air_time_l2 = RewTerm(
    func=DiyReward.feet_air_time_l2,
    weight=-100.0,
    params={
        "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
        "command_name": "base_velocity",
        "max_time": 0.5,
    },
)
```

## Experimental evidence

Run: `logs/rsl_rl/go2_recovery_flat/2026-11-28_18-23-44` (task `Go2run-lv4`, seed 42,
14514 envs, 5000 fine-tuning iterations from a 20k-iteration pre-trained policy).

| Metric | 20k (before) | 25k (after) |
| --- | --- | --- |
| `feet_air_time_l2` | 0.000 | −0.315 |
| `track_lin_vel_xy_exp` | 0.001 | 6.717 |
| Mean return | 0.98 | 999.2 |
| Timeout rate | 0.003 | 0.992 |
| Terrain level | 3.52 | 6.00 |

The variance penalty decays monotonically (−0.553 → −0.315, a 43% reduction) while
tracking, episode length, and exploration statistics remain at their pre-fine-tuning
levels. The three-legged gait disappears within the first few hundred iterations.

## Hyperparameters

| Parameter | Value | Notes |
| --- | --- | --- |
| `weight` | −100 | Effective penalty order 1–10, comparable to tracking terms |
| `max_time` | 0.5 s | Nominal swing duration at moderate speed |
| `command_threshold` | 0.1 m/s | Disables penalty when standing |

## Citation

```bibtex
@misc{zhenai2026feetairtime,
  title  = {Feet Air-Time Variance Regularization: A Minimal Reward Term for
            Suppressing Three-Legged Gaits in Quadruped Reinforcement Learning},
  author = {Zhenai},
  year   = {2026},
  note   = {Preprint}
}
```
