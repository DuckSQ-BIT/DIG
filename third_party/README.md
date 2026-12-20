# Simulation runtime

The evaluation launcher adds these source directories to PYTHONPATH before
loading the model. Keep both directories when moving DIG.

- [HIT-Bench](HIT-Bench/LICENSE) contains the customized LIBERO runtime,
  task registry, BDDL files, initial simulator states, objects and scenes.
  Upstream project: https://github.com/Lifelong-Robot-Learning/LIBERO
- [robosuite](robosuite/LICENSE) contains the local robosuite 1.4.0 variant
  used for evaluation, including joint control, Panda and arena changes.
  Upstream project: https://github.com/ARISE-Initiative/robosuite

## Supported evaluation

This snapshot supports the 14 HIT-Bench tasks on the Franka Panda.
The launcher passes `Panda` to HIT-Bench, which instantiates `MountedPanda`
with the Rethink pedestal and Panda gripper. The policy uses joint position
control and the two 256 × 256 MuJoCo cameras `robosplatview_3` and `robosplatview_4`.

| Suite | Tasks | Initial states per task | Reference mapping |
| --- | ---: | ---: | --- |
| `libero_dig_seen` | 6 | 20 | [Seen](../configs/ref_tasks_seen.json) |
| `libero_dig_unseen` | 8 | 20 | [Unseen](../configs/ref_tasks_unseen.json) |

The [task registry](HIT-Bench/libero/libero/benchmark/libero_suite_task_map.py)
sets the task order. Each task has a BDDL definition under `bddl_files/`
and a matching `.pruned_init` file under `init_files/` in
[HIT-Bench/libero/libero](HIT-Bench/libero/libero/).
The 20 object types are defined in [dig_objects.py](HIT-Bench/libero/libero/envs/objects/dig_objects.py)
and use the corresponding [XML files and meshes](HIT-Bench/libero/libero/assets/dig_objects/).
Download [HIT-Data](../README.md#download-hit-data) separately for the reference videos.

The bundled runtime omits other LIBERO suites, standalone robosuite tasks,
other robot models, PyBullet IK and NVISII. Use the bundled code and assets
together to reproduce the DIG camera views and task success conditions.

`HIT-Bench/config/config.yaml` resolves relative paths from its own folder.
The launcher sets `LIBERO_ROOT` and `LIBERO_CONFIG_PATH` by default. Unset
stale overrides when moving the project. Importing LIBERO does not create
or modify a user configuration file.

Source licenses are preserved. Check individual asset terms before redistribution.
