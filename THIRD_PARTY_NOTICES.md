# Third-party notices

The [root license](LICENSE) applies to original DIG contributions. The
following components retain their upstream terms and attribution.

## Model and training code

| Component | Use in DIG | Upstream license |
| --- | --- | --- |
| [Emu3](https://github.com/baaivision/Emu3) | [Local implementation](emu3/) with video prompts, robot state conditioning, feature fusion and an action expert | [Apache-2.0](emu3/LICENSE) |
| [Isaac-GR00T N1.7](https://github.com/NVIDIA/Isaac-GR00T/blob/23ace64f17aa5015259b8609d371eb61a357c776/gr00t/model/modules/dit.py) | [DiT](models/policy_head/dit.py) with optional image-only cross-attention | [Apache-2.0](LICENSE) |
| [Physical Intelligence FAST](https://huggingface.co/physical-intelligence/fast) | [Action tokenizer](pretrain/fast/) with modified decoding | [Apache-2.0](LICENSE) |
| [OpenVLA](https://github.com/openvla/openvla) | [Action tokenization](models/tokenizer/action_tokenizer.py) and [LIBERO evaluation helpers](evaluation/libero_utils.py) | [MIT](third_party/licenses/OpenVLA.txt) |
| [Voltron](https://github.com/siddk/voltron-robotics) | [Normalization, gated MLP and attention pooling utilities](emu3/mllm/transformer_utils.py) | [MIT](third_party/licenses/Voltron.txt) |

The training and evaluation code builds on
[UniVLA](https://github.com/baaivision/UniVLA/tree/a91ee5f269d7ad46d46635ee6481d2eb655b4af9),
including its [noise scheduler](models/policy_head/noise_schedulers.py),
Emu3 and FAST adaptations, and evaluation code under
[`reference/RoboVLMs`](https://github.com/baaivision/UniVLA/tree/a91ee5f269d7ad46d46635ee6481d2eb655b4af9/reference/RoboVLMs).
We found no repository-wide license in that UniVLA revision. The DIG license
does not grant rights to UniVLA's original contributions.

## Simulation

| Component | Use in DIG | Upstream license |
| --- | --- | --- |
| [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) | [HIT-Bench](third_party/HIT-Bench/) adapts the task registry, scenes and simulator runtime | [MIT](third_party/HIT-Bench/LICENSE) |
| [robosuite](https://github.com/ARISE-Initiative/robosuite) | [Customized simulator](third_party/robosuite/) with joint control, robot and arena changes | [MIT and MuJoCo notice](third_party/robosuite/LICENSE) |
| [dm_control](https://github.com/google-deepmind/dm_control) and [MuJoCo](https://github.com/google-deepmind/mujoco) | Rendering contexts and simulator bindings in robosuite | [Apache-2.0](LICENSE) |
| [robomimic](https://github.com/ARISE-Initiative/robomimic) | Logging helpers in robosuite | [MIT](third_party/licenses/robomimic.txt) |
| [mujoco-py](https://github.com/openai/mujoco-py/tree/ab86d331c9a77ae412079c6e58b8771fe63747fc) | Portions of [robosuite bindings](third_party/robosuite/robosuite/utils/binding_utils.py) | [MIT](third_party/licenses/mujoco-py.txt) |

See the [simulator notes](third_party/README.md) for details. Individual
meshes, textures and other scene assets may have separate terms.
