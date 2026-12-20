# DIG · Dynamic In-Context Grounding

**Learning to Dynamically Ground Human Demonstrations for In-Context Robot Learning**

Qi Shao¹ · Guangyan Chen¹ · Pengyu Shen¹ · Zichen Zhou¹ · Xiaofan Li² · Mingyu Zhang¹ · Yi Yang¹ · Yufeng Yue¹

¹ Beijing Institute of Technology · ² Zhejiang University

[Project website](https://ducksq-bit.github.io/DIG-website/) (coming soon) · Paper (coming soon) · [DIG policy](https://huggingface.co/Duck2151/DIG-Model/tree/main/DIG) · [HIT-Data](https://huggingface.co/datasets/Duck2151/HIT-Data)

[Setup](#setup) · [Evaluation](#evaluation) · [Training](#training) · [Results](#simulation-results) · [Citation](#citation) · [Acknowledgements](#acknowledgements)

DIG uses one human demonstration to guide a robot through a manipulation task. A person and a robot can move at different speeds. At each policy call, DIG predicts which frame in a four-frame demonstration window corresponds to the robot's next observation. It uses that prediction to move the window through the video.

[![DIG pairs human demonstrations with robot trajectories, tracks progress in a local window and predicts robot actions.](docs/overview.svg)](docs/overview.svg)

This repository covers the **simulation** experiments on HIT-Bench with a Franka Panda. The Emu3 backbone processes two camera views, robot state, demonstration frames and an optional instruction. It predicts future observation tokens and the local reference index. A diffusion transformer action expert uses features from backbone layers 11, 22 and 32 (zero-based indices 10, 21 and 31) to predict seven joint increments and a gripper command per action.

## Choose a workflow

| Goal | Weights and tokenizers | Data | Entry point |
| --- | --- | --- | --- |
| Try the eight unseen tasks | DIG, vision tokenizer and Stage1 vocabulary | [Unseen archives](#unseen-evaluation-only) · 1.48 GB | [One trial per task](#evaluation) |
| Evaluate all 14 tasks | Same as above | [Seen](#seen-evaluation-only) and [unseen](#unseen-evaluation-only) · 23.05 GB | [Multi-seed evaluation](#evaluation) |
| Train from the original initialization | [UniVLA checkpoint](#training-initialization) and vision tokenizer | [Full release](#full-release) · 175.09 GB | [Training](#training) |

## Simulation results

The first column of results comes from Table 1 of the paper. The other columns summarize a separate single-GPU evaluation of the 600,000-step policy using the five default seeds. Each seed uses 20 initial states per task. Variation across seeds reflects, among other factors, the choice of human reference.

| HIT-Bench split | Paper, Table 1 | Five-seed mean ± sample SD | Successful episodes across seeds |
| --- | ---: | ---: | ---: |
| Seen, 6 tasks | 83.3% | 78.83% ± 3.75 pp | 473 / 600 |
| Unseen, 8 tasks | 66.3% | 63.00% ± 4.41 pp | 504 / 800 |

<details>
<summary>Success counts by seed and comparison with archived runs</summary>

| Seed | Seen (out of 120) | Unseen (out of 160) |
| ---: | ---: | ---: |
| 7 | 101 | 107 |
| 42 | 89 | 100 |
| 123 | 95 | 109 |
| 234 | 92 | 94 |
| 345 | 96 | 94 |

The archived single-run reports record 99/120 seen and 106/160 unseen successes. The seen report records 16/20 for *Pour bowl to bowl*, while Table 1 reports 17/20. The five-seed statistics above use the recorded episode counts without adjustment. Standard deviations are in percentage points.

</details>

## Setup

Run the following commands from the DIG root on Linux x86_64 with an NVIDIA
GPU, a driver compatible with CUDA 12.4 and EGL for simulation. For DeepSpeed
extension builds, provide a CUDA 12.x toolkit with nvcc and a C++ compiler.

```bash
conda env create -f environment.yml
conda activate dig
bash scripts/install_deps.sh
```

The Conda file bootstraps Python 3.10.19 and build tools. The installer adds
PyTorch 2.4.0 and torchvision 0.19.0 (cu124), the runtime requirements,
DeepSpeed 0.14.4 and the original FlashAttention 2.6.0 wheel.
These pins are based on the research environment. OpenCV is pinned to
4.11.0.86 because 4.12 requires NumPy 2 on Python 3.10 and DIG uses NumPy 1.26.2.
This is a curated environment with unpinned transitive dependencies.

## Checkpoints and data

The simulator source and scene assets are bundled. Supply the remaining external assets below. The launchers change to the repository root,
so relative paths inside JSON files are resolved from DIG.

| Path | Contents |
| --- | --- |
| checkpoints/Base-Model/ | Local path to the official UniVLA initialization and tokenizer |
| checkpoints/Emu3_VisionTokenizer/ | Vision tokenizer weights and processor |
| checkpoints/Emu3-Stage1/ | Emu3 tokenizer for evaluation |
| checkpoints/DIG/ | Released policy at step 600,000 |
| configs/data/robosuite_0726_video_paths.json | Included training index with 69,585 robot episode paths before filtering |
| data/H2R_organized_fix_new/ | Robot episodes and reference mapping files |
| data/H2R_organized_H256*/ | Human reference episodes |

Training starts from [UniVLA](#training-initialization). For evaluation, use
the [trained DIG policy](#evaluation-weights) and skip the UniVLA download.
Both workflows use the frozen
[BAAI Emu3 Vision Tokenizer](https://huggingface.co/BAAI/Emu3-VisionTokenizer)
to encode RGB images into discrete visual tokens. DIG loads it in FP32
separately from the policy checkpoint. Download the full tokenizer snapshot
including the image processor code. The revision below matches the research weights.

```bash
hf download BAAI/Emu3-VisionTokenizer \
  --revision c81f916ad371289e205310a7539255e8a9396488 \
  --local-dir checkpoints/Emu3_VisionTokenizer
echo "89536431c69b08b10b449ec309f52dcea22f14b7647317f30f5715273392bbf1  checkpoints/Emu3_VisionTokenizer/model.safetensors" | sha256sum -c -
```

### Training initialization

Download the [official UniVLA checkpoint](https://huggingface.co/Yuqi1997/UniVLA/tree/df6c94ff872f4fc056693e507c033ca390694118/WORLD_MODEL_POSTTRAIN) directly from `Yuqi1997/UniVLA` (16.99 GB). The pinned revision matches the four weight shards used to initialize DIG. The training launcher expects the local name `checkpoints/Base-Model/`. If you already have the original DIG release's `Base-Model/` there, skip this step.

```bash
hf download Yuqi1997/UniVLA \
  --revision df6c94ff872f4fc056693e507c033ca390694118 \
  --include "WORLD_MODEL_POSTTRAIN/*" \
  --exclude "WORLD_MODEL_POSTTRAIN/trainer_state.json" "WORLD_MODEL_POSTTRAIN/training_args.bin" \
  --local-dir checkpoints
ln -sT WORLD_MODEL_POSTTRAIN checkpoints/Base-Model
```

The symbolic link points to the downloaded directory without copying the weights. DIG initializes the backbone from UniVLA, adds the action expert and trains them jointly.

### Evaluation weights

For evaluation, download the policy (17.68 GB) and the four [Stage1](https://huggingface.co/BAAI/Emu3-Stage1) vocabulary and metadata files. The policy directory is `checkpoints/DIG/` without a nested checkpoint folder.

```bash
hf download Duck2151/DIG-Model --include "DIG/*" --local-dir checkpoints
hf download BAAI/Emu3-Stage1 emu3.tiktoken emu3_vision_tokens.txt \
  tokenizer_config.json special_tokens_map.json \
  --revision 083e245ab5a4a3de4992d6da04238c96958ec141 \
  --local-dir checkpoints/Emu3-Stage1
```

### Download HIT-Data

From the DIG root, use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli)
to download [HIT-Data](https://huggingface.co/datasets/Duck2151/HIT-Data).
Choose one of the following downloads, then [extract the archives](#extract-the-archives). For both evaluation splits, run the two evaluation downloads before extracting. Compressed sizes exclude model weights and tokenizers. Leave additional space for extraction.

### Full release

```bash
hf download Duck2151/HIT-Data --repo-type dataset \
  --include "*.tar.gz" --local-dir data
```

### Seen evaluation only

The six robot archives contain the reference mappings. The human archives supply the candidate frames, including numbered task variants.

```bash
hf download Duck2151/HIT-Data --repo-type dataset --local-dir data \
  --include \
  "H2R_organized_fix_new/1013_train_beat_drum.tar.gz" \
  "H2R_organized_fix_new/1013_train_pick_shovel_and_place_in_basket_2.tar.gz" \
  "H2R_organized_fix_new/1013_train_stir_the_bowl_1.tar.gz" \
  "H2R_organized_fix_new/1013_train_wipe_the_plate.tar.gz" \
  "H2R_organized_fix_new/1013_train_pour_sauce_from_gray_bowl_to_another_bowl_1.tar.gz" \
  "H2R_organized_fix_new/1013_train_drag_shovel_to_cup.tar.gz" \
  "H2R_organized_H256/1013_train_beat_drum.tar.gz" \
  "H2R_organized_H256/1013_train_pick_shovel_and_place_in_basket*.tar.gz" \
  "H2R_organized_H256/1013_train_stir_the_bowl_*.tar.gz" \
  "H2R_organized_H256/1013_train_wipe_the_plate*.tar.gz" \
  "H2R_organized_H256/1013_train_pour_sauce_from_gray_bowl_to_another_bowl_*.tar.gz" \
  "H2R_organized_H256/1013_train_drag_shovel_to_cup.tar.gz"
```

### Unseen evaluation only

Seven tasks use mappings from `H2R_organized_H256_unseen/`. The starfish task uses a mapping from `H2R_organized_fix_new/` and two human reference archives from `H2R_organized_H256/`. This is why the download includes all three directories.

```bash
hf download Duck2151/HIT-Data --repo-type dataset --local-dir data \
  --include \
  "H2R_organized_H256_unseen/1013_train_pour_sauce_from_bowl_to_plate.tar.gz" \
  "H2R_organized_H256_unseen/1013_train_close_basket_with_lid_2.tar.gz" \
  "H2R_organized_H256_unseen/1013_train_flip_the_block_2.tar.gz" \
  "H2R_organized_H256_unseen/1013_train_pick_car_and_place_in_basket_3.tar.gz" \
  "H2R_organized_H256_unseen/1013_train_stack_block_1.tar.gz" \
  "H2R_organized_H256_unseen/1013_train_stir_the_plate.tar.gz" \
  "H2R_organized_H256_unseen/1013_train_wipe_the_storage_tray_2.tar.gz" \
  "H2R_organized_fix_new/1013_train_push_the_plastic_starfish_with_plastic_rack.tar.gz" \
  "H2R_organized_H256/1013_train_push_the_plastic_starfish_with_plastic_rack*.tar.gz"
```

To evaluate both splits, run both evaluation download commands before extracting.

### Extract the archives

Each archive already contains its task directory. Extract it beside the archive
to avoid adding another directory level.

```bash
for archive in data/H2R_organized*/*.tar.gz; do
  [ -f "$archive" ] || continue
  tar -xzf "$archive" -C "$(dirname "$archive")" || break
done
```

The resulting layout should include paths like these.

```text
data/
├── H2R_organized_fix_new/1013_train_beat_drum/1/task_paths_merged.json
├── H2R_organized_H256/1013_train_beat_drum/1/images/
└── H2R_organized_H256_unseen/1013_train_stir_the_plate/1/task_paths.json
```

Training and evaluation automatically resolve absolute HIT-Data episode
paths in the metadata under `data/`. For example, a reference stored as
`/old/root/H2R_organized_H256/1013_train_beat_drum/1` resolves to
`data/H2R_organized_H256/1013_train_beat_drum/1`. The loaders leave the
original JSON files untouched. No manual path replacement is required.

## Training

The default [training launcher](scripts/train.sh) uses the bundled index and `checkpoints/Base-Model/`. It jointly trains the backbone and the action expert while keeping the vision tokenizer frozen.

```bash
bash scripts/train.sh
```

### Reproduce the released checkpoint

| Setting | Value |
| --- | --- |
| Optimizer | AdamW, weight decay 0.1 |
| Schedule | 50 warmup steps, cosine decay from 8e-5 toward 5e-6 over a 1,000,000-step run |
| Published weights | `checkpoint-600000`, saved while the learning rate was approximately 3.09e-5 |
| Effective batch | 16 when the total GPU count divides 16, one sample per GPU per microbatch |
| Training seed | 42 |
| Reference window | Four human frames, matched to robot progress with additional temporal context |
| Instruction dropout | 0.5 with a valid reference, 0 when the reference is omitted |

Keep `MAX_STEP=1000000` to reproduce the learning-rate curve. Use the checkpoint at 600,000 steps for evaluation. The launcher saves every 10,000 steps and continues to the configured limit unless stopped. Setting the limit to 600,000 would change the entire schedule.

**Instruction dropout.** The original training run used a 0.5 probability of omitting the task instruction when a reference was available. The 0.15 value in Appendix E.1 was passed to an inactive branch. The release exposes the effective probability as `TASK_TEXT_DROP_PROB` in [train.sh](scripts/train.sh). If the reference or progress annotations are unavailable, the loader keeps the instruction.

### Check training and resume

For a short installation check, freeze the backbone and train the action expert and fusion layers. The commands below run two steps, then restore the optimizer and trainer state for a third step. These steps are within the 50-step warmup. The full model is still loaded. In a single-GPU test with a frozen backbone, each checkpoint occupied about 53 GiB, plus about 17 GiB for the model saved at the end of the run. Allow extra space for temporary files.

```bash
check_id="check_$(date +%Y%m%d_%H%M%S)"
RUN_ID="$check_id" FREEZE_LLM=True MAX_STEP=2 SAVE_STEPS=2 bash scripts/train.sh
RUN_ID="$check_id" FREEZE_LLM=True MAX_STEP=3 SAVE_STEPS=3 \
  RESUME_CKPT="outputs/training/DIG_${check_id}/checkpoint-2" bash scripts/train.sh
```

Use a new `RUN_ID` for a fresh experiment. With a reused ID, the trainer resumes from the latest checkpoint under `outputs/training/DIG_<RUN_ID>/`. An explicit `RESUME_CKPT` takes precedence. Use a local training checkpoint for resumption. The UniVLA and DIG downloads above contain model weights without optimizer state.

For an interrupted research run, keep the original schedule, GPU count and freezing settings. Resuming restores the global step and learning rate. Sampling in data loader workers can differ after a restart, so individual losses can vary.

For multiple nodes set `NNODES`, `NODE_RANK`, `MASTER_ADDR`, `MASTER_PORT` and a shared `RUN_ID` on each node. `WORLD_SIZE` and `RANK` override the node settings if present. Check the global batch printed at startup when changing the GPU count.

Reporting is disabled by default. To log metrics, authenticate outside the repository and run `REPORT_TO=wandb bash scripts/train.sh`.

The launcher keeps trainer metrics and checkpoint saving enabled. Per-sample
action loss tracing is off by default. To reproduce the previous diagnostic
threshold, run `HIGH_ACTION_LOSS_THRESHOLD=0.02 bash scripts/train.sh`.
Rank 0 then logs warnings and writes `high_action_loss_samples.jsonl` with
episode paths, frame paths, targets and predictions. Keep this file private
if it contains local paths. The training attention setting stays enabled
because it also selects the last layer's attention implementation.

### Training data and filtering

The [training index](configs/data/robosuite_0726_video_paths.json) lists **69,585 robot episodes before filtering**. Its basename selects the `robosuite_0726` camera and action mappings. Keep paths in the form `data/H2R_organized_fix_new/<task>/<episode>`. Robot episodes supply two views, instructions, joint and action data, and `task_paths_merged.json`. The `same` list supplies candidate human demonstrations. Training matches robot and human frames by nearest `aligned_progress` in their precomputed `info_dtw.json` files. The original recordings and offline alignment pipeline are outside the scope of this release.

To preserve the original sampling behavior, the JSON prefilter still caches instructions by episode basename. Episode numbers repeat across tasks, so its removal count can be zero even with excluded tasks in the index. The [per-sample check](training/dataset.py) reads the actual instruction, rejects matches in `EXCLUDED_TASKS` and retries with another episode. Keep `ENABLE_TASK_FILTER=True` for the released protocol. The supplied configurations define the evaluation splits.

## Evaluation

The bundled simulator supports the 14 HIT-Bench tasks on the Franka Panda.
HIT-Bench builds on LIBERO and uses a customized robosuite runtime.
Install the simulation dependencies in requirements.txt and configure EGL for
offscreen rendering. No separate LIBERO checkout or editable install is needed.
See [simulator notes](third_party/README.md) for the active suites and paths.
Use `eval_seen.sh` for the six tasks in `libero_dig_seen` and
`eval_unseen.sh` for the eight tasks in `libero_dig_unseen`.
Both require the reference mappings and images described [above](#download-hit-data).

For a quick check, run one episode per task on the split you downloaded.

```bash
CUDA_VISIBLE_DEVICES=0 NUM_TRIALS=1 bash scripts/eval_unseen.sh checkpoints/DIG 7
CUDA_VISIBLE_DEVICES=0 NUM_TRIALS=1 bash scripts/eval_seen.sh checkpoints/DIG 7
```

For the five-seed protocol, run both launchers without arguments.

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/eval_seen.sh
CUDA_VISIBLE_DEVICES=0 bash scripts/eval_unseen.sh
```

The launchers default to GPU 0, 20 trials per task and seeds 7, 42, 123, 234 and 345. Pass a checkpoint and optional seeds to select a subset, for example `bash scripts/eval_unseen.sh checkpoints/DIG 7 42`.

For each seed the evaluator samples **one human reference per task** and reuses it across that task's trials. At each policy call the predicted index recenters the four-frame window. Use a single GPU to compare with the results above. With multiple GPUs, each process samples references independently, so changing the GPU count can change the selected videos. To run in parallel, supply a comma-separated list of numeric GPU IDs in `CUDA_VISIBLE_DEVICES`.

Reports are saved under `outputs/evaluation/<timestamp>_<split>_<step>_<seed>/`. When you request multiple seeds, the launcher writes `outputs/evaluation/<timestamp>_<split>_<step>_summary.txt` with each seed's success count, the mean success rate and the sample standard deviation in percentage points. It computes these statistics from unrounded rates and only reports them when all requested seeds cover the same complete task list.

> **Check each seed's `evaluation_report.txt` before using the results.** The launcher can exit with code `0` even if a task was skipped or an episode was interrupted. Look for `Status: COMPLETE`. At the default 20 trials per task, that means 6/6 tasks and 120 episodes for Seen, or 8/8 tasks and 160 episodes for Unseen.

If the report says `INCOMPLETE`, check its warnings and the `EVAL_WARNING` entries in the rank logs. Each rank logs the selected reference, episode outcomes and per-task `GLOBAL_RESULT_LOG` records. Progress parsing warnings appear once per affected episode and preserve the original window update behavior.

| Optional setting | Output |
| --- | --- |
| `SAVE_VIDEOS=1` | A rollout MP4 per completed episode under `videos-*/` |
| `SAVE_IMAGES=1` | Current camera images and a decoded reference grid at each policy call under `vis_human/rank_*/task_*/episode_*/` |
| `EVAL_VERBOSE=1` | Console diagnostics including generated tokens, reference indices, action ranges and generation time |

These switches are independent. For example, to save only rollout videos, run

```bash
SAVE_VIDEOS=1 NUM_TRIALS=1 bash scripts/eval_unseen.sh checkpoints/DIG 7
```

The evaluator skips tasks with missing mappings or unusable references. A normal timeout counts as a failed attempt. An interrupted episode is excluded from the trial count. Missing, duplicate or malformed results suppress the aggregate success rate. Worker failures and seeds with no valid episodes cause a nonzero exit after all seeds finish.

To check report generation without GPUs, model weights or data, run `python -m unittest discover -s tests` from the repository root.

## Citation

If you use DIG or HIT-Bench in your research, please consider citing our paper.

```bibtex
@misc{shao2026dig,
  title  = {Learning to Dynamically Ground Human Demonstrations for In-Context Robot Learning},
  author = {Shao, Qi and Chen, Guangyan and Shen, Pengyu and Zhou, Zichen and
            Li, Xiaofan and Zhang, Mingyu and Yang, Yi and Yue, Yufeng},
  year   = {2026}
}
```

## Acknowledgements

We thank the [UniVLA](https://github.com/baaivision/UniVLA) and [Emu3](https://github.com/baaivision/Emu3) teams for the pretrained models and code that DIG builds on. Our action expert adapts the diffusion transformer from [Isaac GR00T](https://github.com/NVIDIA/Isaac-GR00T), and our training pipeline uses [FAST](https://huggingface.co/physical-intelligence/fast) for action tokenization.

We also thank the [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and [robosuite](https://github.com/ARISE-Initiative/robosuite) teams for the simulation tools we adapted to build HIT-Bench, and the [RoboVLMs](https://github.com/Robot-VLAs/RoboVLMs) and [OpenVLA](https://github.com/openvla/openvla) contributors for their evaluation code.

## License

The original source code contributed by the DIG authors is licensed under the
[Apache License 2.0](LICENSE). Third-party code and simulation assets retain
their respective terms. See [third-party notices](THIRD_PARTY_NOTICES.md)
for component sources, modifications and licenses.

The code license does not cover the separately distributed
[DIG model weights](https://huggingface.co/Duck2151/DIG-Model) or
[HIT-Data](https://huggingface.co/datasets/Duck2151/HIT-Data).
