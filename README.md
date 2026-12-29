# YOLO-Act

[![Ultralytics YOLO26](https://img.shields.io/badge/Ultralytics-YOLO26-111F68?logo=ultralytics&logoColor=white)](https://github.com/ultralytics/ultralytics)
[![PyTorch 2.15](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![LeRobot 0.4.4](https://img.shields.io/badge/LeRobot-0.4.4-FFD21E?logo=huggingface&logoColor=black)](https://github.com/huggingface/lerobot)
[![MuJoCo 4.0.1](https://img.shields.io/badge/MuJoCo-4.0.1-3C78D8)](https://mujoco.org)
[![gym-aloha](https://img.shields.io/badge/Simulator-gym--aloha-4B5563)](https://github.com/huggingface/gym-aloha)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org)
[![Weights on Hugging Face](https://img.shields.io/badge/Weights-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/PruthviGeedh/yolo-act-aloha-transfer)
[![Dataset on Hugging Face](https://img.shields.io/badge/Dataset-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_human)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-2EA44F)](LICENSE)

**A pretrained YOLO, retrained to control two robot arms.**

Built on [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics):

<a href="https://www.ultralytics.com"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ultralytics/assets/main/logo/Ultralytics_Logotype_Reverse.svg">
  <img src="https://raw.githubusercontent.com/ultralytics/assets/main/logo/Ultralytics_Logotype_Original.svg" alt="Ultralytics" width="280">
</picture></a>

![Three successful cube handovers in simulation](docs/figures/handover.gif)

*The first three successful test episodes of the YOLO26n policy. Over 500 test episodes it succeeds in 74%.*

## About

YOLO is built to find objects in images. This project asks whether what it learned there also helps a robot decide how to move. It removes YOLO's
detection head, connects the rest to a small transformer, and trains the result to copy human demonstrations. The robot sees one camera image and
its own joint positions, and predicts the next 100 joint commands.

The repo has the model, the training and test code, trained weights, and a comparison with published robot policies on the same task. It is a
research project in simulation, and it reports what did not work as well as what did.

## Results

Task: one arm picks up a cube and hands it to the other, in the ALOHA simulator. Every model learned from the same 50 human demonstrations.

![Success rates of five models](docs/figures/results.svg)

| Model | Image encoder | Parameters | Success | Test episodes |
|---|---|---|---|---|
| [ACT, LeRobot](https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human) | ResNet18 | 51.6M | **83.0%** | 500 |
| **YOLO26n policy (ours)** | YOLO26n | **13.5M** | **74.4%** | 500 |
| [ACT, original code](https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human), tested by LeRobot | ResNet18 | not listed | 68.0% | 500 |
| LeRobot's ACT with YOLO26n (ours) | YOLO26n | 42.6M | 67.4% | 500 |
| [GR00T N1.5 fine-tune](https://huggingface.co/SkieyFly/gr00t-n1.5-aloha_sim_transfer_cube_human), community | its own | not listed | 65% | 100 |
| [ACT paper](https://arxiv.org/abs/2304.13705) | ResNet18 | not listed | 50% | 3 x 50 |

Our two models were tested on the same 500 starting positions as LeRobot's ACT. The other scores are as their authors reported them.

### Where the robot fails

![How 500 test episodes ended for three models](docs/figures/outcomes.svg)

Both YOLO models fail to lift the cube more often than LeRobot's ACT (85 and 86 episodes against 49). LeRobot's ACT with YOLO26n also loses more
episodes in the handover itself (77 against 36).

**What this shows**
- A YOLO26n policy with about a quarter of the parameters of LeRobot's ACT gets within 9 points of it. It trained in under 2.5 hours on one Apple
  M6 Mac.
- LeRobot's ACT is still the better model on this task. The gap is far larger than test luck explains.
- Putting YOLO26n into LeRobot's own ACT, at higher image resolution, did not help: 67.4%.
- Keeping more detail from YOLO's finest feature map, [suggested by Ultralytics' founder](https://github.com/ultralytics/ultralytics/discussions/27941),
  did not help the robot lift the cube: 402 lifts in 500 episodes against 415, and 70.0% success against 74.4%.
- Starting from YOLO26n's segmentation weights instead of its detection weights did clearly worse: 58.4%. Feeding the policy the fused map from
  YOLO's mask branch made no clear difference: 60.6%.

**What it does not show**
- Whether YOLO is a better or worse encoder than ResNet18. That needs a ResNet18 model trained here with the same script, which has not been run.
- How much results vary between training runs. Each of our models was trained once.
- Anything about real robots. This is simulation only.

Every cube transfer run, including changes that didn't help, is in the [experiment log](docs/EXPERIMENTS.md).

## Quick start

You need macOS on Apple silicon or Linux, Python 3.8 or newer, git, and about 10 GB of free disk. A GPU helps; a Mac's built-in GPU works.

```
git clone https://github.com/pgeedh/yolo-act && cd yolo-act
./run.sh setup     # installs everything inside this folder
./run.sh check     # quick tests
./run.sh demo      # trains a small policy, tests it and saves a video
```

`demo` downloads the demonstrations, trains for 5,000 steps and runs 10 test episodes. Training takes about 7 minutes on an Apple M6. After such
short training, expect the robot to fail often. Results go to a new folder in `runs/aloha/`:

| File | Contents |
|---|---|
| `eval_rollouts.mp4` | the robot attempting the task |
| `results.json` | success rate, model size and training time |
| `loss.png` | training curve |
| `model/` | the trained policy |

## Reproduce the results

| Command | What it does | Time on an Apple M6 |
|---|---|---|
| `./run.sh full` | trains the 74.4% policy: 100,000 steps | 2.5 hours |
| `./run.sh benchmark runs/aloha/<run>/model` | tests it on the 500 starting positions | about 20 minutes |
| `./run.sh lerobot-setup` | installs LeRobot in a separate environment | minutes |
| `./run.sh lerobot-train` | trains LeRobot's ACT with YOLO26n: 80,000 steps | 7 hours |
| `./run.sh lerobot-benchmark runs/aloha/<run>/ckpt_80000` | tests it on the same 500 starting positions | about 10 minutes |

An interrupted training or benchmark continues when you run the same command again. The `lerobot` commands need another 18 GB of disk.

More commands: `./run.sh help`. What will and won't match exactly on your machine: [docs/REPRODUCE.md](docs/REPRODUCE.md).

## Dataset

The demonstrations are hosted by LeRobot on Hugging Face. `run.sh` downloads and prepares them for you.

| Dataset | Task | Demonstrations | Used for |
|---|---|---|---|
| [lerobot/aloha_sim_transfer_cube_human](https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_human) | cube handover | 50 by humans, 400 steps each | all cube handover results above |
| [lerobot/aloha_sim_insertion_human](https://huggingface.co/datasets/lerobot/aloha_sim_insertion_human) | peg insertion | 50 by humans, 500 steps each | optional (`TASK=insertion`), no results yet |

## Trained weights

| Model | Success | Download |
|---|---|---|
| YOLO26n policy | 74.4% | [yolo-act-aloha-transfer](https://huggingface.co/PruthviGeedh/yolo-act-aloha-transfer) |
| LeRobot's ACT with YOLO26n | 67.4% | [lerobot-act-yolo26n-aloha-transfer](https://huggingface.co/PruthviGeedh/lerobot-act-yolo26n-aloha-transfer) |

Test them without training anything:

```
./run.sh eval PruthviGeedh/yolo-act-aloha-transfer                              # 50 episodes
./run.sh lerobot-benchmark PruthviGeedh/lerobot-act-yolo26n-aloha-transfer      # 500 episodes, needs lerobot-setup
```

## How it works

![Architecture](docs/figures/architecture.svg)

1. YOLO26n, pretrained on COCO, turns the camera image into feature maps at three scales.
2. A transformer combines them with the robot's joint positions.
3. A decoder predicts the next 100 joint commands in one pass.
4. The robot takes one step, looks again, and blends the overlapping predictions.

Training is imitation learning: the target is what the human did next. The design follows [ACT](https://arxiv.org/abs/2304.13705) with a smaller
transformer. Details: [docs/MODEL.md](docs/MODEL.md).

## Use it in your own code

The whole model is one file, [`vlam.py`](vlam.py).

```python
import torch
from vlam import VLAMPolicy, VLAMConfig

policy = VLAMPolicy(VLAMConfig(encoder="yolo26n.pt", head="act", state_dim=14, action_dim=14, horizon=100, image_hw=(192, 256)))

images = torch.rand(1, 1, 3, 192, 256)   # batch, cameras, RGB in [0, 1]
state = torch.zeros(1, 14)               # joint positions
actions = policy.predict(images, ["transfer the cube"], state)   # 1 x 100 x 14
```

This policy is untrained. Load a trained one with `VLAMPolicy.from_pretrained("runs/aloha/<run>/model")`. Other Ultralytics detection weights,
such as `yolo26s.pt`, and `resnet18` also work as `encoder`.

## Repository layout

| Path | Contents |
|---|---|
| `run.sh` | every command, in one place |
| `vlam.py` | the model |
| `benchmarks/aloha.py` | data preparation, training and testing |
| `benchmarks/lerobot_act.py` | LeRobot's ACT with a YOLO or ResNet encoder |
| `benchmarks/benchmark.py` | the 500-episode comparison |
| `benchmarks/export_hf.py` | packages a trained model for Hugging Face |
| `scripts/` | result tables, figures and videos |
| `results/` | [summary tables](results/summary.md), and settings, logs and scores of each published run |
| `docs/` | [model](docs/MODEL.md), [experiments](docs/EXPERIMENTS.md), [reproduction guide](docs/REPRODUCE.md), [study plan](docs/STUDY.md) |
| `tests/` | quick CPU tests |

## If something goes wrong

- **Linux without a screen:** `run.sh` switches to off-screen rendering. It needs EGL (`sudo apt install libegl1 libgl1`).
- **Out of memory:** close other apps, or lower `--batch 8` in `run.sh`. Results will then differ from the table.
- **Interrupted download:** run the same command again.

## Credits

- **[Ultralytics](https://www.ultralytics.com)** made YOLO26 and its pretrained COCO weights, which are the eyes of every YOLO policy here.
- **[LeRobot](https://github.com/huggingface/lerobot)** (Hugging Face) provides the ACT code, published baseline and hosted dataset, and
  [gym-aloha](https://github.com/huggingface/gym-aloha), the simulator.
- **[ACT and ALOHA](https://github.com/tonyzhaozh/act)** (Zhao et al.) introduced the method, the task and the human demonstrations.
- **[MuJoCo](https://mujoco.org)** (Google DeepMind) runs the physics.

This is an independent research project. It is not affiliated with or endorsed by Ultralytics; the logo belongs to them.

## Citation and license

To cite this work, see [CITATION.cff](CITATION.cff). The code is under [AGPL-3.0](LICENSE), the license of
[Ultralytics](https://github.com/ultralytics/ultralytics), which it builds on.
