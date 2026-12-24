# The model

The policy is imitation learning: given what the robot sees and its joint positions, predict what the human demonstrator did next.
Everything is in [`vlam.py`](../vlam.py). Shapes below are for cube transfer with YOLO26n.

## From image to action

| Step | What happens | Output |
|---|---|---|
| 1. Input | One RGB camera image, plus 14 joint positions | 3 x 192 x 256, and 14 |
| 2. YOLO | Pretrained backbone and neck. The Detect head is removed | feature maps of 24 x 32, 12 x 16 and 6 x 8 |
| 3. Pooling | Each map is averaged down to 8 x 8, 4 x 4 and 2 x 2 | 84 visual tokens of size 256 |
| 4. Context | Visual, text, joint and style tokens pass through 2 transformer layers | 102 tokens |
| 5. Decoder | 4 layers in which 100 action queries attend to the context | 100 x 14 joint targets |
| 6. Smoothing | The model is queried every step; overlapping predictions are averaged with weights exp(-0.01 i), i = 0 the oldest | 1 action |

The text input is a simple hashed-word embedding. Each task uses one fixed sentence, so language has no effect in these experiments.

## Size

| Part | Parameters | Starts from |
|---|---|---|
| YOLO26n without its Detect head | 2.26M | COCO weights |
| Rest of the policy | 11.22M | random |
| Total | 13.48M | |

## Training

Each example is one moment from a demo. The target is the demonstrator's next 100 actions, normalised by the dataset mean and standard deviation.

    loss = mean absolute action error + 10 x KL

The KL term belongs to ACT's CVAE. In training, a small encoder compresses the true actions into a 32-number style variable, so the policy is
not forced to average different demonstration styles. At test time that variable is set to zero.

Steps past the end of a demo are left out of the action error. With `--cvae-mask-pad` (used by `demo` and `full`) they are also hidden from the
CVAE encoder, as in ACT.

| Setting | Value |
|---|---|
| Optimiser | AdamW, weight decay 1e-4, gradient norm clipped at 10 |
| Learning rate | 1e-4 for the policy, 1e-5 for YOLO; 100 warm-up steps, then cosine decay to zero |
| Batch size | 8 |
| BatchNorm in YOLO | statistics frozen when pretrained weights are used |
| Image augmentation | none |

## How this differs from ACT

- YOLO replaces ResNet18.
- Images are 192 x 256; the published LeRobot model uses 480 x 640.
- The decoder is a smaller design with adaptive layer norm.
- There are extra text tokens.

So this is an ACT-style policy, not a port of ACT.

## Known limits

- `freeze_bn` applies only to pretrained encoders. A pretrained against random-weights comparison would therefore change two things at once. Fix
  this before running one.
- The flow-matching head (`--head flow`) exists but failed the toy task (see [EXPERIMENTS.md](EXPERIMENTS.md)).
