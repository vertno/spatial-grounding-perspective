# Whose Right Is Right?

This is a course project for **CUHKSZ CSC5051: Natural Language Processing (AY2026-27 Term 1)**.

How does a vision-language model decide which object a spatial description refers to? I tested Qwen3-VL-4B-Instruct on two tasks.

* **Distance comparisons.** Asking explicitly about object centers reduced accuracy from 86.3% to 68.1%. Rewriting half the distance questions during training brought accuracy on that wording back to **80.3%**.
* **MultihopSpatial.** The model had to choose one of four objects and locate it in a photograph. Joint accuracy rose from **31.77% to 52.83%** on 2,084 held-out questions.

## Reproduce the results

Run these commands from the repository root with Python 3.12. Scoring uses the saved predictions and needs only NumPy.

```bash
python -m pip install -r requirements.txt
python distance.py
python replay.py
python rewards.py
```

| Paper | Script | What it computes |
| --- | --- | --- |
| Tables 1–2 | `distance.py` | Correct localizations for each wording, reference pair and complete set of eight questions |
| Tables 4–5 | `replay.py` | Choice, localization, joint accuracy and changes by viewpoint and clue count |
| Figure 7 | `rewards.py` | Estimated fraction of GRPO groups containing both right and wrong choices (6.8%) |

For the distance test, each of 40 COCO photos has two references. I ask which object is nearer and which is farther. Forms A and B ask each question directly and with explicit centers. C matches B in length, and F states the rule separately. The two seeds yield 320 answers per wording. In [the training set](inputs/distance_train.jsonl), `rewrite` replaces only the question text in the varied condition.

For MultihopSpatial, [the frozen split](inputs/multihop.jsonl) marks a question as `held_out` if neither training pool contains its photo. Its ID matches the original test JSON. The `rotate` flag selects 11 questions for the option-order test. A joint hit requires the correct letter and an intersection over union of at least 0.50. Both studies resample whole photos for confidence intervals.

For the attention analysis, positive contrasts in `predictions/attention.csv` favor the named reference at its noun or the correct target before the first coordinate. The GRPO estimate uses the mean and standard deviation of the choice reward logged at each update.

## Train and generate predictions

The experiments ran on one RTX PRO 6000 with Linux, Python 3.12 and CUDA 12.8. Distance training and inference use a different Transformers version from MultihopSpatial training. The [adapter hashes](predictions/adapters.sha256) identify the original runs.

```bash
python3.12 -m venv .venv-eval
python3.12 -m venv .venv-train
.venv-eval/bin/python -m pip install -r train/eval.txt
.venv-train/bin/python -m pip install -r train/requirements.txt
.venv-train/bin/python -m pip install --no-build-isolation deepspeed==0.18.6

git clone https://github.com/youngwanLEE/multihopspatial.git official
git -C official checkout b1b6a7be261e3cde814e117eabe330d5ef47c1f0
export PYTHONPATH="$PWD/official/train/src/train:$PWD/official/train/src:$PWD/official/train:$PWD/official/eval"

.venv-train/bin/hf download Qwen/Qwen3-VL-4B-Instruct --revision ebb281ec70b05090aa6165b016eac8ec08e71b17 --local-dir model
.venv-train/bin/python train/prepare.py
```

[MultihopSpatial](https://huggingface.co/datasets/etri-vilab/MultihopSpatial/tree/6c962f5227acc133d2196cbf89f09441c7ccb703) supplies the questions, images and annotations for the four-choice task. The two GRPO commands reproduce the change of schedule after update 100. The second resumes that checkpoint and trains through update 848.

```bash
.venv-train/bin/python train/sft.py multihop
.venv-train/bin/deepspeed --num_gpus 1 train/grpo.py --initial
.venv-train/bin/deepspeed --num_gpus 1 train/grpo.py
for model in base sft grpo; do
    .venv-eval/bin/python train/predict.py multihop "$model"
done
.venv-eval/bin/python replay.py results/multihop
.venv-eval/bin/python rewards.py artifacts/rewards.csv
```

For distance comparisons, extract the [COCO 2017 training](https://images.cocodataset.org/zips/train2017.zip) and [validation](https://images.cocodataset.org/zips/val2017.zip) images under `coco/train2017/` and `coco/val2017/`. The two main conditions use the same 2,048 examples per seed. The `dual` condition asks for the reference before the target.

```bash
for arm in standard varied dual; do
    for seed in 13 42; do
        .venv-eval/bin/python train/sft.py "$arm" --seed "$seed"
        .venv-eval/bin/python train/predict.py distance "$arm$seed"
    done
done
.venv-eval/bin/python distance.py results/distance
```

To test transfer, run the three MultihopSpatial checkpoints on the 29 shared photos.

```bash
for model in base sft grpo; do
    .venv-eval/bin/python train/predict.py distance "$model"
done
.venv-eval/bin/python distance.py results/distance
```

Distance questions use [COCO annotations](https://cocodataset.org/#termsofuse) converted to corner coordinates under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The MultihopSpatial scoring fields are adapted from Lee et al. under [Apache 2.0](inputs/MultihopSpatial-LICENSE).
