"""Answer-only LoRA fine-tuning for distance comparisons and MultihopSpatial."""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from PIL import Image
from torch.nn import functional as F
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from vision import patch_projection

MERGED = Path("artifacts/Qwen3-VL-4B-Instruct-MHS-SFT5")
TARGETS = r"model\.language_model\.layers\.\d+\.(?:self_attn\.(?:q|k|v|o)_proj|mlp\.(?:up|gate|down)_proj)"


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_model(path="model"):
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        path, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa"
    )
    patch_projection(model.model.visual.patch_embed)
    return model


def processor(path="model", distance=False):
    p = AutoProcessor.from_pretrained(path)
    p.tokenizer.padding_side = "left"
    if distance:
        p.image_processor.size = {"longest_edge": 512 * 32**2, "shortest_edge": 65536}
    return p


def distance_prompt(p, query, dual=False):
    spec = 'Return the target box as {"target":[x1,y1,x2,y2]}.'
    if dual:
        spec = (
            "First locate the reference object used to identify the target. Return the reference box followed by the target box as "
            '{"anchor":[x1,y1,x2,y2],"target":[x1,y1,x2,y2]}.'
        )
    text = (
        f"Locate the requested object in the image. {query}\n{spec}"
        " Use integer coordinates from 0 to 1000, normalized separately by image width and height. "
        "For each box give the top-left and bottom-right corners. Output only the JSON object."
    )
    content = [{"type": "image"}, {"type": "text", "text": text}]
    return p.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
    )


def distance_example(p, q, arm):
    query = q["query"] if arm == "standard" else q.get("rewrite", q["query"])
    keys = ["anchor", "target"] if arm == "dual" else ["target"]
    answer = {
        k: [max(0, min(1000, round(1000 * x / d))) for x, d in zip(q[k], q["size"] * 2)]
        for k in keys
    }
    image = Image.open(Path("coco/train2017") / q["photo"]).convert("RGB")
    return (
        distance_prompt(p, query, arm == "dual"),
        image,
        json.dumps(answer, separators=(",", ":")),
    )


def multihop_dataset(p):
    from src.dataset.grpo_dataset import GRPODataset
    from src.params import DataArguments

    path = "data/multihop_train_6791_grpo.json"
    opts = DataArguments(
        data_path=path,
        image_folder="data/images",
        image_min_pixels=256 * 32**2,
        image_max_pixels=1280 * 32**2,
    )
    return GRPODataset(path, p, opts, "Qwen3-VL-4B-Instruct", reward_type="simple_sum")


def multihop_example(q):
    return (
        q["prompt"],
        q["images"][0],
        f"Answer: {q['response']}\nBounding Box: {q['bbox_normalized']}",
    )


def answer_loss(model, p, batch):
    prompts, images, answers = zip(*batch)
    inputs = p(text=list(prompts), images=list(images), padding=True, return_tensors="pt")
    tok = p.tokenizer
    questions = [a[m.bool()] for a, m in zip(inputs.input_ids, inputs.attention_mask)]
    targets = [tok.encode(a, add_special_tokens=False) + [tok.eos_token_id] for a in answers]
    width = max(len(q) + len(t) for q, t in zip(questions, targets))
    ids = torch.full((len(batch), width), tok.pad_token_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    labels = torch.full((len(batch), max(map(len, targets))), -100, dtype=torch.long)
    for i, (q, t) in enumerate(zip(questions, targets)):
        n = len(q) + len(t)
        ids[i, -n : -len(t)] = q
        ids[i, -len(t) :] = torch.tensor(t)
        mask[i, -n:] = 1
        labels[i, -len(t) :] = torch.tensor(t)

    # Left padding aligns the last answer token across examples.
    labels = labels.cuda()
    logits = model(
        input_ids=ids.cuda(),
        attention_mask=mask.cuda(),
        pixel_values=inputs.pixel_values.to("cuda", torch.bfloat16),
        image_grid_thw=inputs.image_grid_thw.cuda(),
        use_cache=False,
        logits_to_keep=labels.shape[1] + 1,
    ).logits[:, :-1]
    loss = F.cross_entropy(logits.float().transpose(1, 2), labels, reduction="none")
    return (loss.sum(1) / labels.ne(-100).sum(1)).mean()


def train(arm, seed):
    multi = arm == "multihop"
    seed_all(seed)
    p = processor(distance=not multi)
    if multi:
        data = multihop_dataset(p)
        batch_size, epochs = 128, 5
    else:
        with open("inputs/distance_train.jsonl", encoding="utf8") as f:
            data = list(map(json.loads, f))
        batch_size, epochs = 8, 1
    config = LoraConfig(
        task_type="CAUSAL_LM",
        r=64,
        target_modules=TARGETS,
        lora_alpha=64 if multi else 128,
        lora_dropout=0.05 if multi else 0.0,
    )
    model = get_peft_model(load_model(), config)
    if multi:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    params = [weight for weight in model.parameters() if weight.requires_grad]
    opt = torch.optim.AdamW(params, lr=5e-5, weight_decay=0.1 if multi else 0.01, fused=not multi)
    total = epochs * math.ceil(len(data) / batch_size) if multi else 256
    warmup = math.ceil(total * 0.03) if multi else 32
    step = 0
    for epoch in range(epochs):
        order = list(range(len(data)))
        random.Random(seed + epoch).shuffle(order)
        if not multi:
            order = order[:2048]
        for start in range(0, len(order), batch_size):
            step += 1
            scale = min(1.0, step / warmup)
            if multi:
                seed_all(13000 + step)
                if step > warmup:
                    scale = 0.5 * (1 + math.cos(math.pi * (step - warmup) / (total - warmup)))
            opt.param_groups[0]["lr"] = 5e-5 * scale
            indices = order[start : start + batch_size]
            opt.zero_grad(set_to_none=True)
            for j in range(0, len(indices), 8):
                rows = [data[i] for i in indices[j : j + 8]]
                examples = [
                    multihop_example(q) if multi else distance_example(p, q, arm) for q in rows
                ]
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not multi):
                    loss = answer_loss(model, p, examples) * len(rows) / len(indices)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            if step % 25 == 0 or step == total:
                print(f"{arm} {step}/{total}")
    path = Path("artifacts") / ("sft" if multi else f"{arm}{seed}")
    model.save_pretrained(path, save_embedding_layers=False)
    if multi:
        model.gradient_checkpointing_disable()
        model.merge_and_unload(safe_merge=True).save_pretrained(MERGED)
        p.save_pretrained(MERGED)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=["standard", "varied", "dual", "multihop"])
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    train(args.arm, args.seed)
