"""Generate predictions in the same format as the saved runs."""

import argparse
import json
import re
from pathlib import Path

import torch
from peft import PeftModel
from PIL import Image
from sft import MERGED, distance_prompt, load_model, processor, seed_all
from transformers import GenerationConfig


def read(path):
    with open(path, encoding="utf8") as f:
        return list(map(json.loads, f))


def checkpoint(name):
    path = MERGED if name in ("sft", "grpo") else "model"
    model = load_model(path)
    if name not in ("base", "sft"):
        model = PeftModel.from_pretrained(model, Path("artifacts") / name)
    return model.eval()


@torch.inference_mode()
def generate(model, p, texts, images, **kwargs):
    data = p(text=texts, images=images, padding=True, return_tensors="pt").to(model.device)
    ids = model.generate(**data, do_sample=False, **kwargs)
    return p.batch_decode(
        ids[:, data.input_ids.shape[1] :],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )


def parse_target(text):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.IGNORECASE)
    try:
        obj = json.loads(text)
    except ValueError:
        return None
    if isinstance(obj, list) and len(obj) == 1:
        obj = obj[0]
    if not isinstance(obj, dict):
        return None
    box = obj.get("target", obj.get("bbox_2d"))
    if not isinstance(box, list) or len(box) != 4:
        return None
    if (
        all(type(v) == int for v in box)
        and 0 <= box[0] < box[2] <= 1000
        and 0 <= box[1] < box[3] <= 1000
    ):
        return box
    return None


def distance(name):
    model = checkpoint(name)
    p = processor(distance=True)
    qs = read("inputs/distance_test.jsonl")
    transfer = name in ("base", "sft", "grpo")
    if transfer:
        qs = [q for q in qs if q["transfer"]]
    qs.sort(key=lambda q: (q["size"][0] * q["size"][1], q["id"]))
    config = GenerationConfig(
        max_new_tokens=128,
        pad_token_id=151643,
        eos_token_id=[151645, 151643],
        bos_token_id=151643,
        use_cache=True,
    )
    forms = "AB" if transfer or name.startswith("dual") else "ABCF"
    for start in range(0, len(qs), 16):
        batch = qs[start : start + 16]
        images = [Image.open(Path("coco") / q["source"] / q["photo"]).convert("RGB") for q in batch]
        rows = [{"model": name, "id": q["id"]} for q in batch]
        for k in forms:
            texts = [distance_prompt(p, q["prompts"][k], name.startswith("dual")) for q in batch]
            answers = generate(
                model, p, texts, images, generation_config=config, use_model_defaults=False
            )
            for row, text in zip(rows, answers):
                row[k] = parse_target(text)
        yield from rows


def rotate(question, offset):
    body = question.partition("<choice>")[2].partition("</choice>")[0]
    choices = re.fullmatch(
        r"\(a\) (.+), \(b\) (.+), \(c\) (.+), \(d\) (.+)", body, re.DOTALL
    ).groups()
    new = choices[offset:] + choices[:offset]
    return question.replace(body, ", ".join(f"({k}) {v}" for k, v in zip("abcd", new)), 1)


def multihop(name):
    import benchmark_qwen as api

    model = checkpoint(name)
    p = processor("model" if name == "base" else MERGED)
    test = json.loads(Path("data/multihop_test_4500.json").read_bytes())
    selected = {q["id"] for q in read("inputs/multihop.jsonl") if q["rotate"]}
    rotations = [
        dict(q, rotation=k, question=rotate(q["question"], k))
        for k in range(1, 4)
        for q in test
        if q["id"] in selected
    ]
    for group in (test, rotations):
        for start in range(0, len(group), 16):
            pending = group[start : start + 16]
            for attempt in range(3):
                texts, images = [], []
                for q in pending:
                    path = Path("data/images") / q["image_path"]
                    images.append(Image.open(path).convert("RGB"))
                    content = [
                        {"type": "image", "image": str(path)},
                        {"type": "text", "text": api.build_prompt(q["question"])},
                    ]
                    texts.append(
                        p.apply_chat_template(
                            [{"role": "user", "content": content}],
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                    )
                retry = []
                for q, text in zip(pending, generate(model, p, texts, images, max_new_tokens=4096)):
                    answer, box = api.parse_response(text)
                    if attempt < 2 and not api.is_valid_prediction(answer, box):
                        retry.append(q)
                    else:
                        yield {
                            "id": q["id"],
                            "rotation": q.get("rotation", 0),
                            "letter": api.extract_choice_letter(answer),
                            "box": box,
                        }
                pending = retry
                if not pending:
                    break


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", choices=["distance", "multihop"])
    parser.add_argument("stage")
    args = parser.parse_args()
    seed_all(13)
    run = distance if args.study == "distance" else multihop
    folder = Path("results") / args.study
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / f"{args.stage}.jsonl").open("w") as out:
        for row in run(args.stage):
            print(json.dumps(row), file=out)
