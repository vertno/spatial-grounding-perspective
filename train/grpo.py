"""Single-GPU training with the MultihopSpatial GRPO trainer."""

import csv
import sys
from pathlib import Path

import torch
import train_grpo as upstream
from sft import MERGED
from transformers import TrainerCallback
from vision import SingleBatchVision, patch_projection

# The first 100 updates used a ten-epoch cosine schedule. Resume at step 100
# with the four-epoch horizon while preserving the original 64 warmup steps.
initial = "--initial" in sys.argv


class Progress(TrainerCallback):
    def on_save(self, args, state, control, **kwargs):
        if initial and state.global_step == 100:
            control.should_training_stop = True

    def on_epoch_end(self, args, state, control, model, **kwargs):
        if state.global_step == 848:
            model.save_pretrained("artifacts/grpo", save_embedding_layers=False)

    def on_log(self, args, state, control, logs, **kwargs):
        key = "rewards/msr_mcq_reward/"
        if key + "mean" in logs:
            with open("artifacts/rewards.csv", "a", newline="") as f:
                writer = csv.writer(f)
                if not f.tell():
                    writer.writerow(["step", "mean", "std"])
                writer.writerow([state.global_step, logs[key + "mean"], logs[key + "std"]])


class Trainer(upstream.QwenGRPOTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.add_callback(Progress())
        self.model.generation_config.top_k = 50
        self.model.generation_config.use_cache = True
        self.generation_config.use_cache = True
        core = self.model.get_base_model().model
        patch_projection(core.visual.patch_embed)
        self.vision = SingleBatchVision(core)

    def _generate_and_score_completions(self, inputs):
        self.vision.reset()
        return super()._generate_and_score_completions(inputs)

    def _compute_loss(self, model, inputs):
        if initial:
            return super()._compute_loss(model, inputs)
        # Retain the last few layers' activations within the 66 GiB budget.
        tokens = inputs["prompt_ids"].numel() + inputs["completion_ids"].numel()
        keep = max(0, min(26, (66 * 2**30 - 600000 * tokens) // (235000 * tokens)))
        layers = self.model.get_base_model().model.language_model.layers
        cached = layers[len(layers) - keep :]
        try:
            for layer in cached:
                layer.gradient_checkpointing = False
            return super()._compute_loss(model, inputs)
        finally:
            for layer in cached:
                layer.gradient_checkpointing = True


def main():
    torch.manual_seed(13)
    output = Path("artifacts/grpo-state")
    if not initial and not any(output.glob("checkpoint-*")):
        raise FileNotFoundError("Run the first 100 steps with --initial first.")
    options = {
        "model_id": MERGED,
        "output_dir": output,
        "data_path": "data/multihop_train_6791_grpo.json",
        "image_folder": "data/images",
        "deepspeed": "official/train/zero2_no_offload.json",
        "num_generations": 4,
        "max_completion_length": 2048,
        "max_prompt_length": 1024,
        "loss_type": "grpo",
        "use_liger_kernel": False,
        "use_liger_loss": False,
        "lora_enable": True,
        "lora_namespan_exclude": "['visual', 'lm_head', 'embed_tokens']",
        "lora_r": 64,
        "lora_alpha": 64,
        "lora_dropout": 0.05,
        "use_dora": False,
        "remove_unused_columns": False,
        "freeze_vision_tower": False,
        "freeze_llm": True,
        "freeze_merger": False,
        "bf16": True,
        "fp16": False,
        "disable_flash_attn2": True,
        "num_train_epochs": 10 if initial else 4,
        "per_device_train_batch_size": 32,
        "gradient_accumulation_steps": 4,
        "steps_per_generation": 1,
        "image_min_pixels": 256 * 32**2,
        "image_max_pixels": 1280 * 32**2,
        "learning_rate": 5e-5,
        "merger_lr": 5e-6,
        "vision_lr": 5e-6,
        "weight_decay": 0.1,
        "warmup_steps": 0 if initial else 64,
        "warmup_ratio": 0.03 if initial else 0.0,
        "disable_tqdm": True,
        "lr_scheduler_type": "cosine",
        "logging_steps": 1,
        "tf32": True,
        "gradient_checkpointing": True,
        "lazy_preprocess": True,
        "save_strategy": "steps",
        "save_steps": 100,
        "save_total_limit": 2,
        "dataloader_num_workers": 2,
        "msr_reward_alpha": 1.0,
        "msr_reward_beta": 1.0,
        "truncation_penalty_weight": 1.0,
        "report_to": "none",
        "seed": 13,
        "data_seed": 13,
        "reward_type": "simple_sum",
        "beta": 0.04,
    }
    # Every question has an image, so the mixed-modality fallback is unnecessary.
    upstream.replace_qwen3_with_mixed_modality_forward = lambda: None
    upstream.QwenGRPOTrainer = Trainer
    sys.argv = [sys.argv[0]] + [arg for k, v in options.items() for arg in ("--" + k, str(v))]
    upstream.train()


if __name__ == "__main__":
    main()
