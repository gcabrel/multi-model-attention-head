"""Fine-tune OpenVLA-7B on confounded LIBERO demonstrations for RAWR Phase 1.

This script takes NPZ demo files (collected by collect_training_data_pi05.py or
any policy producing the same format) and fine-tunes OpenVLA with LoRA on the
confounded data. The goal is to train the model on demonstrations where a
confounder (e.g., position) is spuriously correlated with the task.

NPZ format expected:
    images:           (T, H, W, 3) uint8
    actions:          (T, 7) float32  [dx, dy, dz, roll, pitch, yaw, gripper]
    task_description: str

Usage (single GPU):
    python scripts/train_openvla_confounded.py \
        --data-dir ~/Desktop/RAWR_Final/data/confounded_demos/task1a/ \
        --task-name task1a_cream_cheese_confounded \
        --output-dir ~/Desktop/RAWR_Final/checkpoints/openvla_task1a

Usage (multi-GPU DDP):
    torchrun --standalone --nnodes 1 --nproc-per-node 4 \\
        scripts/train_openvla_confounded.py \\
        --data-dir ... --task-name ... --output-dir ...
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset

# ── OpenVLA imports ──────────────────────────────────────────────────────
from transformers import AutoModelForVision2Seq, AutoProcessor

# Import ActionTokenizer and PurePromptBuilder from local copies (avoids heavy prismatic deps)
SCRIPT_DIR = Path(__file__).resolve().parent
UTILS_DIR = SCRIPT_DIR / "openvla_utils"
if UTILS_DIR.exists():
    sys.path.insert(0, str(UTILS_DIR))
else:
    # Fallback: try full openvla repo
    for candidate in [Path.home() / "openvla", Path.home() / "research" / "repos" / "openvla"]:
        if candidate.exists() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
            break

from action_tokenizer import ActionTokenizer
from base_prompter import PurePromptBuilder

# HuggingFace IGNORE_INDEX
IGNORE_INDEX = -100


# ── Dataset ───────────────────────────────────────────────────────────────

class ConfoundedDemoDataset(Dataset):
    """PyTorch Dataset over individual (image, action) timesteps from NPZ demos.

    Each NPZ file is one episode. We flatten all timesteps across episodes
    into a single index, yielding tokenized training examples.
    """

    def __init__(
        self,
        data_dir: Path,
        action_tokenizer: ActionTokenizer,
        base_tokenizer,
        image_transform,
        action_stats: dict[str, np.ndarray],
    ):
        self.action_tokenizer = action_tokenizer
        self.base_tokenizer = base_tokenizer
        self.image_transform = image_transform
        self.action_stats = action_stats

        # Load all NPZ files and build flat index → (episode_idx, timestep)
        self.episodes = []
        self._index = []  # list of (episode_idx, timestep_idx)

        npz_files = sorted(Path(data_dir).glob("demo_*.npz"))
        if not npz_files:
            raise FileNotFoundError(f"No demo_*.npz files in {data_dir}")

        for ep_idx, npz_path in enumerate(npz_files):
            data = np.load(str(npz_path), allow_pickle=True)
            images = data["images"]       # (T, H, W, 3)
            actions = data["actions"]     # (T, 7)
            task_desc = str(data["task_description"])

            self.episodes.append({
                "images": images,
                "actions": actions,
                "task_description": task_desc,
            })

            n_steps = len(actions)
            for t in range(n_steps):
                self._index.append((ep_idx, t))

        print(f"Loaded {len(self.episodes)} episodes, {len(self._index)} timesteps")

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> dict:
        ep_idx, t = self._index[idx]
        ep = self.episodes[ep_idx]

        image = Image.fromarray(ep["images"][t]).convert("RGB")
        raw_action = ep["actions"][t].astype(np.float32)  # (7,)
        instruction = ep["task_description"].lower()

        # Normalize action to [-1, 1] using q01/q99 stats
        q01 = self.action_stats["q01"]
        q99 = self.action_stats["q99"]
        mask = self.action_stats.get("mask", np.ones(7, dtype=bool))
        denom = q99 - q01
        denom = np.where(denom < 1e-8, 1.0, denom)  # avoid div by zero
        normalized = np.where(mask, (raw_action - q01) / denom * 2.0 - 1.0, raw_action)
        normalized = np.clip(normalized, -1.0, 1.0)

        # Build prompt using PurePromptBuilder (same as official fine-tuning)
        prompt_builder = PurePromptBuilder("openvla")
        conversation = [
            {"from": "human", "value": f"What action should the robot take to {instruction}?"},
            {"from": "gpt", "value": self.action_tokenizer(normalized)},
        ]
        for turn in conversation:
            prompt_builder.add_turn(turn["from"], turn["value"])

        # Tokenize
        input_ids = self.base_tokenizer(
            prompt_builder.get_prompt(), add_special_tokens=True
        ).input_ids
        labels = list(input_ids)

        # Tensorize
        input_ids = torch.tensor(input_ids)
        labels = torch.tensor(labels)
        pixel_values = self.image_transform(image)

        # Mask labels: only compute loss on action tokens (last 7+1 positions)
        # The 7 action tokens + 1 EOS token are at the end
        labels[: -(len(raw_action) + 1)] = IGNORE_INDEX

        return dict(pixel_values=pixel_values, input_ids=input_ids, labels=labels)


# ── Collator ──────────────────────────────────────────────────────────────

class ActionPredictionCollator:
    """Pad input_ids and labels to same length within a batch."""

    def __init__(self, model_max_length: int, pad_token_id: int):
        self.model_max_length = model_max_length
        self.pad_token_id = pad_token_id

    def __call__(self, instances: list[dict]) -> dict:
        input_ids = [inst["input_ids"] for inst in instances]
        labels = [inst["labels"] for inst in instances]
        pixel_values = [inst["pixel_values"] for inst in instances]

        input_ids = pad_sequence(input_ids, batch_first=True, padding_value=self.pad_token_id)
        labels = pad_sequence(labels, batch_first=True, padding_value=IGNORE_INDEX)

        # Truncate
        input_ids = input_ids[:, : self.model_max_length]
        labels = labels[:, : self.model_max_length]

        attention_mask = input_ids.ne(self.pad_token_id)

        if isinstance(pixel_values[0], torch.Tensor):
            pixel_values = torch.stack(pixel_values)
        elif isinstance(pixel_values[0], dict):
            pixel_values = {
                k: torch.stack([pv[k] for pv in pixel_values])
                for k in pixel_values[0]
            }

        return dict(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )


# ── Action statistics ─────────────────────────────────────────────────────

def compute_action_stats(data_dir: Path) -> dict[str, np.ndarray]:
    """Compute q01/q99 action normalization stats from all NPZ demos."""
    all_actions = []
    for npz_path in sorted(Path(data_dir).glob("demo_*.npz")):
        data = np.load(str(npz_path), allow_pickle=True)
        all_actions.append(data["actions"])

    all_actions = np.concatenate(all_actions, axis=0)  # (N, 7)
    q01 = np.percentile(all_actions, 1, axis=0).astype(np.float32)
    q99 = np.percentile(all_actions, 99, axis=0).astype(np.float32)

    # Mask: normalize all 7 dims (xyz + rotation + gripper)
    mask = np.ones(7, dtype=bool)

    stats = {"q01": q01, "q99": q99, "mask": mask}
    print(f"Action stats from {len(all_actions)} timesteps:")
    print(f"  q01: {q01}")
    print(f"  q99: {q99}")
    return stats


def save_dataset_statistics(stats: dict, task_name: str, output_dir: Path) -> None:
    """Save dataset_statistics.json for inference denormalization."""
    # Format matches what OpenVLA expects at inference time
    dataset_statistics = {
        task_name: {
            "action": {
                "q01": stats["q01"].tolist(),
                "q99": stats["q99"].tolist(),
                "mask": stats["mask"].tolist(),
            }
        }
    }
    path = output_dir / "dataset_statistics.json"
    with open(path, "w") as f:
        json.dump(dataset_statistics, f, indent=2)
    print(f"Saved dataset statistics to {path}")


# ── Training ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Fine-tune OpenVLA on confounded LIBERO demos")
    parser.add_argument("--data-dir", type=str, required=True,
                        help="Directory containing demo_*.npz files")
    parser.add_argument("--task-name", type=str, required=True,
                        help="Task name for dataset statistics key (e.g., task1a_cream_cheese_confounded)")
    parser.add_argument("--output-dir", type=str, required=True,
                        help="Directory to save fine-tuned checkpoint")
    parser.add_argument("--vla-path", type=str, default="openvla/openvla-7b",
                        help="Pretrained OpenVLA checkpoint path")

    # Training hyperparameters
    parser.add_argument("--batch-size", type=int, default=12,
                        help="Per-GPU batch size (12 for 48GB, 24 for 80GB)")
    parser.add_argument("--max-steps", type=int, default=5000,
                        help="Max training steps (confounded fine-tuning is short)")
    parser.add_argument("--learning-rate", type=float, default=5e-4,
                        help="Learning rate for AdamW")
    parser.add_argument("--grad-accum-steps", type=int, default=1,
                        help="Gradient accumulation steps")
    parser.add_argument("--save-steps", type=int, default=1000,
                        help="Save checkpoint every N gradient steps")
    parser.add_argument("--epochs", type=int, default=0,
                        help="Number of epochs (0 = use max-steps instead)")
    parser.add_argument("--image-aug", action="store_true",
                        help="Enable image augmentation (random crop, color jitter)")

    # LoRA config
    parser.add_argument("--lora-rank", type=int, default=32,
                        help="LoRA rank")
    parser.add_argument("--no-lora", action="store_true",
                        help="Disable LoRA (full fine-tuning — needs more VRAM)")

    # Misc
    parser.add_argument("--num-workers", type=int, default=4,
                        help="DataLoader num_workers")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb-project", type=str, default="rawr-confounded")
    parser.add_argument("--no-wandb", action="store_true")

    args = parser.parse_args()

    # ── Setup ─────────────────────────────────────────────────────────
    assert torch.cuda.is_available(), "Fine-tuning requires GPU"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # DDP setup (optional — works on single GPU too)
    use_ddp = int(os.environ.get("WORLD_SIZE", 1)) > 1
    if use_ddp:
        dist.init_process_group("nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        is_main = local_rank == 0
    else:
        device = torch.device("cuda:0")
        torch.cuda.set_device(0)
        is_main = True

    if is_main:
        print(f"Fine-tuning OpenVLA on confounded demos from {data_dir}")
        print(f"Task: {args.task_name}")
        print(f"Output: {output_dir}")
        print(f"DDP: {use_ddp}, Device: {device}")

    # ── Load model ────────────────────────────────────────────────────
    if is_main:
        print(f"Loading {args.vla_path}...")

    processor = AutoProcessor.from_pretrained(args.vla_path, trust_remote_code=True)
    vla = AutoModelForVision2Seq.from_pretrained(
        args.vla_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).to(device)

    # ── Apply LoRA ────────────────────────────────────────────────────
    if not args.no_lora:
        from peft import LoraConfig, PeftModel, get_peft_model

        lora_config = LoraConfig(
            r=args.lora_rank,
            lora_alpha=min(args.lora_rank, 16),
            lora_dropout=0.0,
            target_modules="all-linear",
            init_lora_weights="gaussian",
        )
        vla = get_peft_model(vla, lora_config)
        if is_main:
            vla.print_trainable_parameters()
    else:
        if is_main:
            print("Full fine-tuning (no LoRA)")

    # Wrap with DDP
    if use_ddp:
        from torch.nn.parallel import DistributedDataParallel as DDP
        vla = DDP(vla, device_ids=[device.index], find_unused_parameters=True,
                  gradient_as_bucket_view=True)

    vla_module = vla.module if use_ddp else vla
    # If using LoRA with PEFT, the underlying model is wrapped
    base_model = getattr(vla_module, "base_model", vla_module)
    base_model = getattr(base_model, "model", base_model)

    # ── Create action tokenizer + compute stats ───────────────────────
    action_tokenizer = ActionTokenizer(processor.tokenizer)

    if is_main:
        print("Computing action normalization statistics...")
    action_stats = compute_action_stats(data_dir)

    # Save dataset statistics for inference
    if is_main:
        save_dataset_statistics(action_stats, args.task_name, output_dir)

    # ── Create dataset and dataloader ─────────────────────────────────
    dataset = ConfoundedDemoDataset(
        data_dir=data_dir,
        action_tokenizer=action_tokenizer,
        base_tokenizer=processor.tokenizer,
        image_transform=processor.image_processor.apply_transform,
        action_stats=action_stats,
    )

    sampler = None
    if use_ddp:
        from torch.utils.data.distributed import DistributedSampler
        sampler = DistributedSampler(dataset, shuffle=True)

    collator = ActionPredictionCollator(
        model_max_length=processor.tokenizer.model_max_length,
        pad_token_id=processor.tokenizer.pad_token_id,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        collate_fn=collator,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    # ── Optimizer ─────────────────────────────────────────────────────
    trainable_params = [p for p in vla.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=args.learning_rate, weight_decay=0.0)

    if is_main:
        n_trainable = sum(p.numel() for p in trainable_params)
        print(f"Trainable params: {n_trainable:,}")
        print(f"Dataset: {len(dataset)} timesteps, batch_size={args.batch_size}")
        steps_per_epoch = len(dataloader) // args.grad_accum_steps
        print(f"Steps/epoch: {steps_per_epoch}")

    # ── W&B ───────────────────────────────────────────────────────────
    if is_main and not args.no_wandb:
        try:
            import wandb
            wandb.init(
                project=args.wandb_project,
                name=f"openvla+{args.task_name}+lr{args.learning_rate}+lora-r{args.lora_rank}",
                config=vars(args),
            )
        except ImportError:
            print("wandb not installed, skipping logging")
            args.no_wandb = True

    # ── Training loop ─────────────────────────────────────────────────
    recent_losses = deque(maxlen=args.grad_accum_steps)
    recent_accuracies = deque(maxlen=args.grad_accum_steps)
    gradient_step = 0
    epoch = 0
    t_start = time.time()

    max_steps = args.max_steps
    if args.epochs > 0:
        max_steps = args.epochs * (len(dataloader) // args.grad_accum_steps)
        if is_main:
            print(f"Training for {args.epochs} epochs = {max_steps} gradient steps")

    vla.train()
    optimizer.zero_grad()

    while gradient_step < max_steps:
        epoch += 1
        if use_ddp and sampler is not None:
            sampler.set_epoch(epoch)

        for batch_idx, batch in enumerate(dataloader):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = vla(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    pixel_values=batch["pixel_values"].to(torch.bfloat16).to(device),
                    labels=batch["labels"].to(device),
                )
                loss = output.loss

            normalized_loss = loss / args.grad_accum_steps
            normalized_loss.backward()

            # Compute action token accuracy
            try:
                n_img_tokens = base_model.vision_backbone.featurizer.patch_embed.num_patches
                action_logits = output.logits[:, n_img_tokens:-1]
                action_preds = action_logits.argmax(dim=2)
                action_gt = batch["labels"][:, 1:].to(device)
                mask = action_gt > action_tokenizer.action_token_begin_idx
                if mask.sum() > 0:
                    correct = (action_preds == action_gt) & mask
                    accuracy = correct.sum().float() / mask.sum().float()
                else:
                    accuracy = torch.tensor(0.0)
            except AttributeError:
                accuracy = torch.tensor(0.0)

            recent_losses.append(loss.item())
            recent_accuracies.append(accuracy.item())

            # Gradient step
            if (batch_idx + 1) % args.grad_accum_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
                gradient_step += 1

                # Log
                if is_main and gradient_step % 10 == 0:
                    avg_loss = sum(recent_losses) / len(recent_losses)
                    avg_acc = sum(recent_accuracies) / len(recent_accuracies)
                    elapsed = time.time() - t_start
                    print(
                        f"[step {gradient_step}/{max_steps}] "
                        f"loss={avg_loss:.4f}  acc={avg_acc:.3f}  "
                        f"elapsed={elapsed:.0f}s"
                    )
                    if not args.no_wandb:
                        wandb.log(
                            {"train_loss": avg_loss, "action_accuracy": avg_acc},
                            step=gradient_step,
                        )

                # Save checkpoint
                if gradient_step > 0 and gradient_step % args.save_steps == 0:
                    _save_checkpoint(
                        vla, vla_module, processor, args, output_dir,
                        gradient_step, is_main, use_ddp,
                    )

                if gradient_step >= max_steps:
                    break

    # ── Final save ────────────────────────────────────────────────────
    _save_checkpoint(
        vla, vla_module, processor, args, output_dir,
        gradient_step, is_main, use_ddp,
    )

    if is_main:
        elapsed = time.time() - t_start
        print(f"Training complete: {gradient_step} steps in {elapsed:.0f}s")
        print(f"Checkpoint saved to {output_dir}")
        if not args.no_wandb:
            wandb.finish()

    if use_ddp:
        dist.destroy_process_group()


def _save_checkpoint(
    vla, vla_module, processor, args, output_dir,
    gradient_step, is_main, use_ddp,
):
    """Save model checkpoint, merging LoRA weights if applicable."""
    if use_ddp:
        dist.barrier()

    if not is_main:
        if use_ddp:
            dist.barrier()
        return

    print(f"Saving checkpoint at step {gradient_step}...")

    if not args.no_lora:
        from peft import PeftModel

        # Save adapter to temp dir, then merge
        adapter_dir = output_dir / "adapter_tmp"
        adapter_dir.mkdir(exist_ok=True)
        vla_module.save_pretrained(str(adapter_dir))

        # Reload base model + merge LoRA
        base_vla = AutoModelForVision2Seq.from_pretrained(
            args.vla_path,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        merged_vla = PeftModel.from_pretrained(base_vla, str(adapter_dir))
        merged_vla = merged_vla.merge_and_unload()
        merged_vla.save_pretrained(str(output_dir))

        # Cleanup adapter dir
        import shutil
        shutil.rmtree(str(adapter_dir), ignore_errors=True)
    else:
        vla_module.save_pretrained(str(output_dir))

    processor.save_pretrained(str(output_dir))
    print(f"Checkpoint saved to {output_dir} (step {gradient_step})")

    if use_ddp:
        dist.barrier()


if __name__ == "__main__":
    main()
