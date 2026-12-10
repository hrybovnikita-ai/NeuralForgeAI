import argparse
import hashlib
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

from ai_engine.nlp.bpe_tokenizer import NeuralForgeBPETokenizer
from ai_engine.nlp.llm_v2 import NeuralForgeLLMV2
from ai_engine.nlp.text_dataset import TextDataset


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "datasets/text"
MODEL_DIR = ROOT / "models"
TOKENIZER_PATH = MODEL_DIR / "llm_v2_tokenizer.json"
BASE_STEPS = 500
EXTENSION_STEPS = 5000
EXTENSION_SCHEDULE = "warmup_cosine_v1"
EXTENSION_START_LR = 0.00003
EXTENSION_MAX_LR = 0.0001
EXTENSION_MIN_LR = 0.00001
EXTENSION_WARMUP_STEPS = 50
EARLY_STOPPING_PATIENCE = 5
VALIDATION_INTERVAL = 50


def get_batch(dataset, batch_size, generator, device):

    indices = torch.randint(
        len(dataset),
        (batch_size,),
        generator=generator
    ).tolist()

    samples = [dataset[i] for i in indices]

    x = torch.stack([s[0] for s in samples])
    y = torch.stack([s[1] for s in samples])

    return x.to(device), y.to(device)


def learning_rate(step, total_steps, warmup=20):

    max_lr = 0.0003
    min_lr = 0.00003

    if step <= warmup:
        return max_lr * step / warmup

    progress = min(
        1.0,
        (step - warmup) / max(1, total_steps - warmup)
    )

    return min_lr + 0.5 * (max_lr - min_lr) * (
        1 + math.cos(math.pi * progress)
    )


def extension_learning_rate(
    step,
    start_step=BASE_STEPS,
    total_steps=EXTENSION_STEPS,
    warmup_steps=EXTENSION_WARMUP_STEPS,
):
    if total_steps <= start_step:
        raise ValueError("total_steps must be greater than start_step.")
    if not start_step <= step <= total_steps:
        raise ValueError("step must be within the extension range.")
    if warmup_steps < 1 or warmup_steps >= total_steps - start_step:
        raise ValueError("warmup_steps must fit inside the extension range.")

    extension_step = step - start_step
    if extension_step == 0:
        return EXTENSION_START_LR
    if extension_step <= warmup_steps:
        progress = extension_step / warmup_steps
        return EXTENSION_START_LR + progress * (
            EXTENSION_MAX_LR - EXTENSION_START_LR
        )

    decay_steps = total_steps - start_step - warmup_steps
    progress = min(1.0, (extension_step - warmup_steps) / decay_steps)
    return EXTENSION_MIN_LR + 0.5 * (
        EXTENSION_MAX_LR - EXTENSION_MIN_LR
    ) * (1 + math.cos(math.pi * progress))


@torch.inference_mode()
def evaluate(model, dataset, batch_size, device):

    model.eval()

    generator = torch.Generator().manual_seed(123)
    losses = []

    for _ in range(10):

        x, y = get_batch(
            dataset, batch_size, generator, device
        )

        logits = model(x)

        loss = F.cross_entropy(
            logits.flatten(0, 1),
            y.flatten()
        )

        losses.append(loss.item())

    model.train()

    return sum(losses) / len(losses)


def save_checkpoint(checkpoint, path):

    temporary = path.with_suffix(".tmp")

    torch.save(checkpoint, temporary)

    temporary.replace(path)


def load_checkpoint(path):
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return torch.load(path, map_location="cpu", weights_only=True)


def _validate_checkpoint_identity(checkpoint, config, fingerprints):
    if (
        checkpoint.get("config") != config
        or checkpoint.get("fingerprints") != fingerprints
    ):
        raise ValueError("Checkpoint model, tokenizer, or dataset changed.")


def _validate_base_checkpoint(
    checkpoint, config, fingerprints, require_final_step=True
):
    _validate_checkpoint_identity(checkpoint, config, fingerprints)
    settings = checkpoint.get("settings")
    step = checkpoint.get("step")
    if (
        not isinstance(settings, dict)
        or settings.get("steps") != BASE_STEPS
        or not isinstance(step, int)
        or (
            step != BASE_STEPS
            if require_final_step
            else not 1 <= step <= BASE_STEPS
        )
        or checkpoint.get("training_mode") == "extension"
    ):
        raise ValueError(
            "Extension requires the completed 500-step LLM v2 checkpoint."
        )
    if (
        not isinstance(settings.get("batch_size"), int)
        or settings["batch_size"] < 1
        or not isinstance(settings.get("seq_len"), int)
        or not 1 <= settings["seq_len"] <= 512
        or not isinstance(checkpoint.get("optimizer_state_dict"), dict)
        or not isinstance(checkpoint.get("generator_state"), torch.Tensor)
    ):
        raise ValueError("Base checkpoint is missing resumable training state.")
    return settings


def _extension_settings(batch_size, seq_len):
    return {
        "steps": EXTENSION_STEPS,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "extension_start_step": BASE_STEPS,
        "lr_schedule": EXTENSION_SCHEDULE,
    }


def _validate_extension_checkpoint(checkpoint, config, fingerprints):
    _validate_checkpoint_identity(checkpoint, config, fingerprints)
    settings = checkpoint.get("settings")
    step = checkpoint.get("step")
    if (
        not isinstance(settings, dict)
        or checkpoint.get("training_mode") != "extension"
        or not isinstance(settings.get("batch_size"), int)
        or not isinstance(settings.get("seq_len"), int)
        or settings
        != _extension_settings(
            settings.get("batch_size"), settings.get("seq_len")
        )
        or not isinstance(step, int)
        or not BASE_STEPS <= step <= EXTENSION_STEPS
        or not isinstance(checkpoint.get("optimizer_state_dict"), dict)
        or not isinstance(checkpoint.get("generator_state"), torch.Tensor)
    ):
        raise ValueError(
            "Extended checkpoint is incompatible; resume with matching data and settings."
        )
    return settings


def _extension_source_settings(checkpoint, resume):
    settings = checkpoint.get("settings")
    if not isinstance(settings, dict):
        raise ValueError("Checkpoint is missing training settings.")

    batch_size = settings.get("batch_size")
    seq_len = settings.get("seq_len")
    if (
        not isinstance(batch_size, int)
        or batch_size < 1
        or not isinstance(seq_len, int)
        or not 1 <= seq_len <= 512
    ):
        raise ValueError("Checkpoint contains invalid training settings.")

    if resume:
        step = checkpoint.get("step")
        if (
            checkpoint.get("training_mode") != "extension"
            or settings.get("steps") != EXTENSION_STEPS
            or settings.get("extension_start_step") != BASE_STEPS
            or settings.get("lr_schedule") != EXTENSION_SCHEDULE
            or not isinstance(step, int)
            or not BASE_STEPS <= step <= EXTENSION_STEPS
        ):
            raise ValueError(
                "Use --extend --resume with a valid extended checkpoint."
            )
    elif checkpoint.get("training_mode") == "extension":
        raise FileExistsError(
            "An extension is already in progress; use --extend --resume."
        )
    elif (
        settings.get("steps") != BASE_STEPS
        or checkpoint.get("step") != BASE_STEPS
    ):
        raise ValueError(
            "Extension requires the completed 500-step LLM v2 checkpoint."
        )

    return settings


def backup_checkpoints(paths, model_dir):
    existing = [Path(path) for path in paths if Path(path).is_file()]
    if not existing:
        raise FileNotFoundError("No LLM v2 checkpoints were found to back up.")

    backup_root = Path(model_dir) / "llm_v2_backups"
    backup_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    backup_dir = backup_root / f"pre_extend_{timestamp}"
    backup_dir.mkdir()

    for source in existing:
        destination = backup_dir / source.name
        shutil.copy2(source, destination)
        if destination.stat().st_size != source.stat().st_size:
            raise OSError(f"Incomplete checkpoint backup: {destination}")

    return backup_dir


def _restore_training_state(checkpoint, model, optimizer, generator):
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    generator.set_state(checkpoint["generator_state"])


def _make_checkpoint(
    step,
    config,
    settings,
    fingerprints,
    model,
    optimizer,
    generator,
    best_loss,
    patience_counter,
    training_mode=None,
):
    checkpoint = {
        "step": step,
        "config": config,
        "settings": settings,
        "fingerprints": fingerprints,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "generator_state": generator.get_state(),
        "best_loss": best_loss,
        "patience": patience_counter,
    }
    if training_mode is not None:
        checkpoint["training_mode"] = training_mode
    return checkpoint


def start_extension(
    base_checkpoint,
    config,
    fingerprints,
    model,
    optimizer,
    generator,
    best_path,
    last_path,
    tokenizer_path,
    model_dir,
):
    base_settings = _validate_base_checkpoint(
        base_checkpoint, config, fingerprints
    )
    backup_dir = backup_checkpoints(
        (best_path, last_path, tokenizer_path), model_dir
    )
    _restore_training_state(base_checkpoint, model, optimizer, generator)
    settings = _extension_settings(
        base_settings["batch_size"], base_settings["seq_len"]
    )
    checkpoint = _make_checkpoint(
        BASE_STEPS,
        config,
        settings,
        fingerprints,
        model,
        optimizer,
        generator,
        base_checkpoint["best_loss"],
        0,
        training_mode="extension",
    )
    save_checkpoint(checkpoint, last_path)
    return BASE_STEPS, base_checkpoint["best_loss"], 0, settings, backup_dir


def resume_extension(
    checkpoint,
    config,
    fingerprints,
    model,
    optimizer,
    generator,
):
    settings = _validate_extension_checkpoint(
        checkpoint, config, fingerprints
    )
    _restore_training_state(checkpoint, model, optimizer, generator)
    return (
        checkpoint["step"],
        checkpoint["best_loss"],
        checkpoint["patience"],
        settings,
    )


def train(args):
    is_extension = bool(getattr(args, "extend", False))
    is_resume = bool(args.resume)
    if is_extension and args.smoke:
        raise ValueError("LLM v2 extension is not available in smoke mode.")

    torch.manual_seed(42)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    prefix = "llm_v2_smoke" if args.smoke else "llm_v2"
    best_path = MODEL_DIR / f"{prefix}_model.pt"
    last_path = MODEL_DIR / f"{prefix}_last.pt"
    source_checkpoint = None
    batch_size = args.batch_size
    seq_len = args.seq_len

    if is_extension:
        if not last_path.is_file():
            raise FileNotFoundError(
                f"Base LLM v2 checkpoint not found: {last_path}"
            )
        source_checkpoint = load_checkpoint(last_path)
        source_settings = _extension_source_settings(
            source_checkpoint, is_resume
        )
        batch_size = source_settings["batch_size"]
        seq_len = source_settings["seq_len"]

    tokenizer = NeuralForgeBPETokenizer()
    tokenizer.load(TOKENIZER_PATH)

    train_path = DATA_DIR / "v2_train.txt"
    val_path = DATA_DIR / "v2_validation.txt"
    train_data = TextDataset(
        tokenizer.encode(train_path.read_text(encoding="utf-8")),
        seq_len,
    )
    val_data = TextDataset(
        tokenizer.encode(val_path.read_text(encoding="utf-8")),
        seq_len,
    )
    fingerprints = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (train_path, val_path, TOKENIZER_PATH)
    }

    config = {
        "vocab_size": tokenizer.vocab_size,
        "d_model": 256,
        "num_heads": 8,
        "num_layers": 6,
        "max_seq_len": 512,
        "dropout": 0.1,
    }
    model = NeuralForgeLLMV2(**config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.0003,
        weight_decay=0.01,
        betas=(0.9, 0.95),
    )
    generator = torch.Generator().manual_seed(42)

    settings = {
        "steps": args.steps,
        "batch_size": batch_size,
        "seq_len": seq_len,
    }
    start_step = 0
    best_loss = float("inf")
    patience_counter = 0

    if is_extension:
        if is_resume:
            start_step, best_loss, patience_counter, settings = resume_extension(
                source_checkpoint,
                config,
                fingerprints,
                model,
                optimizer,
                generator,
            )
            print(f"Resuming extended training from step {start_step}")
        else:
            if not best_path.is_file():
                raise FileNotFoundError(
                    f"Base best checkpoint not found: {best_path}"
                )
            best_checkpoint = load_checkpoint(best_path)
            _validate_base_checkpoint(
                best_checkpoint,
                config,
                fingerprints,
                require_final_step=False,
            )
            (
                start_step,
                best_loss,
                patience_counter,
                settings,
                backup_dir,
            ) = start_extension(
                source_checkpoint,
                config,
                fingerprints,
                model,
                optimizer,
                generator,
                best_path,
                last_path,
                TOKENIZER_PATH,
                MODEL_DIR,
            )
            print(f"Backed up LLM v2 artifacts to {backup_dir}")
    elif is_resume:
        checkpoint = load_checkpoint(last_path)
        if checkpoint.get("training_mode") == "extension":
            raise ValueError(
                "Extended checkpoints require both --extend and --resume."
            )
        if (
            checkpoint["config"] != config
            or checkpoint["settings"] != settings
            or checkpoint["fingerprints"] != fingerprints
        ):
            raise ValueError("Resume configuration or dataset changed.")

        _restore_training_state(
            checkpoint, model, optimizer, generator
        )
        start_step = checkpoint["step"]
        best_loss = checkpoint["best_loss"]
        patience_counter = checkpoint["patience"]
        print(f"Resuming from step {start_step}")
    elif last_path.exists() or best_path.exists():
        raise FileExistsError(
            "Checkpoint exists. Use --resume or back it up."
        )

    total_steps = settings["steps"]
    if (
        start_step >= total_steps
        or patience_counter >= EARLY_STOPPING_PATIENCE
    ):
        print("Training already completed.")
        return

    writer = SummaryWriter(
        str(ROOT / "runs" / prefix),
        purge_step=start_step + 1 if start_step > 0 else None,
    )

    print(f"Training device: {device}")
    print(f"Vocabulary: {tokenizer.vocab_size}")
    print(f"Parameters: {model.count_parameters()}")
    print(f"Train samples: {len(train_data)}")
    print(f"Validation samples: {len(val_data)}")

    model.train()
    try:
        for step in range(start_step + 1, total_steps + 1):
            if is_extension:
                lr = extension_learning_rate(
                    step,
                    start_step=settings["extension_start_step"],
                    total_steps=total_steps,
                )
            else:
                lr = learning_rate(
                    step,
                    total_steps,
                    warmup=min(20, max(1, total_steps // 10)),
                )

            for group in optimizer.param_groups:
                group["lr"] = lr

            x, y = get_batch(
                train_data,
                batch_size,
                generator,
                device,
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(
                logits.flatten(0, 1),
                y.flatten(),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            writer.add_scalar("Loss/Train", loss.item(), step)
            writer.add_scalar(
                "Perplexity/Train",
                math.exp(min(loss.item(), 20)),
                step,
            )
            writer.add_scalar("LearningRate", lr, step)

            if step % 10 == 0 or step == start_step + 1:
                print(
                    f"Step {step}/{total_steps} | "
                    f"Loss: {loss.item():.4f} | "
                    f"LR: {lr:.7f}"
                )

            if step % VALIDATION_INTERVAL == 0 or step == total_steps:
                val_loss = evaluate(
                    model,
                    val_data,
                    batch_size,
                    device,
                )
                perplexity = math.exp(min(val_loss, 20))
                writer.add_scalar("Loss/Validation", val_loss, step)
                writer.add_scalar(
                    "Perplexity/Validation",
                    perplexity,
                    step,
                )
                print(
                    f"Validation | Loss: {val_loss:.4f} | "
                    f"Perplexity: {perplexity:.2f}"
                )

                improved = val_loss < best_loss
                if improved:
                    best_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1

                checkpoint = _make_checkpoint(
                    step,
                    config,
                    settings,
                    fingerprints,
                    model,
                    optimizer,
                    generator,
                    best_loss,
                    patience_counter,
                    training_mode="extension" if is_extension else None,
                )
                if improved:
                    save_checkpoint(checkpoint, best_path)
                    print("Best model saved!")
                save_checkpoint(checkpoint, last_path)
                writer.flush()

                if patience_counter >= EARLY_STOPPING_PATIENCE:
                    print("Early stopping activated")
                    break
    finally:
        writer.close()

    print("Training completed!")
    print(f"Best validation loss: {best_loss:.4f}")
    print(f"Best model: {best_path}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Training target (default: 500; extension target: 5000)",
    )

    parser.add_argument(
        "--batch-size", type=int, default=4
    )

    parser.add_argument(
        "--seq-len", type=int, default=64
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume a checkpoint; combine with --extend for extension resume",
    )

    parser.add_argument(
        "--extend",
        action="store_true",
        help="Extend the completed 500-step LLM v2 checkpoint to 5000 steps",
    )

    parser.add_argument(
        "--smoke", action="store_true"
    )

    args = parser.parse_args()

    if args.steps is None:
        args.steps = EXTENSION_STEPS if args.extend else BASE_STEPS
    elif args.extend and args.steps != EXTENSION_STEPS:
        parser.error("--extend requires --steps 5000 or no --steps value")

    if (
        args.steps < 1
        or args.batch_size < 1
        or not 1 <= args.seq_len <= 512
    ):
        parser.error("Invalid training parameters")

    if args.extend and args.smoke:
        parser.error("--extend cannot be combined with --smoke")

    train(args)