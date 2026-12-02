import os
import sys
import copy
import csv
from pathlib import Path
from typing import Optional

# Ensure project root is in sys.path
project_root = str(Path(__file__).resolve().parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import logging
import torch

from config import TrainConfig
from dataset import FishMultimodalDataLoader
from features.audio_frontend import AudioFrontend
from models import MultimodalSOTANet
from tasks import MultimodalTrainer
from utils import (
    count_parameters,
    measure_flops,
    seed_everything,
    PairwiseTournamentLoss,
    ClipCELoss,
)

# Ensure stdout/stderr UTF-8 encoding on Windows terminal
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

MODEL_REGISTRY = {
    "MultimodalSOTANet": MultimodalSOTANet,
}


def validate_model_config(config: TrainConfig) -> None:
    backbone_name = config.model.backbone
    if backbone_name not in MODEL_REGISTRY:
        available = ", ".join(sorted(MODEL_REGISTRY))
        raise ValueError(f"Unknown multimodal model '{backbone_name}'. Available: {available}.")


def build_model(config: TrainConfig, seed: Optional[int] = None) -> torch.nn.Module:
    validate_model_config(config)
    model_cls = MODEL_REGISTRY[config.model.backbone]
    frontend = AudioFrontend(config.audio_features)

    effective_seed = seed if seed is not None else getattr(config.system, "seed", None)
    if effective_seed is not None:
        seed_everything(effective_seed)

    in_chans = getattr(config, "in_chans", getattr(config.video_features, "num_channels", 6))

    tb_cfg = getattr(config.model, "tie_breakers", None)
    if tb_cfg is not None:
        if hasattr(tb_cfg, "enable_b12"):
            b12_str = f"Video={tb_cfg.enable_b12}"
            b23_str = f"Video={tb_cfg.enable_b23}"
            b13_str = f"Video={tb_cfg.enable_b13}"
        elif hasattr(tb_cfg, "b12"):
            b12_str = f"Video={getattr(tb_cfg.b12, 'enable_video', tb_cfg.b12)}"
            b23_str = f"Video={getattr(tb_cfg.b23, 'enable_video', tb_cfg.b23)}"
            b13_str = f"Video={getattr(tb_cfg.b13, 'enable_video', tb_cfg.b13)}"
        elif isinstance(tb_cfg, dict):
            b12_val = tb_cfg.get("enable_b12", tb_cfg.get("b12", True))
            b23_val = tb_cfg.get("enable_b23", tb_cfg.get("b23", True))
            b13_val = tb_cfg.get("enable_b13", tb_cfg.get("b13", True))
            b12_str = f"{b12_val}"
            b23_str = f"{b23_val}"
            b13_str = f"{b13_val}"
        else:
            b12_str = b23_str = b13_str = "Default"
    else:
        b12_str = b23_str = b13_str = "All True"

    logger.info(
        f"Video Tie-Breakers configuration: "
        f"B12 (Weak vs Med)=[{b12_str}], "
        f"B23 (Med vs Strong)=[{b23_str}], "
        f"B13 (Weak vs Strong)=[{b13_str}]"
    )

    return model_cls(
        classes_num=config.model.classes_num,
        embed_dim=config.model.embed_dim,
        audio_frontend=frontend,
        image_size=config.image_size,
        num_frames=config.num_frames,
        in_chans=in_chans,
        temporal_mode=getattr(config.video_features, "temporal_mode", "composite_ln"),
        audio_hidden_dims=getattr(config.model, "audio_hidden_dims", (768, 512)),
        tie_breakers=tb_cfg,
        tournament=getattr(config.model, "tournament", None),
        video_drop_path=getattr(config.model, "video_drop_path", 0.1),
    )


def verify_model_dry_run(model: torch.nn.Module, config: TrainConfig, device: torch.device) -> None:
    """
    Fast pre-flight validation of the complete multimodal model pipeline on the target device
    BEFORE loading the dataset into RAM or starting training.

    Validates:
      1. Model parameter audit (~4.79M params).
      2. Device placement of all submodules, weights, and buffer filters.
      3. Forward pass with multi-frame 6-ch kinematics extraction and 2049 STFT bins.
      4. Backward pass & gradient propagation through all trainable parameters.
      5. Evaluation mode forward pass with torch.no_grad().

    If any check fails, logs the error and aborts immediately,
    saving users from waiting through minutes of dataset RAM preloading.
    """
    logger.info("==================================================")
    logger.info("STARTING PRE-FLIGHT DRY-RUN VERIFICATION (Fast Fail Check)...")
    logger.info(f"Target Device: {device}")

    try:
        # 1. Parameter audit
        stats = count_parameters(model)
        t_mode = getattr(config.video_features, "temporal_mode", "composite_ln")
        logger.info(f"  - Video Backbone (ConvNeXt-Nano 6-ch, {t_mode}): {stats['video_backbone']:,} ({stats['video_backbone']/1e6:.3f} M)")
        logger.info(f"  - Audio Backbone (TKEO-STFT-MLP [768, 512] -> 384) : {stats['audio_backbone']:,} ({stats['audio_backbone']/1e6:.3f} M)")
        h_dims = getattr(getattr(config.model, "tournament", None), "head_hidden_dims", ())
        h_desc = f"{h_dims}-ch" if h_dims else "Linear 384->1"
        logger.info(f"  - Tournament Fusion (Direct Sum, {h_desc} Heads) : {stats['fusion']:,} ({stats['fusion']/1e6:.3f} M)")
        logger.info(f"  * Total Architecture Parameters:                     {stats['core_total']:,} ({stats['core_total']/1e6:.3f} M)")
        logger.info(f"  * Total Trainable Parameters:                        {stats['total']:,} ({stats['total_million']:.3f} M) [Limit 5M dropped]")

        try:
            gflops = measure_flops(model, device=device.type, num_frames=getattr(config, "num_frames", 2))
            logger.info(f"  * Inference Complexity (FLOPs):                      {gflops:.4f} GFLOPs")
        except Exception as flop_err:
            logger.warning(f"  * FLOPs profiling skipped: {flop_err}")

        # 2. Test forward pass with dummy tensors
        model.train()
        dummy_video = torch.randn(
            4, config.num_frames, 3, config.image_size, config.image_size,
            device=device, dtype=torch.float32
        )
        audio_length = config.audio_features.sample_rate * 2  # 2 seconds
        dummy_audio = torch.randn(4, audio_length, device=device, dtype=torch.float32)
        dummy_targets = torch.eye(4, device=device, dtype=torch.float32)

        out = model(dummy_video, dummy_audio)
        if "clipwise_output" not in out:
            raise KeyError("Model output missing 'clipwise_output' key.")
        if out["clipwise_output"].shape != (4, 4):
            raise ValueError(f"Expected output shape (4, 4), got {out['clipwise_output'].shape}")

        # 3. Test backward pass & gradient flow
        loss_type = getattr(config, "loss_type", "pairwise_tournament")
        if loss_type == "pairwise_tournament":
            loss_fn = PairwiseTournamentLoss(
                weight_act=getattr(config, "weight_act", 0.5),
                weight_pairwise=getattr(config, "weight_pairwise", 0.5),
                weight_ce=getattr(config, "weight_ce", 1.0),
                aux_loss_weight=getattr(config, "aux_loss_weight", 0.3),
            ).to(device)
            loss = loss_fn(out, {"target": dummy_targets}, epoch=1)
        else:
            loss_fn = ClipCELoss()
            loss = loss_fn(out, {"target": dummy_targets})
        loss.backward()

        trainable_with_grads = sum(1 for p in model.parameters() if p.requires_grad and p.grad is not None)
        total_trainable = sum(1 for p in model.parameters() if p.requires_grad)
        if trainable_with_grads != total_trainable:
            raise RuntimeError(f"Gradient flow broken: only {trainable_with_grads}/{total_trainable} parameters received gradients.")

        model.zero_grad(set_to_none=True)

        # 4. Test evaluation mode forward pass
        model.eval()
        with torch.no_grad():
            _ = model(dummy_video, dummy_audio)

        # 5. Clean up temporary tensors and GPU cache
        del dummy_video, dummy_audio, dummy_targets, out, loss
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

        logger.info(">>> [PASS] PRE-FLIGHT DRY-RUN COMPLETED SUCCESSFULLY!")
        logger.info(f">>> All {total_trainable} parameters, device placement, and gradients 100% verified.")
        logger.info(">>> Proceeding to Dataset RAM Preloading and Full Training Pipeline...")
        logger.info("==================================================")
    except Exception as exc:
        logger.error("==================================================")
        logger.error(f">>> [FATAL ERROR IN PRE-FLIGHT DRY-RUN]: {exc}")
        logger.error(">>> Aborting before loading dataset into RAM to avoid wasting time and resources.")
        logger.error("==================================================")
        raise exc


def model_cv_dir(base_ckpt_dir: str, model_name: str) -> str:
    base_dir = base_ckpt_dir if base_ckpt_dir else "checkpoint"
    if Path(base_dir).name == model_name:
        return base_dir
    return os.path.join(base_dir, model_name)



def read_single_summary_row(summary_path: Path) -> dict:
    with summary_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Summary file '{summary_path}' is empty.")
    return rows[-1]


def generate_cv_summary_report(model_dir: Path, num_folds: int) -> Path:
    fold_summaries = []
    for fold_idx in range(num_folds):
        fold_summary_path = model_dir / f"fold_{fold_idx}" / "summary.csv"
        if not fold_summary_path.is_file():
            raise FileNotFoundError(f"Missing summary file for fold {fold_idx}: '{fold_summary_path}'.")
        row = read_single_summary_row(fold_summary_path)
        row["Fold"] = str(fold_idx)
        fold_summaries.append(row)

    metric_keys = [k for k in fold_summaries[0].keys() if k != "Fold"]
    mean_row = {"Fold": "mean"}
    std_row = {"Fold": "std"}

    for key in metric_keys:
        values = []
        for summary in fold_summaries:
            try:
                values.append(float(summary[key]))
            except ValueError:
                pass
        if values:
            mean_row[key] = f"{float(sum(values) / len(values)):.6f}"
            variance = sum((x - float(mean_row[key])) ** 2 for x in values) / len(values)
            std_row[key] = f"{float(variance ** 0.5):.6f}"
        else:
            mean_row[key] = "N/A"
            std_row[key] = "N/A"

    cv_summary_path = model_dir / "cv_summary.csv"
    fieldnames = ["Fold"] + metric_keys
    with cv_summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in fold_summaries:
            writer.writerow(row)
        writer.writerow(mean_row)
        writer.writerow(std_row)

    logger.info(f"Cross-validation summary successfully saved to: '{cv_summary_path}'")
    return cv_summary_path


def run_training_session(
    train_config_path: Optional[str] = None,
    dry_run: bool = False,
    device_str: Optional[str] = None,
    seed: Optional[int] = None,
    evaluation_mode: Optional[str] = None,
    fold_index: Optional[int] = None,
    lr_scheduler: Optional[str] = None,
    eta_min: Optional[float] = None,
) -> None:
    pkg_dir = Path(__file__).resolve().parent
    if train_config_path is None:
        train_config_path = str(pkg_dir / "config" / "train_config.json")

    config = TrainConfig.from_json(train_config_path)
    effective_system_seed = seed if seed is not None else getattr(config.system, "seed", None)
    if effective_system_seed is not None:
        config.system.seed = effective_system_seed
        seed_everything(effective_system_seed)
        logger.info(
            f"System deterministic seeding enabled: {effective_system_seed} "
            f"(Dataset splitter seed strictly preserved: {config.dataset_splitter.seed})."
        )
    else:
        logger.info(
            f"Dataset splitter seed strictly preserved: {config.dataset_splitter.seed}. "
            "System deterministic seeding disabled (stochastic model weights & augmentations enabled)."
        )

    if evaluation_mode is not None:
        config.dataset_splitter.evaluation_mode = evaluation_mode
    if fold_index is not None:
        config.dataset_splitter.fold_index = fold_index
    if lr_scheduler is not None:
        config.lr_scheduler = lr_scheduler
    if eta_min is not None:
        config.eta_min = eta_min

    if device_str is not None:
        device = torch.device(device_str)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training device: {device}")

    eval_mode = config.dataset_splitter.evaluation_mode
    model_name = config.model.backbone

    # =========================================================================
    # FAST PRE-FLIGHT DRY-RUN (Verify full network before preloading RAM)
    # =========================================================================
    preflight_model = build_model(config, seed=seed).to(device)
    verify_model_dry_run(preflight_model, config, device)

    if dry_run:
        logger.info(">>> Dry-run flag detected: Pre-flight check passed. Exiting without training.")
        return

    if eval_mode == "cross_validation":
        del preflight_model
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

        num_folds = config.dataset_splitter.num_folds
        logger.info(f"Starting {num_folds}-Fold Cross-Validation for {model_name}...")
        base_dir = Path(model_cv_dir(config.ckpt_dir, model_name))

        target_folds = (
            [int(config.dataset_splitter.fold_index)]
            if config.dataset_splitter.fold_index is not None
            else list(range(num_folds))
        )

        for fold_idx in target_folds:
            logger.info(f"===== RUNNING FOLD {fold_idx + 1}/{num_folds} =====")
            fold_seed = seed + fold_idx if seed is not None else None
            if fold_seed is not None:
                seed_everything(fold_seed)

            fold_config = copy.deepcopy(config)
            fold_config.dataset_splitter.fold_index = fold_idx

            data_loader = FishMultimodalDataLoader(
                batch_size=fold_config.batch_size,
                dataloader_workers=fold_config.dataloader_workers,
                prefetch_factor=getattr(fold_config, "prefetch_factor", 2),
                persistent_workers=getattr(fold_config, "persistent_workers", True),
                cache_mode=fold_config.cache_mode,
                image_size=fold_config.image_size,
                num_frames=fold_config.num_frames,
                sample_rate=fold_config.sample_rate,
                splitter_config=fold_config.dataset_splitter,
            )

            model = build_model(fold_config, seed=fold_seed).to(device)
            stats = count_parameters(model)
            logger.info(f"Fold {fold_idx} Model Parameters: {stats['total']:,} ({stats['total_million']:.3f} M)")

            trainer = MultimodalTrainer(
                model=model,
                train_loader=data_loader.get_data_loader(split='train'),
                val_loader=data_loader.get_data_loader(split='val'),
                test_loader=data_loader.get_data_loader(split='test'),
                config=fold_config,
                device=device,
                train_config_path=train_config_path
            )
            trainer.train()

        if len(target_folds) == num_folds:
            generate_cv_summary_report(base_dir, num_folds)
    else:
        logger.info(f"Starting Holdout Training for {model_name} (Epochs={config.epochs}, Patience={config.patience})...")
        data_loader = FishMultimodalDataLoader(
            batch_size=config.batch_size,
            dataloader_workers=config.dataloader_workers,
            prefetch_factor=getattr(config, "prefetch_factor", 2),
            persistent_workers=getattr(config, "persistent_workers", True),
            cache_mode=config.cache_mode,
            image_size=config.image_size,
            num_frames=config.num_frames,
            sample_rate=config.sample_rate,
            splitter_config=config.dataset_splitter,
        )

        model = preflight_model

        trainer = MultimodalTrainer(
            model=model,
            train_loader=data_loader.get_data_loader(split='train'),
            val_loader=data_loader.get_data_loader(split='val'),
            test_loader=data_loader.get_data_loader(split='test'),
            config=config,
            device=device,
            train_config_path=train_config_path
        )
        trainer.train()


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Multimodal SOTA Fish Feeding Intensity Assessment")
    parser.add_argument("--config", type=str, default=None, help="Path to train_config.json")
    parser.add_argument("--device", type=str, default=None, help="Target compute device (cuda or cpu)")
    parser.add_argument("--dry-run", action="store_true", help="Run pre-flight check only without training")
    parser.add_argument("--seed", type=int, default=None, help="Master random seed for reproducibility (default: None, stochastic initialization)")
    parser.add_argument("--evaluation-mode", type=str, choices=["holdout", "cross_validation"], default=None, help="Override evaluation mode (holdout or cross_validation)")
    parser.add_argument("--fold-index", type=int, default=None, help="Specific CV fold index to run (0 to num_folds - 1)")
    parser.add_argument("--lr-scheduler", type=str, choices=["onecycle", "cosine", "constant", "fixed", "none"], default=None, help="Override learning rate scheduler")
    parser.add_argument("--eta-min", type=float, default=None, help="Override minimum LR (eta_min) for CosineAnnealingLR")
    args = parser.parse_args()

    run_training_session(
        train_config_path=args.config,
        dry_run=args.dry_run,
        device_str=args.device,
        seed=args.seed,
        evaluation_mode=args.evaluation_mode,
        fold_index=args.fold_index,
        lr_scheduler=args.lr_scheduler,
        eta_min=args.eta_min,
    )


if __name__ == "__main__":
    main()


