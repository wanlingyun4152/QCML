"""Validation-selected fine-tuning from a required, verified joint17 checkpoint."""
import csv
import random
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from .data import parameter_metrics, train_val, check_prepared_manifest
from .io import (checked, object_hash, read_weights, require, runtime,
                 save_weights, sha256, write_json)
from .model import (FeatureTransformer, batch_check, initialize_target, is_backbone,
                    predict, set_stage, tensor_hash)

DEFAULT_TRAINING = {
    "max_epochs": 3000, "warmup_epochs": 50, "batch_size": 64,
    "interface_lr": 0.001, "backbone_lr": 0.0001, "weight_decay": 0.001,
    "max_grad_norm": 0.1, "scheduler_factor": 0.5, "scheduler_patience": 75,
    "min_lr": 0.000001, "early_stopping_patience": 600,
    "minimum_epochs": 1000, "log_every": 25,
    "objective": "mean_squared_error_over_all_target_amplitudes",
    "checkpoint_selection": "minimum_validation_parameter_MSE_after_warmup",
}


def seed_all(seed, threads):
    require(1 <= threads <= 64, "Threads must be 1..64")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def epoch_order(n, seed, epoch):
    return np.random.RandomState((int(seed) + 104729 * int(epoch) + 173) % 2**32).permutation(n)


def fit_arrays(data, source_state, architecture, seed, cfg, out):
    """The same kernel is exercised with small fixtures in tests/test_original_inputs.py."""
    out = Path(out)
    require(cfg["max_epochs"] > cfg["warmup_epochs"] >= 0, "Fine-tuning must include unfrozen epochs")
    model, initialization = initialize_target(source_state, architecture,
        data["train"]["y"].shape[1], data["train"]["y"], seed,
        input_dim=data["train"]["x"].shape[1])
    write_json(out / "initialization.json", initialization)
    backbone = [p for name, p in model.named_parameters() if is_backbone(name)]
    interface = [p for name, p in model.named_parameters() if not is_backbone(name)]
    optimizer = torch.optim.AdamW([
        {"params": backbone, "lr": cfg["backbone_lr"], "role": "pretrained_backbone"},
        {"params": interface, "lr": cfg["interface_lr"], "role": "target_interface"},
    ], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min",
        factor=cfg["scheduler_factor"], patience=cfg["scheduler_patience"], min_lr=cfg["min_lr"])
    x = torch.as_tensor(data["train"]["x"], dtype=torch.float32)
    y = torch.as_tensor(data["train"]["y"], dtype=torch.float32)
    initial_val = parameter_metrics(predict(model, data["val"]["x"]), data["val"]["y"])
    write_json(out / "initial_validation.json", {**initial_val, "selected_as_checkpoint": False,
               "description": "new interface plus pretrained backbone, before adaptation"})
    best, best_epoch, best_sha = float("inf"), None, None
    history_keys = ["epoch", "stage", "train_objective_with_dropout", "train_eval_MSE",
        "validation_MSE", "train_eval_RMSE", "validation_RMSE", "lr_backbone", "lr_interface",
        "selected", "seconds"]
    t0 = time.perf_counter()
    with (out / "history.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=history_keys, delimiter="\t")
        writer.writeheader()
        for epoch in range(1, int(cfg["max_epochs"]) + 1):
            warmup = epoch <= cfg["warmup_epochs"]
            set_stage(model, warmup)
            order = epoch_order(len(x), seed, epoch)
            total = 0.0
            for start in range(0, len(order), cfg["batch_size"]):
                idx = torch.as_tensor(order[start:start + cfg["batch_size"]], dtype=torch.long)
                optimizer.zero_grad(set_to_none=True)
                prediction = model(x[idx])
                loss = torch.mean((prediction - y[idx])**2)
                require(torch.isfinite(loss).item(), "Nonfinite fine-tuning loss")
                loss.backward()
                active = [p for p in model.parameters() if p.requires_grad]
                require(all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in active),
                        "Missing/nonfinite fine-tuning gradient")
                torch.nn.utils.clip_grad_norm_(active, cfg["max_grad_norm"], error_if_nonfinite=True)
                optimizer.step()
                total += float(loss.detach()) * len(idx)
            mt = parameter_metrics(predict(model, data["train"]["x"]), data["train"]["y"])
            mv = parameter_metrics(predict(model, data["val"]["x"]), data["val"]["y"])
            selected = False
            if not warmup:
                scheduler.step(mv["parameter_MSE"])
                if mv["parameter_MSE"] < best:
                    best, best_epoch = mv["parameter_MSE"], epoch
                    best_sha = save_weights(out / "best.pt", model)
                    selected = True
                    write_json(out / "best_meta.json", {"epoch": epoch,
                        "selection_split": "val", "selection_metric": "parameter_MSE",
                        "value": best, "weights_sha256": best_sha,
                        "after_unfreezing": True, "test_labels_opened": False})
            row = {"epoch": epoch, "stage": "interface_warmup" if warmup else "all_layers_finetune",
                   "train_objective_with_dropout": total / len(x),
                   "train_eval_MSE": mt["parameter_MSE"], "validation_MSE": mv["parameter_MSE"],
                   "train_eval_RMSE": mt["parameter_RMSE"], "validation_RMSE": mv["parameter_RMSE"],
                   "lr_backbone": optimizer.param_groups[0]["lr"],
                   "lr_interface": optimizer.param_groups[1]["lr"], "selected": selected,
                   "seconds": time.perf_counter() - t0}
            writer.writerow(row)
            stream.flush()
            if epoch == 1 or epoch % cfg["log_every"] == 0:
                print("epoch=%d stage=%s train_MSE=%.9g val_MSE=%.9g best_epoch=%s" %
                      (epoch, row["stage"], mt["parameter_MSE"], mv["parameter_MSE"], best_epoch), flush=True)
            if (best_epoch is not None and epoch >= cfg["minimum_epochs"] and
                    epoch - best_epoch >= cfg["early_stopping_patience"]):
                break
    require(best_epoch is not None and best_sha is not None, "No unfrozen checkpoint was selected")
    elapsed = time.perf_counter() - t0
    save_weights(out / "last.pt", model)
    checked(out / "best.pt", best_sha)
    selected_model = FeatureTransformer(data["train"]["x"].shape[1], data["train"]["y"].shape[1], **architecture)
    selected_model.load_state_dict(read_weights(out / "best.pt"), strict=True)
    validation = parameter_metrics(predict(selected_model, data["val"]["x"]), data["val"]["y"])
    require(np.isclose(validation["parameter_MSE"], best, rtol=1e-6, atol=1e-12),
            "Reloaded checkpoint does not reproduce selected validation loss")
    names = initialization["copied_tensor_names"]
    final_hash = tensor_hash(selected_model.state_dict(), names)
    require(final_hash != initialization["source_backbone_tensor_sha256"],
            "Selected backbone did not change: cannot report this as all-layer fine-tuning")
    difference = sum(float(torch.sum((selected_model.state_dict()[k].double() -
                                     source_state[k].double())**2)) for k in names)
    return {"best_epoch": best_epoch, "epochs_completed": epoch, "best_weights_sha256": best_sha,
            "training_seconds_including_validation": elapsed, "validation": validation,
            "train_at_selected_checkpoint": parameter_metrics(predict(selected_model, data["train"]["x"]), data["train"]["y"]),
            "source_backbone_initial_sha256": initialization["source_backbone_tensor_sha256"],
            "selected_backbone_sha256": final_hash, "backbone_change_L2": float(np.sqrt(difference)),
            "backbone_was_updated": True, "checkpoint_reload_passed": True,
            "batch_invariance": batch_check(selected_model, data["val"]["x"]),
            "test_labels_opened": False, "all_zero_amplitudes_retained": True}


def train_one(plan, entry, folder, threads):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    status = {"status": "TRAINING", "task": entry["task"], "seed": entry["seed"],
              "source_checkpoint": entry["source"]["checkpoint"],
              "source_checkpoint_sha256": entry["source"]["weights_sha256"],
              "source_role": "17_task_joint_pretraining", "test_labels_opened": False}
    write_json(folder / "status.json", status)
    try:
        seed_all(900000 + entry["seed"], threads)
        checked(entry["source"]["checkpoint"], entry["source"]["weights_sha256"])
        data = train_val(entry["task"], plan["datasets"][entry["task"]])
        check_prepared_manifest(plan, entry["task"])
        write_json(folder / "config.json", {"task": entry["task"], "seed": entry["seed"],
            "training": plan["training"], "architecture": plan["architecture"],
            "source": entry["source"], "plan_sha256": plan["plan_sha256"],
            "dataset_identity": plan["dataset_identity"][entry["task"]],
            "data_sha256": {s: a["array_sha256"] for s, a in data.items()},
            "dataset_counts": {s: len(a["index"]) for s, a in data.items()},
            "source_input_dim": 14, "target_input_dim": data["train"]["x"].shape[1],
            "target_output_dim": data["train"]["y"].shape[1]})
        write_json(folder / "environment.json", runtime())
        result = fit_arrays(data, read_weights(entry["source"]["checkpoint"]), plan["architecture"],
                            entry["seed"], plan["training"], folder)
        write_json(folder / "training_result.json", result)
        # Verify read-only use and keep the test split locked throughout fitting.
        train_val(entry["task"], plan["datasets"][entry["task"]])
        check_prepared_manifest(plan, entry["task"])
        checked(entry["source"]["checkpoint"], entry["source"]["weights_sha256"])
        status.update(result)
        status["status"] = "TRAINED_VALIDATION_SELECTED"
        return status
    except BaseException as exc:
        status.update(status="TRAIN_FAILED", error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        write_json(folder / "status.json", status)
