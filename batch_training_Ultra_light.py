import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from openpyxl import load_workbook

from preprocess_ultralight import parser_opt, preprocess
from training_light import opt_parser, TRAINAOP

def base_opt(gpu_ranks=(0,)):
    args = [
        "-data", "",
        "-train_from", "",
        "-save_model", "",
        "-seed", "42",
        "-train_steps", "50000",
        "-param_init", "0",
        "-param_init_glorot",
        "-batch_size", "7000",
        "-batch_type", "tokens",
        "-accum_count", "4",
        "-adam_beta1", "0.9",
        "-adam_beta2", "0.998",
        "-layers", "12",
        "-rnn_size", "216",
        "-word_vec_size", "216",
        "-dropout", "0.2",
        "-position_encoding",
        "-heads", "8",
        "-transformer_ff", "2048",
        "-valid_steps", "20",
        "-early_stopping", "10",
        "-save_checkpoint_steps", "20",
        "-report_every", "20",
        "-poolenc_", "mean",
        "-numericpH",
        "-film",
    ]
    if gpu_ranks:
        args.extend(["-gpu_ranks"] + [str(rank) for rank in gpu_ranks])
    return opt_parser(args)

def build_config():
    return SimpleNamespace(
        n_hidden_layers=1,
        hidden_layer_size=[300],
        lr=2e-4,
        n_frozen_layers=6,
        freeze_embedding=False,
        loss_fun="MSELoss",
        resume=False,
    )

def r2_score_np(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - ss_res / ss_tot if ss_tot else np.nan

def calc_metrics(group):
    error = group["error"].values
    label = group["label"].values
    denominator = np.sum((label - np.mean(label)) ** 2)
    return pd.Series({
        "RMSE": np.sqrt(np.mean(error ** 2)),
        "R2": 1 - np.sum(error ** 2) / denominator if denominator else np.nan,
        "mean_abs_error": np.mean(np.abs(error)),
        "abs_error_max": np.max(np.abs(error)),
        "n_samples": len(group),
    })

def save_results(opt, model, checkpoint_list, test_data, checkpoint_step=""):
    test_rmse, preds, labels, source_tokens, test_loss = model.test_model(
        checkpoint_list[0], testdata_path=test_data
    )
    if not checkpoint_step:
        checkpoint_step = os.path.basename(checkpoint_list[0]).replace(".pt", "").replace(os.path.basename(opt.save_model) + "checkpoint_step", "")
    error = labels - preds
    results = pd.DataFrame({
        "sample_id": np.arange(len(source_tokens)),
        "src": ["".join(item) if isinstance(item, list) else item for item in source_tokens],
        "tokens": [" ".join(item) if isinstance(item, list) else item for item in source_tokens],
        "label": labels.reshape(-1),
        "prediction": preds.reshape(-1),
        "error": error.reshape(-1),
    })
    results["ros"] = results["src"].apply(lambda value: value.split(">")[0].split(".")[-1])
    results.loc[0, ["rmse", "r2", "abs_max", "loss"]] = [test_rmse, r2_score_np(labels, preds), float(np.max(np.abs(error))), test_loss]
    output_dir = os.path.dirname(opt.save_model)
    subset = "test" if not test_data else os.path.basename(test_data).split(".")[1]
    results_path = os.path.join(output_dir, "{}_{}.xlsx".format(subset, checkpoint_step))
    results.to_excel(results_path, index=False)
    ros_metrics = results.groupby("ros").apply(calc_metrics).reset_index()
    overall = calc_metrics(results).to_frame().T
    overall.insert(0, "ros", "Overall")
    ros_metrics = pd.concat([ros_metrics, overall], ignore_index=True)
    workbook = load_workbook(results_path)
    if "ros_metrics" in workbook.sheetnames:
        del workbook["ros_metrics"]
    workbook.save(results_path)
    with pd.ExcelWriter(results_path, engine="openpyxl", mode="a") as writer:
        ros_metrics.to_excel(writer, sheet_name="ros_metrics", index=False)
    print("Test RMSE: {:.6f}".format(test_rmse))
    print(ros_metrics)


def txt2pt(path, overwrite=False):
    data_dir = Path(path)
    args = [
        "-train_src", str(data_dir / "src-train.txt"),
        "-train_tgt", str(data_dir / "tgt-train.txt"),
        "-valid_src", str(data_dir / "src-val.txt"),
        "-valid_tgt", str(data_dir / "tgt-val.txt"),
        "-test_src", str(data_dir / "src-test.txt"),
        "-test_tgt", str(data_dir / "tgt-test.txt"),
        "-save_data", str(data_dir / "aop"),
        "-src_seq_length", "3000",
        "-tgt_seq_length", "3000",
        "-src_vocab_size", "3000",
        "-tgt_vocab_size", "300000",
        "-share_vocab",
    ]
    if overwrite:
        args.append("-overwrite")
    preprocess(parser_opt(args))

def train(opt, config, train=True):
    if not opt.data or not opt.save_model:
        raise ValueError("Set both data and save_model before training.")
    os.makedirs(os.path.dirname(os.path.abspath(opt.save_model)), exist_ok=True)
    test_path = opt.data + ".test.0.pt"
    if not os.path.isfile(test_path):
        raise FileNotFoundError("Preprocessed test shard not found: {}".format(test_path))
    dataset = torch.load(test_path, map_location="cpu")
    if not dataset.examples:
        raise ValueError("The preprocessed test dataset is empty.")
    target = dataset.examples[0].tgt
    target_tokens = target[0] if target and isinstance(target[0], (list, tuple)) else target
    n_conditions = len(target_tokens) - 1
    if opt.numericpH and n_conditions < 1:
        raise ValueError("numericpH=True requires at least one numeric condition after log-k.")
    if not opt.numericpH and (opt.poolenc_ == "attn" or opt.film or opt.concateph):
        raise ValueError("pH attention, FiLM, and condition concatenation require numericpH=True.")
    if opt.concateph and n_conditions != 1:
        raise ValueError("Condition concatenation currently expects one numeric condition (pH).")
    if opt.film and opt.concateph:
        raise ValueError("Select either FiLM conditioning or condition concatenation.")
    model = TRAINAOP(opt, config, n_conditions)
    if train:
        model.train_model()
    return model

def test(opt, model, test_data="", dropmodels=True):
    checkpoint_dir = os.path.dirname(os.path.abspath(opt.save_model))
    checkpoints = sorted(
        os.path.join(checkpoint_dir, name)
        for name in os.listdir(checkpoint_dir)
        if name.startswith(os.path.basename(opt.save_model) + "checkpoint") and name.endswith(".pt")
    )
    if not checkpoints:
        raise FileNotFoundError("No DNN checkpoints found in {}".format(checkpoint_dir))
    log_path = os.path.join(checkpoint_dir, "log.csv")
    if not os.path.isfile(log_path):
        raise FileNotFoundError("Validation log not found: {}".format(log_path))
    log_info = pd.read_csv(log_path)
    if "val_rmse" not in log_info or log_info["val_rmse"].dropna().empty:
        raise ValueError("The validation log contains no valid val_rmse values.")
    best_row = log_info.loc[log_info["val_rmse"].idxmin()]
    best_step = int(best_row["step"])
    expected_checkpoint = os.path.basename(opt.save_model) + "checkpoint_step-best_{}.pt".format(best_step)
    best_checkpoint = [path for path in checkpoints if os.path.basename(path) == expected_checkpoint]
    if len(best_checkpoint) != 1:
        raise RuntimeError("Validation-selected checkpoint not found: {}".format(expected_checkpoint))
    print("Best validation RMSE at step {}: {:.6f}".format(best_step, float(best_row["val_rmse"])))
    save_results(opt, model, best_checkpoint, test_data, checkpoint_step=best_step)
    if dropmodels:
        for checkpoint in checkpoints:
            if checkpoint != best_checkpoint[0] and os.path.isfile(checkpoint):
                os.remove(checkpoint)
    return {"best_validation_checkpoint": best_checkpoint}
