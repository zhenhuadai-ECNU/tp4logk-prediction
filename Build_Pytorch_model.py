import math
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler

class Modify_architecture:
    def __init__(self, model=None):
        self.initializer_range = 0.088

    def LLRD(self, model, init_lr):
        groups = []
        named_parameters = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
        no_decay = ("bias", "layer_norm.bias", "layer_norm.weight")
        lr = init_lr
        for layer in range(11, -1, -1):
            prefix = "encoder.transformer.{}.".format(layer)
            params_no_decay = [param for name, param in named_parameters if prefix in name and any(key in name for key in no_decay)]
            params_decay = [param for name, param in named_parameters if prefix in name and not any(key in name for key in no_decay)]
            if params_no_decay:
                groups.append({"params": params_no_decay, "lr": lr, "weight_decay": 0.0})
            if params_decay:
                groups.append({"params": params_decay, "lr": lr, "weight_decay": 0.01})
                lr *= 0.9
        for decay in (False, True):
            params = [param for name, param in named_parameters if "embeddings" in name and any(key in name for key in no_decay) == (not decay)]
            if params:
                groups.append({"params": params, "lr": lr, "weight_decay": 0.01 if decay else 0.0})
        for module_name in ("attn_ph", "film"):
            params = [param for name, param in named_parameters if module_name in name]
            if params:
                groups.append({"params": params, "lr": init_lr, "weight_decay": 0.01})
        params = [param for name, param in named_parameters if "fc" in name]
        if params:
            groups.append({"params": params, "lr": init_lr, "weight_decay": 0.0})
        return groups

    def FreezeModel(self, model, config):
        if config.n_frozen_layers != -1:
            for layer in model.encoder.transformer[:config.n_frozen_layers]:
                for param in layer.parameters():
                    param.requires_grad = False
        if config.freeze_embedding:
            for param in model.encoder.embeddings.parameters():
                param.requires_grad = False
        return model

class DNNNet(nn.Module):
    def __init__(self, in_size, n_hidden_layers, layer_sizes, dropout):
        super(DNNNet, self).__init__()
        if n_hidden_layers not in (1, 2, 3, 4) or len(layer_sizes) != n_hidden_layers:
            raise ValueError("n_hidden_layers must be between 1 and 4 and match layer_sizes.")
        self.n_hidden_layers = n_hidden_layers
        self.dropout = nn.Dropout(dropout)
        self.active = nn.ReLU()
        self.fc1 = nn.Linear(in_size, layer_sizes[0])
        if n_hidden_layers == 1:
            self.fc2 = nn.Linear(layer_sizes[0], 1)
        elif n_hidden_layers == 2:
            self.fc2 = nn.Linear(layer_sizes[0], layer_sizes[1])
            self.fc3 = nn.Linear(layer_sizes[1], 1)
        elif n_hidden_layers == 3:
            self.fc2 = nn.Linear(layer_sizes[0], layer_sizes[1])
            self.fc3 = nn.Linear(layer_sizes[1], layer_sizes[2])
            self.fc4 = nn.Linear(layer_sizes[2], 1)
        else:
            self.fc2 = nn.Linear(layer_sizes[0], layer_sizes[1])
            self.fc3 = nn.Linear(layer_sizes[1], layer_sizes[2])
            self.fc4 = nn.Linear(layer_sizes[2], layer_sizes[3])
            self.fc5 = nn.Linear(layer_sizes[3], 1)

    def forward(self, inputs):
        x = self.active(self.fc1(inputs))
        mean = self.fc2(self.dropout(x))
        if self.n_hidden_layers >= 2:
            x = self.dropout(self.active(x))
            mean = self.fc3(x)
        if self.n_hidden_layers >= 3:
            x = self.dropout(self.active(x))
            mean = self.fc4(x)
        if self.n_hidden_layers >= 4:
            x = self.dropout(self.active(x))
            mean = self.fc5(x)
        return {"mean": mean}

class DNNRegressor(nn.Module):
    def __init__(self, in_size, n_hidden_layers, layer_sizes, dropout):
        super(DNNRegressor, self).__init__()
        self.model = DNNNet(in_size, n_hidden_layers, layer_sizes, dropout)

    def forward(self, x):
        return self.model(x)

class MetricTracker:
    def __init__(self):
        self.reset()

    def update(self, preds, labels, loss=None):
        diff = preds.float() - labels.float()
        self.sum_sq += (diff ** 2).sum().item()
        self.count += labels.numel()
        if loss is not None:
            self.loss_sum += loss.item()
            self.loss_count += 1

    def compute_rmse(self):
        return math.sqrt(self.sum_sq / max(self.count, 1))

    def compute_loss(self):
        return self.loss_sum / max(self.loss_count, 1)

    def reset(self):
        self.sum_sq = 0.0
        self.count = 0
        self.loss_sum = 0.0
        self.loss_count = 0

class TrainerPlus3:
    def __init__(self, opt, model, optimizer, loss_fun, scheduler=None, logger=None, device="cuda", use_amp=True, config=None, max_grad_norm=1.0, fields=None, model_opt=None):
        self.config = config
        self.opt = opt
        self.device = device
        self.model = model.to(device)
        self.optimizer = optimizer
        self.loss_fun = loss_fun
        self.scheduler = scheduler
        self.save_dir = opt.save_model
        self.logger = logger
        self.accum_steps = opt.accum_count[0]
        self.use_amp = use_amp
        self.max_grad_norm = max_grad_norm
        self.fields = fields
        self.model_opt = model_opt
        self.scaler = GradScaler(enabled=use_amp)
        self.log_interval = opt.report_every
        self.validate_every = opt.valid_steps
        self.save_every = opt.save_checkpoint_steps
        self.patience = opt.early_stopping
        self.train_loss = 0.0
        self.val_loss = 0.0
        self.train_rmse = 0.0
        self.val_rmse = 0.0
        self.save_abspath = os.path.abspath(self.save_dir)
        self.save_dirname = os.path.dirname(self.save_abspath)
        self.best_val_rmse = float("inf")
        self.bestmodel = None
        self.early_stop_counter = 0
        self.had_saved = []
        self.global_step = 0
        if config.resume:
            self._load_latest_checkpoint()

    def _save_checkpoint(self, step, is_best=False):
        model = self.model.module if hasattr(self.model, "module") else self.model
        checkpoint = {
            "model": model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict() if self.scheduler else None,
            "global_step": step,
            "opt": self.model_opt,
            "vocab": self.fields,
        }
        suffix = "checkpoint_step-best_{}".format(step) if is_best else "checkpoint_step_{}".format(step)
        path = self.save_dir + suffix + ".pt"
        torch.save(checkpoint, path)
        if self.logger:
            self.logger.info("Saved checkpoint: %s", path)

    def _load_latest_checkpoint(self):
        if not os.path.isdir(self.save_dirname):
            return
        prefix = os.path.basename(self.save_dir) + "checkpoint_step_"
        checkpoints = [name for name in os.listdir(self.save_dirname) if name.startswith(prefix)]
        if not checkpoints:
            return
        latest = max(checkpoints, key=lambda name: int(name[len(prefix):-3]))
        path = os.path.join(self.save_dirname, latest)
        try:
            checkpoint = torch.load(path, map_location=self.device)
            self.model.load_state_dict(checkpoint["model"])
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            if self.scheduler and checkpoint.get("scheduler"):
                self.scheduler.load_state_dict(checkpoint["scheduler"])
            self.global_step = checkpoint["global_step"]
            if self.logger:
                self.logger.info("Resumed from checkpoint: %s", path)
        except Exception as exc:
            if self.logger:
                self.logger.warning("Could not resume from checkpoint %s: %s", path, exc)

    def evaluate(self, val_loader):
        self.model.eval()
        metric = MetricTracker()
        with torch.no_grad():
            for batch in val_loader:
                src = (batch.src[0].to(self.device), batch.src[1].to(self.device))
                labels = batch.tgt.to(self.device)
                pH = batch.pH.to(self.device) if self.opt.numericpH else None
                with autocast(enabled=self.use_amp):
                    output = self.model(src[0], src[1], pH)
                    preds = output["mean"]
                    loss = self.loss_fun(preds, labels) / self.accum_steps
                metric.update(preds, labels, loss)
        return metric.compute_loss(), metric.compute_rmse()

    def train(self, train_loader, val_loader, max_steps=10000):
        if val_loader is None:
            raise ValueError("A validation dataset is required for checkpoint selection.")
        self.log_file_path = os.path.join(self.save_dirname, "log.csv")
        if not os.path.exists(self.log_file_path) or not self.config.resume:
            pd.DataFrame(columns=["step", "train_loss", "val_loss", "train_rmse", "val_rmse"]).to_csv(self.log_file_path, index=False)
        self.model.train()
        train_iter = iter(train_loader)
        metric = MetricTracker()
        while self.global_step < max_steps:
            self.optimizer.zero_grad()
            for _ in range(self.accum_steps):
                try:
                    batch = next(train_iter)
                except StopIteration:
                    train_iter = iter(train_loader)
                    batch = next(train_iter)
                src = (batch.src[0].to(self.device), batch.src[1].to(self.device))
                labels = batch.tgt.to(self.device)
                pH = batch.pH.to(self.device) if self.opt.numericpH else None
                with autocast(enabled=self.use_amp):
                    output = self.model(src[0], src[1], pH)
                    preds = output["mean"]
                    loss = self.loss_fun(preds, labels) / self.accum_steps
                metric.update(preds, labels, loss * self.accum_steps)
                self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            previous_scale = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            if self.scheduler and self.scaler.get_scale() == previous_scale:
                self.scheduler.step()
            self.global_step += 1
            if self.global_step % self.log_interval == 0:
                self.train_loss = metric.compute_loss()
                self.train_rmse = metric.compute_rmse()
                metric.reset()
                learning_rates = " | ".join("group{}:{:.2e}".format(index, group["lr"]) for index, group in enumerate(self.optimizer.param_groups))
                self.report_msg("[Step {}] Train Loss: {:.6f} | Train RMSE: {:.6f} | lr: {}".format(self.global_step, self.train_loss, self.train_rmse, learning_rates))
            if self.global_step % self.validate_every == 0:
                val_loss, val_rmse = self.evaluate(val_loader)
                self.model.train()
                self.val_loss = val_loss
                self.val_rmse = val_rmse
                self.report_msg("[Step {}] Val Loss: {:.6f} | Val RMSE: {:.6f}".format(self.global_step, val_loss, val_rmse))
                pd.DataFrame({"step": [self.global_step], "train_loss": [self.train_loss], "val_loss": [val_loss], "train_rmse": [self.train_rmse], "val_rmse": [val_rmse]}).to_csv(self.log_file_path, mode="a", header=False, index=False)
                if val_rmse < self.best_val_rmse:
                    self.best_val_rmse = val_rmse
                    self.bestmodel = self.global_step
                    self.early_stop_counter = 0
                    if self.global_step not in self.had_saved:
                        self._save_checkpoint(self.global_step, is_best=True)
                        self.had_saved.append(self.global_step)
                else:
                    self.early_stop_counter += 1
                    self.report_msg("Early stopping counter: {}".format(self.early_stop_counter))
                    if self.patience and self.early_stop_counter >= self.patience:
                        self.report_msg("Early stopping triggered at step {}. Best validation RMSE: {:.6f} at step {}".format(self.global_step, self.best_val_rmse, self.bestmodel))
                        if self.global_step not in self.had_saved:
                            self._save_checkpoint(self.global_step)
                            self.had_saved.append(self.global_step)
                        return
            if self.save_every and self.global_step % self.save_every == 0 and self.global_step not in self.had_saved:
                self._save_checkpoint(self.global_step)
                self.had_saved.append(self.global_step)
        if self.global_step not in self.had_saved:
            self._save_checkpoint(self.global_step)
            self.had_saved.append(self.global_step)
        self.report_msg("Training finished. Best validation RMSE: {:.6f} at step {}".format(self.best_val_rmse, self.bestmodel))

    def test(self, test_loader):
        self.model.eval()
        metric = MetricTracker()
        total_preds = []
        total_labels = []
        total_test_batch_src = []
        with torch.no_grad():
            for batch in test_loader:
                src = (batch.src[0].to(self.device), batch.src[1].to(self.device))
                labels = batch.tgt.to(self.device)
                pH = batch.pH.to(self.device) if self.opt.numericpH else None
                with autocast(enabled=self.use_amp):
                    output = self.model(src[0], src[1], pH)
                    preds = output["mean"]
                    loss = self.loss_fun(preds, labels) / self.accum_steps
                metric.update(preds, labels, loss)
                total_preds.append(preds.detach().cpu())
                total_labels.append(labels.detach().cpu())
                total_test_batch_src.extend([item[0] for item in batch.test_batch_src])
        return metric.compute_loss(), metric.compute_rmse(), torch.cat(total_preds).numpy(), torch.cat(total_labels).numpy(), total_test_batch_src

    def predict_and_save(self, test_loader, save_path):
        _, _, predictions, _, _ = self.test(test_loader)
        np.save(save_path, predictions)
        print("Predictions saved to {}".format(save_path))

    def report_msg(self, msg):
        if self.logger:
            self.logger.info(msg)
        else:
            print(msg)
