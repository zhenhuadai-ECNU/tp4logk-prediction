import glob
import math
import os
import re

import torch
import torch.nn as nn
from torch.nn.init import xavier_uniform_

import aop.opts as opts
from aop.inputters.inputter import DatasetLazyIter, max_tok_len
from aop.modules import Embeddings
from aop.utils.logging import init_logger, logger
from aop.utils.misc import set_random_seed
from aop.utils.parse import ArgumentParser
from Build_Pytorch_model import DNNRegressor, Modify_architecture, TrainerPlus3

def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps, num_cycles=0.5):
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / max(1, num_warmup_steps)
        progress = float(current_step - num_warmup_steps) / max(1, num_training_steps - num_warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * 2.0 * num_cycles * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

class MultiHeadedAttention(nn.Module):
    def __init__(self, h_n=8, d_m=512, dropout=0.1, max_rlt_pos=0):
        super(MultiHeadedAttention, self).__init__()
        if d_m % h_n:
            raise ValueError("The encoder dimension must be divisible by the number of attention heads.")
        self.d_per_h = d_m // h_n
        self.d_m = d_m
        self.h_n = h_n
        self.linear_keys = nn.Linear(d_m, d_m)
        self.linear_values = nn.Linear(d_m, d_m)
        self.linear_query = nn.Linear(d_m, d_m)
        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)
        self.final_linear = nn.Linear(d_m, d_m)
        self.max_rlt_pos = max_rlt_pos
        if max_rlt_pos > 0:
            self.rlt_pos_emb = nn.Embedding(max_rlt_pos * 2 + 1, self.d_per_h)

    def forward(self, key, value, query, mask=None):
        batch_size = key.size(0)
        def shape(tensor):
            return tensor.view(batch_size, -1, self.h_n, self.d_per_h).transpose(1, 2)
        key = shape(self.linear_keys(key))
        value = shape(self.linear_values(value))
        query = shape(self.linear_query(query)) / math.sqrt(self.d_per_h)
        scores = torch.matmul(query, key.transpose(2, 3)).float()
        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(1), -1e18)
        attention = self.softmax(scores).to(query.dtype)
        context = torch.matmul(self.dropout(attention), value)
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_m)
        return self.final_linear(context)

    def update_dropout(self, dropout):
        self.dropout.p = dropout

class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_m, d_ff, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(d_m, d_ff)
        self.w_2 = nn.Linear(d_ff, d_m)
        self.layer_norm = nn.LayerNorm(d_m, eps=1e-6)
        self.dropout_1 = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        self.dropout_2 = nn.Dropout(dropout)

    def forward(self, x):
        inter = self.dropout_1(self.relu(self.w_1(self.layer_norm(x))))
        return self.dropout_2(self.w_2(inter)) + x

    def update_dropout(self, dropout):
        self.dropout_1.p = dropout
        self.dropout_2.p = dropout

class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_m, h_n, d_ff, dropout, attention_dropout, max_rlt_pos=0):
        super(TransformerEncoderLayer, self).__init__()
        self.self_attn = MultiHeadedAttention(h_n, d_m, attention_dropout, max_rlt_pos)
        self.feed_forward = PositionwiseFeedForward(d_m, d_ff, dropout)
        self.layer_norm = nn.LayerNorm(d_m, eps=1e-6)
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs, mask):
        normalized = self.layer_norm(inputs)
        context = self.self_attn(normalized, normalized, normalized, mask=mask)
        return self.feed_forward(self.dropout(context) + inputs)

    def update_dropout(self, dropout, attention_dropout):
        self.self_attn.update_dropout(attention_dropout)
        self.feed_forward.update_dropout(dropout)
        self.dropout.p = dropout

class EncoderBase(nn.Module):
    @classmethod
    def from_opt(cls, opt, embeddings=None):
        raise NotImplementedError

    def _check_args(self, src, lengths=None):
        if lengths is not None and src.size(1) != lengths.numel():
            raise ValueError("Source batch size and sequence-length count do not match.")

def sequence_mask(lengths, max_len=None):
    max_len = int(max_len or lengths.max().item())
    return torch.arange(max_len, device=lengths.device).type_as(lengths).unsqueeze(0).expand(lengths.numel(), -1).lt(lengths.unsqueeze(1))

class TransformerEncoder(EncoderBase):
    def __init__(self, layer_n, d_m, h_n, d_ff, dropout, attention_dropout, embeddings, max_rlt_pos):
        super(TransformerEncoder, self).__init__()
        self.embeddings = embeddings
        self.transformer = nn.ModuleList([TransformerEncoderLayer(d_m, h_n, d_ff, dropout, attention_dropout, max_rlt_pos) for _ in range(layer_n)])
        self.layer_norm = nn.LayerNorm(d_m, eps=1e-6)

    @classmethod
    def from_opt(cls, opt, embeddings):
        dropout = opt.dropout[0] if isinstance(opt.dropout, list) else opt.dropout
        attention_dropout = opt.attention_dropout[0] if isinstance(opt.attention_dropout, list) else opt.attention_dropout
        return cls(opt.enc_layers, opt.enc_rnn_size, opt.heads, opt.transformer_ff, dropout, attention_dropout, embeddings, opt.max_relative_positions)

    def forward(self, src, lengths=None):
        self._check_args(src, lengths)
        output = self.embeddings(src).transpose(0, 1).contiguous()
        mask = ~sequence_mask(lengths).unsqueeze(1)
        for layer in self.transformer:
            output = layer(output, mask)
        return self.layer_norm(output).transpose(0, 1).contiguous()

    def update_dropout(self, dropout, attention_dropout):
        self.embeddings.update_dropout(dropout)
        for layer in self.transformer:
            layer.update_dropout(dropout, attention_dropout)

class AttnPHOneHead(nn.Module):
    def __init__(self, n_features, d_model):
        super(AttnPHOneHead, self).__init__()
        self.ph_proj = nn.Linear(n_features, d_model)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, ph, x, lengths=None):
        x = x.permute(1, 0, 2)
        query = self.ph_proj(ph).unsqueeze(-1)
        scores = torch.bmm(x, query) / math.sqrt(x.size(-1))
        if lengths is not None:
            scores = scores.masked_fill(~sequence_mask(lengths).unsqueeze(-1), torch.finfo(scores.dtype).min)
        attention = self.softmax(scores)
        return torch.sum(attention * x, dim=1)

class FiLM(nn.Module):
    def __init__(self, n_features, d_model):
        super(FiLM, self).__init__()
        self.gamma_mlp = nn.Sequential(nn.Linear(n_features, d_model), nn.ReLU(), nn.Linear(d_model, d_model))
        self.beta_mlp = nn.Sequential(nn.Linear(n_features, d_model), nn.ReLU(), nn.Linear(d_model, d_model))

    def forward(self, h, condition):
        return (1 + self.gamma_mlp(condition)) * h + self.beta_mlp(condition)

class AOPsModel(nn.Module):
    def __init__(self, encoder, regressor, opt, n_cond_f):
        super(AOPsModel, self).__init__()
        self.encoder = encoder
        self.attn_ph = AttnPHOneHead(n_cond_f, opt.rnn_size) if opt.poolenc_ == "attn" else None
        self.film = FiLM(n_cond_f, opt.rnn_size) if opt.film else None
        self.decoder = regressor
        self.opt = opt

    def forward(self, src, lengths, pH):
        memory_bank = self.encoder(src, lengths)
        if self.opt.poolenc_ == "mean":
            encoder_output = memory_bank.permute(1, 0, 2)
            mask = sequence_mask(lengths).unsqueeze(-1)
            pooled_features = (encoder_output * mask).sum(dim=1) / mask.sum(dim=1)
        elif self.opt.poolenc_ == "attn":
            pooled_features = self.attn_ph(pH, memory_bank, lengths)
        else:
            pooled_features = memory_bank[0]
        if self.opt.film:
            regression_input = self.film(pooled_features, pH)
        elif self.opt.concateph:
            regression_input = torch.cat([pooled_features, pH], dim=1)
        else:
            regression_input = pooled_features
        return self.decoder(regression_input)

def opt_parser(args):
    parser = ArgumentParser(description="Train encoder-DNN log-k model")
    opts.config_opts(parser)
    opts.model_opts(parser)
    opts.train_opts(parser)
    opt = parser.parse_args(args)
    ArgumentParser.validate_train_opts(opt)
    ArgumentParser.update_model_opts(opt)
    ArgumentParser.validate_model_opts(opt)
    return opt

def _tally_parameters(model):
    counts = {"encoder": 0, "attn_ph": 0, "film": 0, "regression": 0, "trainable": 0}
    for name, param in model.named_parameters():
        counts["trainable"] += param.numel() if param.requires_grad else 0
        if "encoder" in name:
            counts["encoder"] += param.numel()
        elif "attn_ph" in name:
            counts["attn_ph"] += param.numel()
        elif "film" in name:
            counts["film"] += param.numel()
        else:
            counts["regression"] += param.numel()
    counts["total"] = sum(counts[key] for key in ("encoder", "attn_ph", "film", "regression"))
    return counts

class TRAINAOP:
    def __init__(self, opt_T, config, n_cond_f):
        self.opt_T = opt_T
        self.config = config
        set_random_seed(opt_T.seed, bool(opt_T.gpu_ranks))
        init_logger(opt_T.log_file, opt_T.log_file_level)
        checkpoint_train = None
        if opt_T.train_from:
            logger.info("Loading pretrained checkpoint from %s", opt_T.train_from)
            checkpoint_train = torch.load(opt_T.train_from, map_location="cpu")
            model_opt = ArgumentParser.ckpt_model_opts(checkpoint_train["opt"])
            ArgumentParser.update_model_opts(model_opt)
            ArgumentParser.validate_model_opts(model_opt)
            if opt_T.train_from_vocab:
                fields_train = torch.load(opt_T.train_from_vocab, map_location="cpu")
            else:
                fields_train = checkpoint_train.get("fields", checkpoint_train.get("vocab"))
                if fields_train is None:
                    raise KeyError("The pretrained checkpoint does not contain vocabulary fields.")
        else:
            model_opt = opt_T
            fields_train = torch.load(opt_T.data + ".vocab.pt", map_location="cpu")
        for side in ("src", "tgt"):
            field_container = fields_train[side]
            try:
                field_iterator = iter(field_container)
            except TypeError:
                field_iterator = [(side, field_container)]
            for _, field in field_iterator:
                if field.use_vocab:
                    logger.info("%s vocabulary size: %d", side, len(field.vocab))
        if not hasattr(model_opt, "attention_dropout"):
            model_opt.attention_dropout = model_opt.dropout
        src_field = fields_train["src"]
        src_pad_idx = src_field.base_field.vocab.stoi[src_field.base_field.pad_token]
        src_num_embs = len(src_field.base_field.vocab)
        dropout = model_opt.dropout[0] if isinstance(model_opt.dropout, list) else model_opt.dropout
        src_emb = Embeddings(
            word_vec_size=model_opt.src_word_vec_size,
            word_vocab_size=src_num_embs,
            word_padding_idx=src_pad_idx,
            position_encoding=model_opt.position_encoding,
            dropout=dropout,
            fix_word_vecs=model_opt.fix_word_vecs_enc,
        )
        encoder = TransformerEncoder.from_opt(model_opt, src_emb)
        if opt_T.gpu_ranks:
            device_id = opt_T.gpu_ranks[0]
            torch.cuda.set_device(device_id)
            device = torch.device("cuda", device_id)
        else:
            device = torch.device("cpu")
        rnn_size = model_opt.enc_rnn_size
        dnn_in_size = rnn_size + n_cond_f if opt_T.numericpH and opt_T.concateph else rnn_size
        regressor = DNNRegressor(dnn_in_size, config.n_hidden_layers, config.hidden_layer_size, dropout)
        model = AOPsModel(encoder, regressor, opt_T, n_cond_f)
        if model_opt.param_init:
            for parameter in model.parameters():
                parameter.data.uniform_(-model_opt.param_init, model_opt.param_init)
        if model_opt.param_init_glorot:
            for parameter in model.parameters():
                if parameter.dim() > 1:
                    xavier_uniform_(parameter)
        model.encoder.embeddings.load_pretrained_vectors(model_opt.pre_word_vecs_enc)
        if checkpoint_train is not None:
            def fix_key(name):
                name = re.sub(r"(.*)\.layer_norm((_\d+)?)\.b_2", r"\1.layer_norm\2.bias", name)
                return re.sub(r"(.*)\.layer_norm((_\d+)?)\.a_2", r"\1.layer_norm\2.weight", name)
            checkpoint_train["model"] = {fix_key(name): value for name, value in checkpoint_train["model"].items()}
            model.load_state_dict(checkpoint_train["model"], strict=False)
        model = Modify_architecture().FreezeModel(model, config).to(device)
        counts = _tally_parameters(model)
        for name in ("encoder", "attn_ph", "film", "regression", "total", "trainable"):
            logger.info("%s parameters: %d", name, counts[name])
        output_dir = os.path.dirname(os.path.abspath(opt_T.save_model))
        os.makedirs(output_dir, exist_ok=True)
        self.fields_train = fields_train
        self.my_model = model
        self.model_opt = model_opt
        self.device = str(device)
        parameter_groups = Modify_architecture().LLRD(model, config.lr)
        self.optimizer = torch.optim.AdamW(parameter_groups, lr=config.lr, betas=(opt_T.adam_beta1, opt_T.adam_beta2), eps=1e-8)
        warmup_steps = int(opt_T.train_steps * 0.02)
        self.cosine_scheduler = get_cosine_schedule_with_warmup(self.optimizer, warmup_steps, opt_T.train_steps)
        self.loss_fun = nn.L1Loss() if config.loss_fun == "L1Loss" else nn.MSELoss()

    def train_val_data(self):
        training_paths = sorted(glob.glob(self.opt_T.data + ".train.[0-9]*.pt"))
        validation_paths = sorted(glob.glob(self.opt_T.data + ".valid.[0-9]*.pt"))
        if not training_paths:
            raise FileNotFoundError("Training data not found for prefix {}".format(self.opt_T.data))
        batch_fn = max_tok_len if self.opt_T.batch_type == "tokens" else None
        batch_multiple = 8 if self.opt_T.model_dtype == "fp16" else 1
        common = {
            "fields": self.fields_train,
            "batch_size_multiple": batch_multiple,
            "device": self.device,
            "pool_factor": self.opt_T.pool_factor,
            "num_batches_multiple": max(self.opt_T.accum_count),
        }
        train_iter = DatasetLazyIter(training_paths, batch_size=self.opt_T.batch_size, batch_size_fn=batch_fn, is_train=True, repeat=not self.opt_T.single_pass, **common)
        valid_iter = DatasetLazyIter(validation_paths, batch_size=self.opt_T.valid_batch_size, batch_size_fn=None, is_train=False, repeat=False, **common) if validation_paths else None
        return train_iter, valid_iter

    def train_model(self):
        train_iter, valid_iter = self.train_val_data()
        trainer = TrainerPlus3(
            self.opt_T,
            self.my_model,
            self.optimizer,
            self.loss_fun,
            scheduler=self.cosine_scheduler,
            logger=logger,
            device=self.device,
            use_amp=bool(self.opt_T.gpu_ranks),
            config=self.config,
            fields=self.fields_train,
            model_opt=self.model_opt,
        )
        trainer.train(train_iter, valid_iter, max_steps=self.opt_T.train_steps)

    def test_data_iter(self, test_path=""):
        paths = [test_path] if test_path else sorted(glob.glob(self.opt_T.data + ".test.[0-9]*.pt"))
        if not paths:
            raise FileNotFoundError("No test dataset shard was found.")
        batch_multiple = 8 if self.opt_T.model_dtype == "fp16" else 1
        return DatasetLazyIter(
            paths,
            fields=self.fields_train,
            batch_size=self.opt_T.valid_batch_size,
            batch_size_fn=None,
            batch_size_multiple=batch_multiple,
            device=self.device,
            is_train=False,
            pool_factor=self.opt_T.pool_factor,
            repeat=False,
            num_batches_multiple=max(self.opt_T.accum_count),
        )

    def test_model(self, test_folder, testdata_path=""):
        test_iter = self.test_data_iter(testdata_path)
        checkpoint = torch.load(test_folder, map_location=self.device)
        self.my_model.load_state_dict(checkpoint["model"], strict=True)
        trainer = TrainerPlus3(
            self.opt_T,
            self.my_model,
            self.optimizer,
            self.loss_fun,
            scheduler=self.cosine_scheduler,
            logger=logger,
            device=self.device,
            use_amp=bool(self.opt_T.gpu_ranks),
            config=self.config,
            fields=self.fields_train,
            model_opt=self.model_opt,
        )
        test_loss, test_rmse, preds, labels, source_tokens = trainer.test(test_iter)
        logger.info("Test RMSE: %.6f", test_rmse)
        return test_rmse, preds, labels, source_tokens, test_loss
