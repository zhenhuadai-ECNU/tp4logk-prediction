import os

import configargparse as cfargparse

from aop import opts

class ArgumentParser(cfargparse.ArgumentParser):
    def __init__(self, config_file_parser_class=cfargparse.YAMLConfigFileParser, formatter_class=cfargparse.ArgumentDefaultsHelpFormatter, **kwargs):
        super(ArgumentParser, self).__init__(config_file_parser_class=config_file_parser_class, formatter_class=formatter_class, **kwargs)

    @classmethod
    def defaults(cls, *callbacks):
        parser = cls()
        for callback in callbacks:
            callback(parser)
        return parser.parse_known_args([])[0]

    @classmethod
    def update_model_opts(cls, model_opt):
        if model_opt.word_vec_size > 0:
            model_opt.src_word_vec_size = model_opt.word_vec_size
        if model_opt.layers > 0:
            model_opt.enc_layers = model_opt.layers
        if model_opt.rnn_size > 0:
            model_opt.enc_rnn_size = model_opt.rnn_size
        elif model_opt.rnn_size <= 0:
            model_opt.rnn_size = model_opt.enc_rnn_size

    @classmethod
    def validate_model_opts(cls, model_opt):
        if model_opt.enc_rnn_size <= 0 or model_opt.heads < 1 or model_opt.enc_rnn_size % model_opt.heads:
            raise ValueError("Encoder dimension must be positive and divisible by the number of attention heads.")

    @classmethod
    def ckpt_model_opts(cls, checkpoint_opt):
        model_opt = cls.defaults(opts.model_opts)
        model_opt.__dict__.update(checkpoint_opt.__dict__)
        return model_opt

    @classmethod
    def validate_train_opts(cls, opt):
        if len(opt.gpu_ranks) > 1:
            raise ValueError("This package supports single-GPU or CPU training only.")
        if not opt.accum_count or any(value < 1 for value in opt.accum_count):
            raise ValueError("accum_count must contain positive integers.")
        if len(opt.dropout) != len(opt.attention_dropout):
            raise ValueError("dropout and attention_dropout must have matching schedules.")
        if min(opt.train_steps, opt.valid_steps, opt.report_every) < 1:
            raise ValueError("Training, validation, and reporting intervals must be positive.")
        if opt.early_stopping < 0:
            raise ValueError("early_stopping cannot be negative.")

    @classmethod
    def validate_preprocess_args(cls, opt):
        paths = (opt.train_src, opt.train_tgt, opt.valid_src, opt.valid_tgt, opt.test_src, opt.test_tgt)
        for path in paths:
            if not os.path.isfile(path):
                raise FileNotFoundError("Input file not found: {}".format(path))
        for path in (opt.src_vocab, opt.tgt_vocab):
            if path and not os.path.isfile(path):
                raise FileNotFoundError("Vocabulary file not found: {}".format(path))
        if opt.shard_size < 1:
            raise ValueError("shard_size must be a positive integer.")
