import configargparse

def config_opts(parser):
    parser.add("-config", "--config", required=False, is_config_file_arg=True)
    parser.add("-save_config", "--save_config", required=False, is_write_out_config_file_arg=True)

def model_opts(parser):
    group = parser.add_argument_group("Encoder and embeddings")
    group.add("--src_word_vec_size", "-src_word_vec_size", type=int, default=500)
    group.add("--word_vec_size", "-word_vec_size", type=int, default=-1)
    group.add("--layers", "-layers", type=int, default=-1)
    group.add("--enc_layers", "-enc_layers", type=int, default=2)
    group.add("--rnn_size", "-rnn_size", type=int, default=-1)
    group.add("--enc_rnn_size", "-enc_rnn_size", type=int, default=500)
    group.add("--heads", "-heads", type=int, default=8)
    group.add("--transformer_ff", "-transformer_ff", type=int, default=2048)
    group.add("--max_relative_positions", "-max_relative_positions", type=int, default=0)
    group.add("--position_encoding", "-position_encoding", action="store_true")
    group.add("--dropout", "-dropout", type=float, nargs="+", default=[0.3])
    group.add("--attention_dropout", "-attention_dropout", type=float, nargs="+", default=[0.1])
    group.add("--model_dtype", "-model_dtype", choices=["fp32", "fp16"], default="fp32")
    group.add("--pre_word_vecs_enc", "-pre_word_vecs_enc", default="")
    group.add("--fix_word_vecs_enc", "-fix_word_vecs_enc", action="store_true")
    group.add("--param_init", "-param_init", type=float, default=0.1)
    group.add("--param_init_glorot", "-param_init_glorot", action="store_true")
    group.add("--train_from_vocab", "-train_from_vocab", default="")
    group.add("--numericpH", "-numericpH", action="store_true")
    group.add("--poolenc_", "-poolenc_", choices=["mean", "attn", "cls"], default="attn")
    group.add("--concateph", "-concateph", action="store_true")
    group.add("--film", "-film", action="store_true")

def preprocess_opts(parser):
    group = parser.add_argument_group("Input files")
    group.add("--train_src", "-train_src", required=True)
    group.add("--train_tgt", "-train_tgt", required=True)
    group.add("--valid_src", "-valid_src", required=True)
    group.add("--valid_tgt", "-valid_tgt", required=True)
    group.add("--test_src", "-test_src", required=True)
    group.add("--test_tgt", "-test_tgt", required=True)
    group.add("--save_data", "-save_data", required=True)
    group.add("--shard_size", "-shard_size", type=int, default=1000000)
    group.add("--overwrite", "-overwrite", action="store_true")

    group = parser.add_argument_group("Vocabulary")
    group.add("--src_vocab", "-src_vocab", default="")
    group.add("--tgt_vocab", "-tgt_vocab", default="")
    group.add("--src_vocab_size", "-src_vocab_size", type=int, default=50000)
    group.add("--tgt_vocab_size", "-tgt_vocab_size", type=int, default=50000)
    group.add("--src_words_min_frequency", "-src_words_min_frequency", type=int, default=0)
    group.add("--tgt_words_min_frequency", "-tgt_words_min_frequency", type=int, default=0)
    group.add("--share_vocab", "-share_vocab", action="store_true")

    group = parser.add_argument_group("Sequence lengths")
    group.add("--src_seq_length", "-src_seq_length", type=int, default=3000)
    group.add("--src_seq_length_trunc", "-src_seq_length_trunc", type=int, default=None)
    group.add("--tgt_seq_length", "-tgt_seq_length", type=int, default=3000)
    group.add("--tgt_seq_length_trunc", "-tgt_seq_length_trunc", type=int, default=None)
    group.add("--filter_valid", "-filter_valid", action="store_true")

    group = parser.add_argument_group("Logging")
    group.add("--log_file", "-log_file", default="")
    group.add("--log_file_level", "-log_file_level", action=StoreLoggingLevelAction, choices=StoreLoggingLevelAction.CHOICES, default=0)

def train_opts(parser):
    group = parser.add_argument_group("Training")
    group.add("--data", "-data", required=True)
    group.add("--save_model", "-save_model", default="")
    group.add("--gpu_ranks", "-gpu_ranks", nargs="*", type=int, default=[])
    group.add("--seed", "-seed", type=int, default=3435)
    group.add("--train_from", "-train_from", default="")
    group.add("--batch_size", "-batch_size", type=int, default=64)
    group.add("--batch_type", "-batch_type", choices=["sents", "tokens"], default="sents")
    group.add("--pool_factor", "-pool_factor", type=int, default=8192)
    group.add("--accum_count", "-accum_count", type=int, nargs="+", default=[1])
    group.add("--valid_steps", "-valid_steps", type=int, default=10000)
    group.add("--valid_batch_size", "-valid_batch_size", type=int, default=32)
    group.add("--train_steps", "-train_steps", type=int, default=100000)
    group.add("--single_pass", "-single_pass", action="store_true")
    group.add("--early_stopping", "-early_stopping", type=int, default=0)
    group.add("--save_checkpoint_steps", "-save_checkpoint_steps", type=int, default=5000)
    group.add("--adam_beta1", "-adam_beta1", type=float, default=0.9)
    group.add("--adam_beta2", "-adam_beta2", type=float, default=0.999)
    group.add("--report_every", "-report_every", type=int, default=50)
    group.add("--log_file", "-log_file", default="")
    group.add("--log_file_level", "-log_file_level", action=StoreLoggingLevelAction, choices=StoreLoggingLevelAction.CHOICES, default=0)

class StoreLoggingLevelAction(configargparse.Action):
    import logging

    LEVELS = {
        "CRITICAL": logging.CRITICAL,
        "ERROR": logging.ERROR,
        "WARNING": logging.WARNING,
        "INFO": logging.INFO,
        "DEBUG": logging.DEBUG,
        "NOTSET": logging.NOTSET,
    }
    CHOICES = list(LEVELS.keys()) + [str(value) for value in LEVELS.values()]

    def __call__(self, parser, namespace, value, option_string=None):
        level = self.LEVELS[value] if value in self.LEVELS else int(value)
        setattr(namespace, self.dest, level)
