import gc
import glob
from collections import Counter, defaultdict
from functools import partial

import torch
from torchtext.data import Field
from torchtext.vocab import Vocab

import aop.inputters as inputters
import aop.opts as opts
from aop.inputters.inputter import _load_vocab
from aop.utils.logging import init_logger, logger
from aop.utils.misc import split_corpus
from aop.utils.parse import ArgumentParser

def parser_opt(args):
    parser = ArgumentParser(description="Preprocess log-k regression data")
    opts.config_opts(parser)
    opts.preprocess_opts(parser)
    opt = parser.parse_args(args)
    ArgumentParser.validate_preprocess_args(opt)
    return opt

def _existing_vocab(path, name, counters, min_frequency):
    if not path:
        return None, None
    try:
        return None, torch.load(path, map_location="cpu")
    except Exception:
        vocab, size = _load_vocab(path, name, counters, min_frequency)
        return vocab, None

def _check_output(opt, corpus_type):
    existing = glob.glob("{}.{}.*.pt".format(opt.save_data, corpus_type))
    if existing and not opt.overwrite:
        raise FileExistsError("{} shards already exist; pass -overwrite to regenerate them.".format(corpus_type))
    if existing:
        logger.warning("Existing %s shards will be overwritten.", corpus_type)

def _read_shard(path, shard_size, name):
    shards = list(split_corpus(path, shard_size))
    if len(shards) != 1:
        raise ValueError("{} must fit in one shard; increase shard_size.".format(name))
    return shards[0]

def _build_dataset(opt, fields, src_reader, tgt_reader, corpus_type, filter_pred=None):
    src_path = getattr(opt, "{}_src".format(corpus_type))
    tgt_path = getattr(opt, "{}_tgt".format(corpus_type))
    src_data = _read_shard(src_path, opt.shard_size, "{} source data".format(corpus_type))
    tgt_data = _read_shard(tgt_path, opt.shard_size, "{} target data".format(corpus_type))
    if len(src_data) != len(tgt_data):
        raise ValueError("{} source and target files have different sample counts.".format(corpus_type))
    data_fields = [
        ("src", {"reader": src_reader, "data": src_data, "dir": None}),
        ("tgt", {"reader": tgt_reader, "data": tgt_data, "dir": None}),
    ]
    readers, data, dirs = inputters.Dataset.config(data_fields)
    return inputters.Dataset(fields, readers=readers, data=data, dirs=dirs, sort_key=inputters.text_sort_key, filter_pred=filter_pred)

def _build_vocab(fields, counters, opt):
    for side in ("src", "tgt"):
        for name, field in fields[side]:
            specials = [token for token in (field.unk_token, field.pad_token, field.init_token, field.eos_token) if token is not None]
            max_size = opt.src_vocab_size if side == "src" else opt.tgt_vocab_size
            min_frequency = opt.src_words_min_frequency if side == "src" else opt.tgt_words_min_frequency
            field.vocab = field.vocab_cls(counters[name], specials=specials, max_size=max_size, min_freq=min_frequency)
            logger.info("%s vocabulary size: %d", name, len(field.vocab))
    if opt.share_vocab:
        src_field = fields["src"].base_field
        tgt_field = fields["tgt"].base_field
        specials = [token for token in (tgt_field.unk_token, tgt_field.pad_token, tgt_field.init_token, tgt_field.eos_token) if token is not None]
        merged = Counter(src_field.vocab.freqs) + Counter(tgt_field.vocab.freqs)
        shared = Vocab(merged, specials=specials, max_size=opt.src_vocab_size, min_freq=opt.src_words_min_frequency)
        src_field.vocab = shared
        tgt_field.vocab = shared
        logger.info("Shared vocabulary size: %d", len(shared))

def preprocess(opt):
    init_logger(opt.log_file, opt.log_file_level)
    fields = {
        "src": inputters.text_fields(n_feats=0, include_lengths=True, pad="<blank>", bos=None, eos=None, truncate=opt.src_seq_length_trunc, base_name="src"),
        "tgt": inputters.text_fields(n_feats=0, include_lengths=False, pad="<blank>", bos="<s>", eos="</s>", truncate=opt.tgt_seq_length_trunc, base_name="tgt"),
        "indices": Field(use_vocab=False, dtype=torch.long, sequential=False),
    }
    src_reader = inputters.TextDataReader.from_opt(opt)
    tgt_reader = inputters.TextDataReader.from_opt(opt)
    counters = defaultdict(Counter)
    src_vocab, existing_fields = _existing_vocab(opt.src_vocab, "src", counters, opt.src_words_min_frequency)
    tgt_vocab, tgt_fields = _existing_vocab(opt.tgt_vocab, "tgt", counters, opt.tgt_words_min_frequency)
    if existing_fields is not None:
        fields = existing_fields
    elif tgt_fields is not None:
        raise ValueError("A serialized target vocabulary must be supplied together with the complete fields object.")

    _check_output(opt, "train")
    train_filter = partial(inputters.filter_example, max_src_len=opt.src_seq_length, max_tgt_len=opt.tgt_seq_length)
    train_dataset = _build_dataset(opt, fields, src_reader, tgt_reader, "train", filter_pred=train_filter)
    if existing_fields is None:
        for example in train_dataset.examples:
            for side in ("src", "tgt"):
                for index, (name, field) in enumerate(fields[side]):
                    if field.sequential and not ((side == "src" and src_vocab is not None) or (side == "tgt" and tgt_vocab is not None)):
                        counters[name].update(getattr(example, side)[index])
        _build_vocab(fields, counters, opt)
    train_path = "{}.train.0.pt".format(opt.save_data)
    train_dataset.save(train_path)
    del train_dataset.examples, train_dataset
    gc.collect()
    torch.save(fields, opt.save_data + ".vocab.pt")

    for corpus_type in ("valid", "test"):
        _check_output(opt, corpus_type)
        filter_pred = partial(inputters.filter_example, max_src_len=opt.src_seq_length, max_tgt_len=opt.tgt_seq_length) if corpus_type == "valid" and opt.filter_valid else None
        dataset = _build_dataset(opt, fields, src_reader, tgt_reader, corpus_type, filter_pred=filter_pred)
        output_path = "{}.{}.0.pt".format(opt.save_data, corpus_type)
        dataset.save(output_path)
        del dataset.examples, dataset
        gc.collect()
        logger.info("Saved %s data to %s", corpus_type, output_path)
    logger.info("Preprocessing completed.")
