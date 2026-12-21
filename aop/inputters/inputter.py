import codecs
import os
from itertools import cycle

import torch
from torchtext.data import Iterator

from aop.utils.logging import logger

def filter_example(ex, use_src_len=True, use_tgt_len=True, min_src_len=1, max_src_len=float("inf"), min_tgt_len=1, max_tgt_len=float("inf")):
    src_len = len(ex.src[0])
    tgt_len = len(ex.tgt[0])
    return (not use_src_len or min_src_len <= src_len <= max_src_len) and (not use_tgt_len or min_tgt_len <= tgt_len <= max_tgt_len)

def _read_vocab_file(vocab_path, tag):
    logger.info("Loading %s vocabulary from %s", tag, vocab_path)
    if not os.path.exists(vocab_path):
        raise RuntimeError("%s vocabulary not found at %s" % (tag, vocab_path))
    with codecs.open(vocab_path, "r", "utf-8") as stream:
        return [line.strip().split()[0] for line in stream if line.strip()]

def _load_vocab(vocab_path, name, counters, min_freq):
    vocab = _read_vocab_file(vocab_path, name)
    vocab_size = len(vocab)
    logger.info("Loaded %s vocab has %d tokens.", name, vocab_size)
    for index, token in enumerate(vocab):
        counters[name][token] = vocab_size - index + min_freq
    return vocab, vocab_size

def batch_iter(data, batch_size, batch_size_fn=None, batch_size_multiple=1):
    if batch_size_fn is None:
        batch_size_fn = lambda new, count, sofar: count
    minibatch = []
    size_so_far = 0
    for example in data:
        minibatch.append(example)
        size_so_far = batch_size_fn(example, len(minibatch), size_so_far)
        if size_so_far >= batch_size:
            overflowed = int(size_so_far > batch_size)
            if batch_size_multiple > 1:
                overflowed += (len(minibatch) - overflowed) % batch_size_multiple
            if overflowed == 0:
                yield minibatch
                minibatch, size_so_far = [], 0
            elif overflowed == len(minibatch):
                logger.warning("An example was ignored because it exceeds the token batch size.")
                minibatch, size_so_far = [], 0
            else:
                yield minibatch[:-overflowed]
                minibatch = minibatch[-overflowed:]
                size_so_far = 0
                for index, item in enumerate(minibatch):
                    size_so_far = batch_size_fn(item, index + 1, size_so_far)
    if minibatch:
        yield minibatch

def _pool(data, batch_size, batch_size_fn, batch_size_multiple, sort_key, random_shuffler, pool_factor):
    for pool in batch_iter(data, batch_size * pool_factor, batch_size_fn, batch_size_multiple=1):
        minibatches = batch_iter(sorted(pool, key=sort_key), batch_size, batch_size_fn, batch_size_multiple)
        for minibatch in random_shuffler(list(minibatches)):
            yield minibatch

def _target_tokens(example):
    target = example.tgt
    if isinstance(target, (list, tuple)) and target and isinstance(target[0], (list, tuple)):
        return list(target[0])
    return list(target)

class LogKBatch:
    def __init__(self, examples, dataset, device=None):
        if not examples:
            raise ValueError("Cannot construct an empty log-k batch.")
        fields = dataset.fields if isinstance(dataset.fields, dict) else dict(dataset.fields)
        if "src" not in fields or "tgt" not in fields:
            raise KeyError("The serialized dataset must contain 'src' and 'tgt' fields.")
        self.dataset = dataset
        self.batch_size = len(examples)
        self.train = False
        self.src = fields["src"].process([example.src for example in examples], device=device)
        token_rows = [_target_tokens(example) for example in examples]
        widths = {len(row) for row in token_rows}
        if len(widths) != 1 or not token_rows[0]:
            raise ValueError("Target rows must contain the same number of numeric fields and include log-k.")
        try:
            values = torch.tensor([[float(token) for token in row] for row in token_rows], dtype=torch.float32, device=device)
        except (TypeError, ValueError) as exc:
            raise ValueError("Target rows must use '<log_k> [pH ...]' numeric values.") from exc
        self.tgt = values[:, :1]
        self.pH = values[:, 1:]
        self.conditions = self.pH
        self.test_batch_src = [(example.src[0],) for example in examples]
        if "indices" in fields:
            self.indices = fields["indices"].process([getattr(example, "indices", index) for index, example in enumerate(examples)], device=device)
        else:
            self.indices = torch.arange(self.batch_size, device=device)

class OrderedIterator(Iterator):
    def __init__(self, dataset, batch_size, pool_factor=1, batch_size_multiple=1, **kwargs):
        super(OrderedIterator, self).__init__(dataset, batch_size, **kwargs)
        self.batch_size_multiple = batch_size_multiple
        self.dataset = dataset
        self.pool_factor = pool_factor

    def create_batches(self):
        if self.train:
            self.batches = _pool(self.data(), self.batch_size, self.batch_size_fn, self.batch_size_multiple, self.sort_key, self.random_shuffler, self.pool_factor)
        else:
            self.batches = [sorted(batch, key=self.sort_key) for batch in batch_iter(self.data(), self.batch_size, self.batch_size_fn, self.batch_size_multiple)]

    def __iter__(self):
        while True:
            self.init_epoch()
            for index, minibatch in enumerate(self.batches):
                if self._iterations_this_epoch > index:
                    continue
                self.iterations += 1
                self._iterations_this_epoch += 1
                if self.sort_within_batch:
                    if self.sort:
                        minibatch.reverse()
                    else:
                        minibatch.sort(key=self.sort_key, reverse=True)
                yield LogKBatch(minibatch, self.dataset, self.device)
            if not self.repeat:
                return

class DatasetLazyIter:
    def __init__(self, dataset_paths, fields, batch_size, batch_size_fn, batch_size_multiple, device, is_train, pool_factor, repeat=True, num_batches_multiple=1):
        self.paths = dataset_paths
        self.fields = fields
        self.batch_size = batch_size
        self.batch_size_fn = batch_size_fn
        self.batch_size_multiple = batch_size_multiple
        self.device = device
        self.is_train = is_train
        self.repeat = repeat
        self.num_batches_multiple = num_batches_multiple
        self.pool_factor = pool_factor

    def _iter_dataset(self, path):
        logger.info("Loading dataset from %s", path)
        dataset = torch.load(path, map_location="cpu")
        logger.info("number of examples: %d", len(dataset))
        dataset.fields = self.fields
        iterator = OrderedIterator(dataset=dataset, batch_size=self.batch_size, pool_factor=self.pool_factor, batch_size_multiple=self.batch_size_multiple, batch_size_fn=self.batch_size_fn, device=self.device, train=self.is_train, sort=False, sort_within_batch=True, repeat=False)
        for batch in iterator:
            self.dataset = iterator.dataset
            yield batch

    def __iter__(self):
        paths = cycle(self.paths) if self.is_train and self.repeat else iter(self.paths)
        num_batches = 0
        for path in paths:
            for batch in self._iter_dataset(path):
                yield batch
                num_batches += 1
        if self.is_train and not self.repeat and num_batches % self.num_batches_multiple:
            for path in self.paths:
                for batch in self._iter_dataset(path):
                    yield batch
                    num_batches += 1
                    if num_batches % self.num_batches_multiple == 0:
                        return

def max_tok_len(new, count, sofar):
    global max_src_in_batch, max_tgt_in_batch
    if count == 1:
        max_src_in_batch = 0
        max_tgt_in_batch = 0
    max_src_in_batch = max(max_src_in_batch, len(new.src[0]) + 2)
    max_tgt_in_batch = max(max_tgt_in_batch, len(new.tgt[0]) + 1)
    return max(count * max_src_in_batch, count * max_tgt_in_batch)

def text_sort_key(example):
    return len(example.src[0]), len(example.tgt[0])
