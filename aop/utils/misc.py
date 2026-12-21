import random
from itertools import islice

import torch

def split_corpus(path, shard_size):
    with open(path, "rb") as stream:
        if shard_size <= 0:
            yield stream.readlines()
        else:
            while True:
                shard = list(islice(stream, shard_size))
                if not shard:
                    break
                yield shard

def set_random_seed(seed, is_cuda=False):
    if seed > 0:
        torch.manual_seed(seed)
        random.seed(seed)
        torch.backends.cudnn.deterministic = True
        if is_cuda:
            torch.cuda.manual_seed(seed)
