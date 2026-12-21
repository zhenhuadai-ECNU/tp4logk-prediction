from itertools import chain, starmap

import torch
from torchtext.data import Dataset as TorchtextDataset
from torchtext.data import Example

def _join_dicts(*items):
    return dict(chain(*(item.items() for item in items)))

class Dataset(TorchtextDataset):
    def __init__(self, fields, readers, data, dirs, sort_key, filter_pred=None):
        self.sort_key = sort_key
        read_iters = [reader.read(item[1], item[0], directory) for reader, item, directory in zip(readers, data, dirs)]
        examples = []
        for example_data in starmap(_join_dicts, zip(*read_iters)):
            example_fields = {key: [(key, field)] for key, field in fields.items() if key in example_data}
            examples.append(Example.fromdict(example_data, example_fields))
        dataset_fields = [field_list[0] for field_list in example_fields.values()]
        super(Dataset, self).__init__(examples, dataset_fields, filter_pred)

    def __getattr__(self, attr):
        if "fields" not in vars(self):
            raise AttributeError(attr)
        if attr in self.fields:
            return (getattr(example, attr) for example in self.examples)
        raise AttributeError(attr)

    def save(self, path, remove_fields=True):
        if remove_fields:
            self.fields = []
        torch.save(self, path)

    @staticmethod
    def config(fields):
        readers, data, dirs = [], [], []
        for name, field in fields:
            if field["data"] is not None:
                readers.append(field["reader"])
                data.append((name, field["data"]))
                dirs.append(field["dir"])
        return readers, data, dirs
