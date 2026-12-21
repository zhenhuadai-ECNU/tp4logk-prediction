from functools import partial

import six
from torchtext.data import Field, RawField

from aop.inputters.datareader_base import DataReaderBase


class TextDataReader(DataReaderBase):
    def read(self, sequences, side, _dir=None):
        if _dir not in (None, ""):
            raise ValueError("TextDataReader does not use a source directory.")
        if isinstance(sequences, str):
            sequences = self._read_file(sequences)
        for index, sequence in enumerate(sequences):
            if isinstance(sequence, six.binary_type):
                sequence = sequence.decode("utf-8")
            yield {side: sequence, "indices": index}


class TextMultiField(RawField):
    def __init__(self, base_name, base_field, feats_fields=None):
        super(TextMultiField, self).__init__()
        if feats_fields:
            raise ValueError("Molecular log-k inputs use a single token field.")
        self.fields = [(base_name, base_field)]

    @property
    def base_field(self):
        return self.fields[0][1]

    def process(self, batch, device=None):
        values = [item[0] for item in batch]
        processed = self.base_field.process(values, device=device)
        if self.base_field.include_lengths:
            data, lengths = processed
            return data.unsqueeze(2), lengths
        return processed.unsqueeze(2)

    def preprocess(self, value):
        return [self.base_field.preprocess(value)]

    def __getitem__(self, item):
        return self.fields[item]


def _tokenize(value, truncate=None):
    tokens = value.split()
    return tokens if truncate is None else tokens[:truncate]


def text_fields(**kwargs):
    if kwargs.get("n_feats", 0) != 0:
        raise ValueError("Molecular log-k inputs do not use token features.")
    field = Field(
        init_token=kwargs.get("bos"),
        eos_token=kwargs.get("eos"),
        pad_token=kwargs.get("pad", "<blank>"),
        tokenize=partial(_tokenize, truncate=kwargs.get("truncate")),
        include_lengths=kwargs.get("include_lengths", False),
    )
    return TextMultiField(kwargs["base_name"], field)
def text_sort_key(example):
    return len(example.src[0]), len(example.tgt[0])
def _feature_tokenize(tokens, layer=0):
    return [token.split("￨")[layer] for token in tokens]