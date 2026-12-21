import math

import torch
import torch.nn as nn

from aop.modules.util_class import Elementwise

class PositionalEncoding(nn.Module):
    def __init__(self, dropout, dim, max_len=5000):
        super(PositionalEncoding, self).__init__()
        if dim % 2:
            raise ValueError("Sinusoidal positional encoding requires an even embedding dimension.")
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2, dtype=torch.float) * -(math.log(10000.0) / dim))
        encoding = torch.zeros(max_len, dim)
        encoding[:, 0::2] = torch.sin(position.float() * div_term)
        encoding[:, 1::2] = torch.cos(position.float() * div_term)
        self.register_buffer("pe", encoding.unsqueeze(1))
        self.dropout = nn.Dropout(p=dropout)
        self.dim = dim

    def forward(self, emb, step=None):
        emb = emb * math.sqrt(self.dim)
        emb = emb + (self.pe[:emb.size(0)] if step is None else self.pe[step])
        return self.dropout(emb)

class Embeddings(nn.Module):
    def __init__(self, word_vec_size, word_vocab_size, word_padding_idx, position_encoding=False, dropout=0.0, sparse=False, fix_word_vecs=False):
        super(Embeddings, self).__init__()
        self.word_vec_size = word_vec_size
        self.word_padding_idx = word_padding_idx
        self.embedding_size = word_vec_size
        self.position_encoding = position_encoding
        embedding = nn.Embedding(word_vocab_size, word_vec_size, padding_idx=word_padding_idx, sparse=sparse)
        self.make_embedding = nn.Sequential()
        self.make_embedding.add_module("emb_luts", Elementwise([embedding]))
        if position_encoding:
            self.make_embedding.add_module("pe", PositionalEncoding(dropout, word_vec_size))
        if fix_word_vecs:
            self.word_lut.weight.requires_grad = False

    @property
    def word_lut(self):
        return self.make_embedding[0][0]

    @property
    def emb_luts(self):
        return self.make_embedding[0]

    def load_pretrained_vectors(self, emb_file):
        if not emb_file:
            return
        pretrained = torch.load(emb_file)
        width = min(self.word_vec_size, pretrained.size(1))
        self.word_lut.weight.data[:, :width].copy_(pretrained[:, :width])

    def forward(self, source, step=None):
        if self.position_encoding:
            source = self.make_embedding[0](source)
            return self.make_embedding[1](source, step=step)
        return self.make_embedding(source)

    def update_dropout(self, dropout):
        if self.position_encoding:
            self.make_embedding[1].dropout.p = dropout
