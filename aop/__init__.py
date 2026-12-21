import importlib
import sys

import torchtext

__version__ = "1.0.0"

for old_name, new_name in (
    ("torchtext.data", "torchtext.legacy.data"),
    ("torchtext.data.field", "torchtext.legacy.data.field"),
    ("torchtext.data.dataset", "torchtext.legacy.data.dataset"),
    ("torchtext.data.example", "torchtext.legacy.data.example"),
    ("torchtext.data.iterator", "torchtext.legacy.data.iterator"),
    ("torchtext.data.batch", "torchtext.legacy.data.batch"),
    ("torchtext.data.pipeline", "torchtext.legacy.data.pipeline"),
):
    try:
        sys.modules[old_name] = importlib.import_module(new_name)
    except ImportError:
        pass
torchtext.data = sys.modules["torchtext.data"]

for old_name, new_name in (
    ("onmt.inputters", "aop.inputters"),
    ("onmt.inputters.datareader_base", "aop.inputters.datareader_base"),
    ("onmt.inputters.dataset_base", "aop.inputters.dataset_base"),
    ("onmt.inputters.inputter", "aop.inputters.inputter"),
    ("onmt.inputters.text_dataset", "aop.inputters.text_dataset"),
    ("onmt.modules", "aop.modules"),
    ("onmt.modules.embeddings", "aop.modules.embeddings"),
    ("onmt.modules.util_class", "aop.modules.util_class"),
    ("onmt.utils", "aop.utils"),
    ("onmt.utils.logging", "aop.utils.logging"),
    ("onmt.utils.misc", "aop.utils.misc"),
    ("onmt.utils.parse", "aop.utils.parse"),
    ("onmt.opts", "aop.opts"),
):
    sys.modules[old_name] = importlib.import_module(new_name)

sys.modules["onmt"] = sys.modules[__name__]
