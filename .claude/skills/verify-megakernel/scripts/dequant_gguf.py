"""Rows of GGUF tensors and gguf-py's dequantization of them, for verify.sh dequant.

usage: dequant_gguf.py <in.gguf> <out-dir> <tensor>...

For each tensor, <out-dir>/<tensor>.raw gets the rows' bytes as the file stores them and
<out-dir>/<tensor>.f32 gguf-py's F32 values of the same rows. stdout gets one line per tensor:
<tensor> <dtype id> <columns> <rows written>. A tensor of more than 4,096 rows gives its first
and last 2,048.
"""

import sys

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize


def main() -> None:
    path, out, names = sys.argv[1], sys.argv[2], sys.argv[3:]
    tensors = {t.name: t for t in GGUFReader(path).tensors}
    for name in names:
        t = tensors[name]
        rows = t.data.reshape(-1, t.data.shape[-1])  # a quantized row is its bytes
        if len(rows) > 4096:
            rows = np.concatenate([rows[:2048], rows[-2048:]])
        rows = np.ascontiguousarray(rows)
        rows.tofile(f"{out}/{name}.raw")
        dequantize(rows, t.tensor_type).astype(np.float32).tofile(f"{out}/{name}.f32")
        print(name, int(t.tensor_type), int(t.shape[0]), len(rows))


if __name__ == "__main__":
    main()
