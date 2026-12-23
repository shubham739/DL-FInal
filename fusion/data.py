"""MNIST and Fashion-MNIST loading with a fixed 50k / 10k / 10k train / validation / test split."""
import functools
import gzip
import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import torch

URL = "https://raw.githubusercontent.com/fgnt/mnist/master/"
FILES = {  # file name -> md5
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}

# Fashion-MNIST has the same file names, sizes and format, with ten kinds of clothing.
FASHION_URL = ("https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/"
               "master/data/fashion/")
FASHION_FILES = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}


def _read(path, header):
    return np.frombuffer(gzip.open(path).read(), np.uint8, offset=header).copy()


def load_mnist(root="data", device="cpu", url=URL, files=FILES):
    """Return {'train'|'val'|'test': (images, labels)}; pixels are in [-1, 1]."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for name, md5 in files.items():
        path = root / name
        if not path.exists():
            urllib.request.urlretrieve(url + name, path)
        if hashlib.md5(path.read_bytes()).hexdigest() != md5:
            raise RuntimeError(f"{path} is corrupted; delete it and run again")

    def split(prefix):
        x = _read(root / f"{prefix}-images-idx3-ubyte.gz", 16).reshape(-1, 784)
        y = _read(root / f"{prefix}-labels-idx1-ubyte.gz", 8)
        x = torch.tensor(x, dtype=torch.float32, device=device) / 127.5 - 1
        return x, torch.tensor(y, dtype=torch.long, device=device)

    x, y = split("train")
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(0)).to(device)
    tr, va = order[:50_000], order[50_000:]
    return {"train": (x[tr], y[tr]), "val": (x[va], y[va]), "test": split("t10k")}


@functools.lru_cache(maxsize=1)
def load_fashion(root="data/fashion", device="cpu"):
    return load_mnist(root, device, FASHION_URL, FASHION_FILES)
