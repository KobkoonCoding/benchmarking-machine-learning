"""Downloads with fingerprints, and the pictures as arrays. Nothing is unpickled."""
from __future__ import annotations

import gzip
import hashlib
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

from .common import RAW, SETTINGS, load_json, save_json

ZALANDO = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
CALDER = "https://raw.githubusercontent.com/jwcalder/GraphLearning/master/"
SOURCES = {
    **{f"fashion/{part}-{kind}.gz": f"{ZALANDO}{part}-{kind}.gz" for part in ("train", "t10k") for kind in ("images-idx3-ubyte", "labels-idx1-ubyte")},
    **{f"mnist/{part}-{kind}.gz": f"https://ossci-datasets.s3.amazonaws.com/mnist/{part}-{kind}.gz" for part in ("train",) for kind in ("images-idx3-ubyte", "labels-idx1-ubyte")},
    "graph/FashionMNIST_vae.npz": CALDER + "kNNData/FashionMNIST_vae.npz",
    "graph/FashionMNIST_labels.npz": CALDER + "Data/FashionMNIST_labels.npz",
    "cifar/cifar-10-binary.tar.gz": "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz",
    "spring/mass_spring_data.zip": "https://zenodo.org/api/records/23121777/files/mass_spring_data.zip/content",
    "french/49_Industry_Portfolios_daily_CSV.zip": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_daily_CSV.zip",
}


def fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(name: str) -> Path:
    """The local file, downloaded once and compared with the fingerprint in study/settings/checksums.json."""
    path = RAW / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(path.suffix + ".part")
        request = urllib.request.Request(SOURCES[name], headers={"User-Agent": "dataset-reader/1.0"})
        with urllib.request.urlopen(request, timeout=120) as answer, open(part, "wb") as out:
            while chunk := answer.read(1 << 20):
                out.write(chunk)
        part.replace(path)
    known = load_json("checksums", SETTINGS)
    if name in known and fingerprint(path) != known[name]:
        raise ValueError(f"{path} is not the file this study used; delete it and run again")
    return path


def record_fingerprints() -> None:
    save_json("checksums", {name: fingerprint(RAW / name) for name in SOURCES if (RAW / name).exists()}, SETTINGS)


def _idx(path: Path) -> np.ndarray:
    raw = gzip.decompress(path.read_bytes())
    shape = [int.from_bytes(raw[4 + 4 * k:8 + 4 * k], "big") for k in range(raw[3])]
    return np.frombuffer(raw, np.uint8, offset=4 + 4 * raw[3]).reshape(shape)


def pictures(which: str, part: str = "train") -> tuple[np.ndarray, np.ndarray]:
    """which = fashion or mnist. Grey levels 0 to 255 as rows of 784 numbers, and the labels."""
    images, labels = (_idx(fetch(f"{which}/{part}-{kind}.gz")) for kind in ("images-idx3-ubyte", "labels-idx1-ubyte"))
    return images.reshape(len(images), -1), labels.astype(int)


def cifar_batch() -> tuple[np.ndarray, np.ndarray]:
    """The first 10,000 training pictures of CIFAR-10, colour levels 0 to 255."""
    with tarfile.open(fetch("cifar/cifar-10-binary.tar.gz")) as archive:
        raw = np.frombuffer(archive.extractfile("cifar-10-batches-bin/data_batch_1.bin").read(), np.uint8).reshape(-1, 3073)
    return raw[:, 1:], raw[:, 0].astype(int)
