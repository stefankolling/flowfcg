"""Load the FlowFcg dataset as PyTorch datasets and dataloaders.

The dataset is two files in data/:

- fcg-ff-vf-vv.zip  one density plot per subject (87 images), stored as
                    fcg-ff-vf-vv/images/<genotype>/<subject>-<timepoint>-<genotype>.jpg
- metadata.csv      one row per image: image, subject, group, timepoint, genotype, split

group is H (healthy donor) or P (FIRE-6 patient); timepoint is the therapy cycle at
which the sample was drawn (C1 = baseline); split is the fixed patient-level train/test
assignment made before any training. Subject codes are pseudonyms.
"""

import csv
import zipfile
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

REPO_ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = REPO_ROOT / "data" / "fcg-ff-vf-vv.zip"
METADATA = REPO_ROOT / "data" / "metadata.csv"
DATA_DIR = REPO_ROOT / "data" / "fcg-ff-vf-vv"

# Alphabetical, like torchvision's ImageFolder: the order the deployed model was trained with.
CLASS_NAMES = ["FF", "VF", "VV"]
SPLITS = {"train", "test"}
GROUPS = {"H", "P"}


@dataclass(frozen=True)
class Sample:
    """One image and what is known about it."""
    image: Path
    subject: str
    group: str
    timepoint: str
    genotype: str
    split: str

    @property
    def label(self) -> int:
        return CLASS_NAMES.index(self.genotype)


def extract_archive(archive: Path = ARCHIVE, data_dir: Path = DATA_DIR) -> Path:
    """Unzip the image archive next to it, once. Returns the dataset folder."""
    if not (data_dir / "images").is_dir():
        print(f"[INFO] Extracting {archive.name} to {data_dir} ...")
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(data_dir.parent)
    return data_dir


def read_metadata(metadata: Path = METADATA, data_dir: Path = DATA_DIR) -> list[Sample]:
    """Read metadata.csv and check every row before anything trains on it."""
    samples = []
    with open(metadata, newline="") as fh:
        for line, row in enumerate(csv.DictReader(fh), start=2):
            sample = Sample(image=data_dir / row["image"], subject=row["subject"],
                            group=row["group"], timepoint=row["timepoint"],
                            genotype=row["genotype"], split=row["split"])
            problems = []
            if sample.genotype not in CLASS_NAMES:
                problems.append(f"genotype {sample.genotype!r}")
            if sample.split not in SPLITS:
                problems.append(f"split {sample.split!r}")
            if sample.group not in GROUPS:
                problems.append(f"group {sample.group!r}")
            if not sample.image.is_file():
                problems.append(f"missing file {sample.image}")
            if problems:
                raise ValueError(f"{metadata}, line {line}: " + "; ".join(problems))
            samples.append(sample)

    # A subject must never sit on both sides of the split.
    split_of: dict[str, str] = {}
    for s in samples:
        if split_of.setdefault(s.subject, s.split) != s.split:
            raise ValueError(f"Subject {s.subject} appears in both train and test")
    return samples


def load_samples(split: str | None = None) -> list[Sample]:
    """Extract the archive if needed and return all samples, or one split's."""
    extract_archive()
    samples = read_metadata()
    return samples if split is None else [s for s in samples if s.split == split]


class FcgDataset(Dataset):
    """Images and integer genotype labels for a list of samples."""

    def __init__(self, samples: list[Sample], transform: transforms.Compose) -> None:
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        sample = self.samples[index]
        with Image.open(sample.image) as img:
            # convert("RGB") as ImageFolder does: also accepts greyscale or RGBA input
            return self.transform(img.convert("RGB")), sample.label


def make_dataloader(samples: list[Sample], transform: transforms.Compose,
                    batch_size: int, shuffle: bool, seed: int = 0) -> DataLoader:
    """A DataLoader whose shuffling order is fixed by seed.

    num_workers=0: with fewer than 100 small images, worker processes cost more than
    they save, and a single process keeps runs reproducible.
    """
    return DataLoader(FcgDataset(samples, transform), batch_size=batch_size,
                      shuffle=shuffle, num_workers=0,
                      generator=torch.Generator().manual_seed(seed))
