"""Predict the genotype of one or more density plots with a saved model.

Run from the repository root:

    python -m modules.predict space/examples/H653-C1-VF.jpg
    python -m modules.predict --weights models/model-fcgcnn.pth my-plot.png

The images must be exported like the training data: a MEM154 vs LNK16 density plot of
NK cells from FlowJo, without axes (see README, step 1).
"""

import argparse
from pathlib import Path

import torch
from PIL import Image

from . import data_setup, model_builder

DEPLOYED_WEIGHTS = data_setup.REPO_ROOT / "space" / "model-fcgcnn.pth"


def load_model(weights: Path, model_name: str = "fcgcnn") -> torch.nn.Module:
    model = model_builder.create_model(model_name, len(data_setup.CLASS_NAMES))
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.eval()


def predict_image(model: torch.nn.Module, path: Path) -> dict[str, float]:
    """Probability of each genotype for one image."""
    with Image.open(path) as img:
        x = model_builder.default_transform()(img.convert("RGB")).unsqueeze(0)
    with torch.inference_mode():
        probs = torch.softmax(model(x), dim=1)[0].tolist()
    return dict(zip(data_setup.CLASS_NAMES, probs))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--weights", type=Path, default=DEPLOYED_WEIGHTS)
    parser.add_argument("--model", choices=sorted(model_builder.MODELS), default="fcgcnn")
    args = parser.parse_args()

    model = load_model(args.weights, args.model)
    for path in args.images:
        probs = predict_image(model, path)
        best = max(probs, key=probs.get)
        detail = "  ".join(f"{k} {v:.3f}" for k, v in probs.items())
        print(f"{path.name}: {best}   ({detail})")


if __name__ == "__main__":
    main()
