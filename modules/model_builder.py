"""The convolutional networks used in FlowFcg, and the image transform they expect.

FcgCnn is the deployed model. Its layout (two convolution + max-pooling blocks, then a
128-unit dense layer) follows the CNN taught in the course "Deep Learning A-Z" by Kirill
Eremenko and Hadelin de Ponteves (SuperDataScience), rewritten here in PyTorch.

TinyVGG is the CNN Explainer architecture (Wang et al., 2020,
https://poloclub.github.io/cnn-explainer/) as implemented in Daniel Bourke's
"Zero to Mastery: Learn PyTorch for Deep Learning" course (MIT licence; see
THIRD_PARTY_NOTICES.md). It is kept as a comparison model for cross-validation.

Both networks take 3-channel images of IMAGE_SIZE x IMAGE_SIZE pixels and return one
logit per genotype class (FF, VF, VV).

Note: hub/Space deployments import this file on its own, so it must not import anything
from the rest of the package. space/model_builder.py is a byte-for-byte copy
(tests/test_flowfcg.py checks this).
"""

import torch
from torch import nn
from torchvision import transforms

IMAGE_SIZE = 64  # pixels per side after resizing; chosen in the 2025 Colab experiments


def default_transform(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Resize to image_size x image_size and convert to a float tensor in [0, 1].

    No normalisation or augmentation: the density plots share one colour scale, and
    the deployed model was trained on exactly this transform.
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),  # also scales 0..255 to 0..1
    ])


def _flattened_size(features: nn.Module, in_channels: int, image_size: int) -> int:
    """Number of values the convolutional part outputs for one image."""
    with torch.no_grad():
        return features(torch.zeros(1, in_channels, image_size, image_size)).numel()


class FcgCnn(nn.Module):
    """Small CNN: [conv 3x3 -> ReLU -> max-pool 2x2] x 2 -> dense 128 -> output.

    Args:
        input_shape: number of input colour channels (3 for RGB).
        hidden_units: number of filters in each convolutional layer.
        output_shape: number of classes.
        image_size: side length of the (square) input images.

    The layer names and order match the model trained in 2025, so its saved
    state_dict (space/model-fcgcnn.pth) loads unchanged.
    """

    def __init__(self, input_shape: int = 3, hidden_units: int = 10,
                 output_shape: int = 3, image_size: int = IMAGE_SIZE) -> None:
        super().__init__()
        self.conv_block_1 = nn.Sequential(
            nn.Conv2d(input_shape, hidden_units, kernel_size=3, stride=1, padding=0),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(hidden_units, hidden_units, kernel_size=3, stride=1, padding=0),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(_flattened_size(self.conv_block_1, input_shape, image_size), 128),
            nn.ReLU(),
            nn.Linear(128, output_shape),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.conv_block_1(x))


class TinyVGG(nn.Module):
    """TinyVGG: [conv 3x3 -> ReLU -> conv 3x3 -> ReLU -> max-pool 2x2] x 2 -> output.

    Adapted from the Zero to Mastery PyTorch course (Daniel Bourke, MIT licence).

    Args:
        input_shape: number of input colour channels (3 for RGB).
        hidden_units: number of filters in each convolutional layer.
        output_shape: number of classes.
        image_size: side length of the (square) input images.
    """

    def __init__(self, input_shape: int = 3, hidden_units: int = 32,
                 output_shape: int = 3, image_size: int = IMAGE_SIZE) -> None:
        super().__init__()
        self.conv_block_1 = nn.Sequential(
            nn.Conv2d(input_shape, hidden_units, kernel_size=3, stride=1, padding=0),
            nn.ReLU(),
            nn.Conv2d(hidden_units, hidden_units, kernel_size=3, stride=1, padding=0),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.conv_block_2 = nn.Sequential(
            nn.Conv2d(hidden_units, hidden_units, kernel_size=3, padding=0),
            nn.ReLU(),
            nn.Conv2d(hidden_units, hidden_units, kernel_size=3, padding=0),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        features = nn.Sequential(self.conv_block_1, self.conv_block_2)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(_flattened_size(features, input_shape, image_size), output_shape),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.conv_block_2(self.conv_block_1(x)))


MODELS = {"fcgcnn": FcgCnn, "tinyvgg": TinyVGG}
DEFAULT_HIDDEN_UNITS = {"fcgcnn": 10, "tinyvgg": 32}  # the values used in the 2025 notebook


def create_model(name: str, num_classes: int = 3, hidden_units: int | None = None) -> nn.Module:
    """Build a model by name ("fcgcnn" or "tinyvgg")."""
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}; choose one of {sorted(MODELS)}")
    units = DEFAULT_HIDDEN_UNITS[name] if hidden_units is None else hidden_units
    return MODELS[name](input_shape=3, hidden_units=units, output_shape=num_classes)
