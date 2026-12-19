"""FlowFcg demo: a Gradio app for the Hugging Face Space stefankolling/flowfcg.

The Space holds this folder only: app.py, model_builder.py (a copy of
modules/model_builder.py), the weights model-fcgcnn.pth, the 18 test-split images in
examples/, and requirements.txt. Deploy it with the hf CLI (README, step 7).
"""

import random
import time
from pathlib import Path

import gradio as gr
import torch
from PIL import Image, UnidentifiedImageError

import model_builder

HERE = Path(__file__).resolve().parent
CLASS_NAMES = ["FF", "VF", "VV"]  # the order the model was trained with
LABELS = {
    "FF": "Phenylalanine/Phenylalanine (FF)",
    "VF": "Valine/Phenylalanine (VF)",
    "VV": "Valine/Valine (VV)",
}

model = model_builder.FcgCnn(input_shape=3, hidden_units=10, output_shape=len(CLASS_NAMES))
model.load_state_dict(torch.load(HERE / "model-fcgcnn.pth", map_location="cpu", weights_only=True))
model.eval()
transform = model_builder.default_transform()


def predict(image_path: str | None) -> tuple[dict[str, float], float, str]:
    """Genotype probabilities, prediction time in seconds and the file name."""
    if not image_path:
        raise gr.Error("Upload an image or pick one of the examples.")
    start = time.perf_counter()
    try:
        with Image.open(image_path) as img:
            x = transform(img.convert("RGB")).unsqueeze(0)  # RGB: PNGs may carry an alpha channel
    except (OSError, UnidentifiedImageError) as err:
        raise gr.Error(f"Could not read this image: {err}") from err
    with torch.inference_mode():
        probs = torch.softmax(model(x), dim=1)[0].tolist()
    elapsed = round(time.perf_counter() - start, 4)
    return {LABELS[c]: p for c, p in zip(CLASS_NAMES, probs)}, elapsed, Path(image_path).name


title = "FlowFcg - The Future Is Now"
description = (
    "A convolutional neural network that predicts the FcγRIIIa-V158F genotype of NK cells "
    "from a flow cytometry density plot (MEM154 vs LNK16 binding). The three possible "
    "genotypes are phenylalanine/phenylalanine (FF), valine/phenylalanine (VF) and "
    "valine/valine (VV)."
)
article = (
    "Follow-up work to the open-access publication Flow Cytometric Assessment of "
    "FcγRIIIa-V158F Polymorphisms and NK Cell Mediated ADCC Revealed Reduced NK Cell "
    "Functionality in Colorectal Cancer Patients (Cells 2025; "
    "https://www.mdpi.com/2073-4409/14/1/32). The model in the paper (linear discriminant "
    "analysis followed by logistic regression) reached 94% accuracy in 10-fold "
    "cross-validation. This CNN classifies density plots of the same flow cytometry data. "
    "On a held-out test set of 18 samples, split by patient, it classified all 18 correctly "
    "(95% CI 81–100%). In repeated 5-fold cross-validation over all 87 subjects, the same "
    "architecture and training reached 97% mean accuracy. The examples below are the 18 "
    "test samples, under pseudonyms. "
    "Code, data and a step-by-step walkthrough: https://github.com/stefankolling/flowfcg. "
    "See inside the model, layer by layer, in your browser: https://stefankolling.github.io/flowfcg/"
)

examples = [[str(p)] for p in sorted((HERE / "examples").glob("*.jpg"))]
random.Random(0).shuffle(examples)  # mix the genotypes, same order on every start

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="filepath", label="Density plot"),
    outputs=[
        gr.Label(num_top_classes=3, label="Predictions"),
        gr.Number(label="Prediction time (s)"),
        gr.Text(label="File name"),
    ],
    examples=examples,
    title=title,
    description=description,
    article=article,
)

if __name__ == "__main__":
    demo.launch()
