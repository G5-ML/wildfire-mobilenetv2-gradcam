import gradio as gr
import numpy as np
from PIL import Image

from wildfire_mobilenet import config
from wildfire_mobilenet.inference import predict_and_explain


def classify(image: Image.Image):
    if image is None:
        return None, "Upload an image to get a prediction."

    try:
        result = predict_and_explain(image)
    except FileNotFoundError as e:
        return None, f"{e}"

    overlay = Image.fromarray(np.uint8(result["gradcam_overlay"]))
    label = result["label"]
    confidence = result["confidence"] if label == "wildfire" else 1 - result["confidence"]
    text = (
        f"**Prediction: {label.upper()}**\n\n"
        f"Confidence: {confidence:.1%}\n\n"
        f"Decision threshold: {result['threshold_used']:.3f}"
    )
    return overlay, text


demo = gr.Interface(
    fn=classify,
    inputs=gr.Image(type="pil", label="Satellite image"),
    outputs=[
        gr.Image(type="pil", label="Grad-CAM"),
        gr.Markdown(label="Result"),
    ],
    title="Wildfire Detection - MobileNetV2 + Grad-CAM",
    description=(
        "Upload a satellite image tile to classify it as wildfire / nowildfire. "
        "The Grad-CAM overlay highlights the regions the model used for its decision."
    ),
)

if __name__ == "__main__":
    print(f"Loading model from {config.KERAS_PATH}")
    demo.launch()
