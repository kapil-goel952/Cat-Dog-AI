
import sys
from pathlib import Path
from io import StringIO
from contextlib import redirect_stdout

import gradio as gr

# Make the src folder available for importing predict.py
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "src"))

from predict import predict_image


def classify_image(image_path):

    if image_path is None:
        return "Please upload an image first."

    output = StringIO()

    try:
        with redirect_stdout(output):
            predict_image(Path(image_path))

        return output.getvalue()

    except Exception as error:
        return f"Prediction failed: {error}"


with gr.Blocks(title="Cat-Dog AI") as demo:

    gr.Markdown(
        """
        # 🐱 Cat-Dog AI 🐶

        ### AI-powered Cat vs Dog Image Classifier

        Upload an image and let the model predict whether
        it contains a cat or a dog.
        """
    )

    with gr.Row():

        image_input = gr.Image(
            type="filepath",
            label="Upload an image"
        )

        result = gr.Textbox(
            label="AI Prediction",
            lines=8
        )

    predict_button = gr.Button(
        "Predict",
        variant="primary"
    )

    predict_button.click(
        fn=classify_image,
        inputs=image_input,
        outputs=result
    )

    gr.Markdown(
        """
        ---
        Built with Python, PyTorch and Gradio.

        Note: Predictions are estimates and may be incorrect.
        """
    )


if __name__ == "__main__":
    demo.launch(share=True)
