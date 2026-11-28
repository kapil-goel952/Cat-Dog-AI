
import sys
from pathlib import Path
from io import StringIO
from contextlib import redirect_stdout

import gradio as gr
from fastapi import FastAPI

# Locate the project directory
BASE_DIR = Path(__file__).resolve().parent

# Allow importing files from src/
sys.path.insert(0, str(BASE_DIR / "src"))

from predict import predict_image


# Prediction function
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


# Gradio user interface
with gr.Blocks(title="Cat-Dog AI") as demo:

    gr.Markdown(
        """
        # 🐱 Cat-Dog AI 🐶
        ### AI-powered Cat vs Dog Image Classifier

        Upload an image and let the AI predict the animal.
        """
    )

    with gr.Row():

        image_input = gr.Image(
            type="filepath",
            label="Upload an image"
        )

        result = gr.Textbox(
            label="Prediction Result",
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


# Vercel entrypoint
fastapi_app = FastAPI()

app = gr.mount_gradio_app(
    fastapi_app,
    demo,
    path="/"
)
