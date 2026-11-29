
import sys
from pathlib import Path
from io import BytesIO

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from PIL import Image, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "src"))

from predict import predict_image

app = FastAPI(title="Cat-Dog AI")


@app.get("/", response_class=HTMLResponse)
async def home():
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <title>Cat-Dog AI</title>
        <style>
            body {
                font-family: Arial, sans-serif;
                background: #f3f4f6;
                display: grid;
                place-items: center;
                min-height: 100vh;
                margin: 0;
            }
            main {
                background: white;
                padding: 30px;
                border-radius: 16px;
                width: min(90%, 450px);
                box-shadow: 0 5px 25px #0001;
            }
            h1 { text-align: center; }
            input, button { width: 100%; margin-top: 18px; }
            button {
                padding: 12px;
                background: #2563eb;
                color: white;
                border: 0;
                border-radius: 8px;
                cursor: pointer;
            }
            img {
                max-width: 100%;
                max-height: 250px;
                display: block;
                margin: 20px auto;
                border-radius: 10px;
            }
            pre {
                white-space: pre-wrap;
                background: #f3f4f6;
                padding: 15px;
                border-radius: 8px;
            }
        </style>
    </head>
    <body>
        <main>
            <h1>🐱 Cat-Dog AI 🐶</h1>
            <p>Upload an image to identify whether it contains a cat or a dog.</p>

            <form id="uploadForm">
                <input id="imageInput" type="file" accept="image/*" required>
                <img id="preview" hidden>
                <button type="submit">Predict</button>
            </form>

            <pre id="result">Your prediction will appear here.</pre>
        </main>

        <script>
            const form = document.getElementById("uploadForm");
            const input = document.getElementById("imageInput");
            const preview = document.getElementById("preview");
            const result = document.getElementById("result");

            input.addEventListener("change", () => {
                const file = input.files[0];
                if (file) {
                    preview.src = URL.createObjectURL(file);
                    preview.hidden = false;
                }
            });

            form.addEventListener("submit", async (event) => {
                event.preventDefault();

                const file = input.files[0];
                if (!file) return;

                if (file.size > 4 * 1024 * 1024) {
                    result.textContent = "Please choose an image smaller than 4 MB.";
                    return;
                }

                result.textContent = "Analyzing image...";

                try {
                    const response = await fetch("/predict", {
                        method: "POST",
                        headers: {
                            "Content-Type": file.type || "application/octet-stream"
                        },
                        body: file
                    });

                    const data = await response.json();

                    if (!response.ok) {
                        throw new Error(data.detail || "Prediction failed.");
                    }

                    const lines = [
                        "Prediction: " + data.prediction,
                        "Confidence: " + (data.confidence * 100).toFixed(2) + "%",
                        "",
                        "Class probabilities:"
                    ];

                    for (const [label, probability] of
                        Object.entries(data.probabilities)) {
                        lines.push(
                            label + ": " + (probability * 100).toFixed(2) + "%"
                        );
                    }

                    result.textContent = lines.join("\\n");

                } catch (error) {
                    result.textContent = "Error: " + error.message;
                }
            });
        </script>
    </body>
    </html>
    """


@app.post("/predict")
async def classify_image(request: Request):
    content_type = request.headers.get("content-type", "")

    if not content_type.startswith("image/"):
        raise HTTPException(
            status_code=415,
            detail="Please upload a valid image."
        )

    image_bytes = await request.body()

    if not image_bytes:
        raise HTTPException(status_code=400, detail="No image received.")

    if len(image_bytes) > 4 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Image must be smaller than 4 MB."
        )

    try:
        with Image.open(BytesIO(image_bytes)) as source:
            image = source.convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is not a valid image."
        )

    return predict_image(image)
