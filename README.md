# 🐱 Cat-Dog AI 🐶

A deep learning-based image classification application that uses **PyTorch and ResNet18** to identify whether an uploaded image contains a cat or a dog.

The project combines a transfer-learning model, image preprocessing, a Gradio interface, and a FastAPI backend to provide predictions through a web application.

<p align="center">
  <a href="https://cat-dog-a883tnsem-jadugar5.vercel.app/">
    <strong>🚀 Try Cat-Dog AI Live</strong>
  </a>
  &nbsp; | &nbsp;
  <a href="https://github.com/kapil-goel952/Cat-Dog-AI">
    <strong>View Source Code</strong>
  </a>
</p>

---

## 🌐 Live Demo

**Try the application:**  
https://cat-dog-a883tnsem-jadugar5.vercel.app/

Upload an image of a cat or dog and let the trained model classify it.

---

## ✨ Features

- **Cat vs Dog Classification** – Predicts whether an image belongs to the cat or dog class.
- **Image Upload** – Upload images through the Gradio image component.
- **Drag and Drop** – Drop image files directly into the upload area.
- **Image Preview** – View the selected image before prediction.
- **Prediction Confidence** – Displays the model's confidence for its predicted class.
- **Class Probabilities** – Shows probability values for both cats and dogs.
- **Pre-trained ResNet18** – Uses transfer learning instead of training an entire CNN from scratch.
- **Web Deployment** – Application is deployed on Vercel using FastAPI and Gradio.

---

## 🧠 Model Overview

The project uses **ResNet18**, a convolutional neural network architecture, with transfer learning for binary image classification.

Instead of training the entire network from scratch, the project uses ImageNet-pretrained weights as a starting point and adapts the classifier for two categories:

- Cats
- Dogs

### Model Configuration

| Configuration | Value |
|---|---|
| Architecture | ResNet18 |
| Framework | PyTorch |
| Input image size | 224 × 224 |
| Input channels | RGB (3) |
| Output classes | 2 |
| Training device | CPU |
| Optimizer | Adam |
| Loss function | CrossEntropyLoss |
| Training epochs | 12 |
| Batch size | 8 |

### Transfer Learning Approach

The training process follows these steps:

1. Load ResNet18 with ImageNet-pretrained weights.
2. Freeze the initial feature-extraction layers.
3. Unfreeze the final ResNet18 layer (`layer4`).
4. Replace the original classification layer with a new two-class classifier.
5. Train the final feature-extraction layer and classifier on cat and dog images.
6. Save the checkpoint whenever validation accuracy improves.

The classifier also uses dropout to help reduce overfitting.

---

## ⚙️ How It Works

The application follows this prediction pipeline:

```text
          User
           |
           v
      Upload Image
           |
           v
      Gradio Interface
           |
           v
     Image Preprocessing
           |
           v
       ResNet18 Model
           |
           v
     Classification
           |
           v
     Prediction Output
           |
     +-----+-----+
     |           |
     v           v
    Cat         Dog
     |           |
     +-----+-----+
           |
           v
    Confidence and
    Class Probabilities
           |
           v
       User Interface
```

### Prediction Process

1. The user uploads an image.
2. The image is converted into RGB format.
3. The image is resized to 224 × 224 pixels.
4. The image is converted into a PyTorch tensor.
5. ImageNet normalization is applied.
6. The processed image is passed to ResNet18.
7. The model produces two output scores.
8. Softmax converts the scores into class probabilities.
9. The predicted class and confidence are returned to the interface.

---

## 📊 Dataset

The project uses the **Microsoft Cats and Dogs Image Dataset**, originally distributed through the Kaggle Cats vs Dogs image collection.

Original archive:

`kagglecatsanddogs_5340.zip`

Dataset source:

https://www.microsoft.com/en-us/download/details.aspx?id=54765

### Dataset Distribution

A subset of valid images is selected for training and validation.

| Category | Training Images | Validation Images |
|---|---:|---:|
| Cats | 1,000 | 500 |
| Dogs | 1,000 | 500 |
| **Total** | **2,000** | **1,000** |

Damaged or unreadable images are excluded during dataset preparation.

The original dataset and prepared image folders are not stored in this repository.

For detailed dataset instructions, see [DATASET.md](DATASET.md).

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Deep learning framework |
| TorchVision | ResNet18 and image transformations |
| Gradio | Interactive web interface |
| FastAPI | Application backend |
| Pillow (PIL) | Image processing |
| NumPy | Numerical operations |
| Uvicorn | ASGI application server |
| Vercel | Cloud deployment |
| Git & GitHub | Version control and source code hosting |

---

## 📁 Project Structure

```text
Cat-Dog-AI/
│
├── models/
│   └── catdog_resnet18_best.pth
│
├── src/
│   ├── model.py
│   ├── train.py
│   ├── predict.py
│   └── prepare_dataset.py
│
├── app.py
│
├── requirements.txt
├── requirements-dev.txt
├── .python-version
├── uv.toml
├── vercel.json
├── DATASET.md
├── .gitignore
└── README.md
```

### Important Files

| File | Description |
|---|---|
| `app.py` | Creates the Gradio interface and mounts it onto FastAPI. |
| `src/model.py` | Defines the ResNet18-based classification model. |
| `src/train.py` | Handles model training and validation. |
| `src/predict.py` | Loads the trained checkpoint, preprocesses images and performs predictions. |
| `src/prepare_dataset.py` | Validates, selects and organizes dataset images. |
| `models/catdog_resnet18_best.pth` | Stores the best trained model checkpoint. |
| `requirements.txt` | Contains application dependencies. |
| `requirements-dev.txt` | Includes additional development and training dependencies. |
| `vercel.json` | Contains Vercel deployment configuration. |
| `uv.toml` | Configures Python dependency resolution. |

---

## 🚀 Getting Started

Follow these steps to run the project locally.

### 1. Clone the repository

```bash
git clone https://github.com/kapil-goel952/Cat-Dog-AI.git

cd Cat-Dog-AI
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment.

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

**Windows CMD:**

```cmd
.venv\Scripts\activate.bat
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 3. Install dependencies

The project uses CPU-only PyTorch packages.

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```

For additional training and development dependencies:

```bash
pip install -r requirements-dev.txt
```

### 4. Run the web application

Start the FastAPI application using Uvicorn:

```bash
python -m uvicorn app:app --reload --port 8000
```

Open your browser:

http://127.0.0.1:8000

You can now upload an image and test the classifier.

---

## 🏋️ Training the Model

The repository includes scripts for preparing the dataset and training the model.

Training requires the original dataset, which is not included in the repository.

### 1. Prepare the raw dataset

Download and extract the Microsoft Cats and Dogs dataset.

Organize the extracted images as follows:

```text
Cat-Dog-AI/
│
└── raw_dataset/
    └── PetImages/
        ├── Cat/
        └── Dog/
```

### 2. Prepare training and validation folders

Run:

```bash
python src/prepare_dataset.py
```

This script:

- Checks whether images can be opened.
- Skips invalid images.
- Selects 1,000 training images per class.
- Selects 500 validation images per class.
- Copies the selected images into the prepared dataset folders.

The resulting structure is:

```text
dataset/
│
├── train/
│   ├── cats/
│   └── dogs/
│
└── validation/
    ├── cats/
    └── dogs/
```

### 3. Train the model

Run:

```bash
python src/train.py
```

The training script:

- Loads the training and validation datasets.
- Applies image transformations and data augmentation.
- Loads ImageNet-pretrained ResNet18 weights.
- Trains the final feature-extraction block and classification head.
- Calculates training and validation loss and accuracy.
- Saves the checkpoint when validation accuracy improves.

The best checkpoint is saved as:

```text
models/catdog_resnet18_best.pth
```

---

## ☁️ Deployment

The application is deployed using **Vercel**.

The deployment uses:

- FastAPI as the application backend.
- Gradio as the user interface.
- PyTorch CPU dependencies for model inference.
- A saved model checkpoint for predictions.
- Vercel's Python runtime and Large Functions support.

The FastAPI application exports a top-level `app` object, which allows Vercel to recognize the Python application entry point.

Live application:

https://cat-dog-a883tnsem-jadugar5.vercel.app/

---

## ⚠️ Important Notes

- The trained model checkpoint is required for prediction.
- The original training dataset is not included in the repository.
- Training and inference can run on a CPU.
- Training requires the prepared dataset folders.
- Running the deployed application does not require downloading the training dataset.
- The model is designed for binary cat-versus-dog classification, not general-purpose animal recognition.
- Prediction confidence is a model probability, not a guarantee that a prediction is correct.

---

## 🤝 Development & Learning

This project was developed as a hands-on learning experience in:

- Deep learning and computer vision.
- PyTorch model development.
- Transfer learning with ResNet18.
- Image preprocessing and classification.
- Building Python-based web applications.
- Connecting machine learning models to web interfaces.
- Deploying Python applications on cloud platforms.
- Debugging dependency and deployment issues.

Some parts of the implementation were developed with AI assistance. The project also involved hands-on experimentation, code modification, debugging, local testing and deployment work to understand how the different components fit together.

---

## 🔮 Future Improvements

- Improve model accuracy through further experimentation.
- Add more comprehensive model evaluation.
- Improve prediction result visualization.
- Add better handling of unsupported or unrelated images.
- Improve the user interface and user experience.
- Add automated tests for the prediction pipeline.

---

## 👨‍💻 Author

**Kapil Goel**

GitHub: https://github.com/kapil-goel952/

Project: https://github.com/kapil-goel952/Cat-Dog-AI

---

⭐ If you find this project interesting, consider giving the repository a star!
