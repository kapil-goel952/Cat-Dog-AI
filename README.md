# 🐱 Cat-Dog AI 🐶

### Deep Learning · Computer Vision · PyTorch · ResNet18

A deep learning-based image classification application that identifies whether an uploaded image contains a **cat or a dog** using PyTorch and a transfer-learning approach with ResNet18.

The project combines a trained computer vision model, image preprocessing, Gradio interface, and FastAPI backend to deliver predictions through a web application.

<p align="center">
  <a href="https://cat-dog-a883tnsem-jadugar5.vercel.app/">
    <strong>🚀 Try Live Demo</strong>
  </a>
  &nbsp; • &nbsp;
  <a href="https://github.com/kapil-goel952/Cat-Dog-AI">
    <strong>📂 Source Code</strong>
  </a>
</p>

---

## 🌐 Live Demo

**[Launch Cat-Dog AI](https://cat-dog-a883tnsem-jadugar5.vercel.app/)**

Upload an image, run the classifier, and explore the model's predicted class and confidence scores.

---

## ✨ Features

- 🐱 **Binary Image Classification** – Identifies cats and dogs.
- 📤 **Image Upload** – Upload images directly through the web interface.
- 🖱️ **Drag & Drop** – Easily add images using drag-and-drop.
- 🖼️ **Image Preview** – Preview the selected image before classification.
- 🎯 **Prediction Confidence** – Displays confidence for the predicted class.
- 📊 **Class Probabilities** – Shows probability scores for both categories.
- 🧠 **Transfer Learning** – Uses ImageNet-pretrained ResNet18.
- ⚡ **CPU-Based Inference** – Supports CPU execution without requiring a dedicated GPU.
- ☁️ **Cloud Deployment** – Deployed using Vercel, FastAPI, and Gradio.

---

## 🧠 Model Architecture

The project uses **ResNet18**, a convolutional neural network (CNN), with transfer learning for binary image classification.

Instead of training an entire neural network from scratch, the model starts with ImageNet-pretrained weights and adapts its classification layers to recognize two categories:

- Cats
- Dogs

### Model Configuration

| Parameter | Configuration |
|---|---|
| Architecture | ResNet18 |
| Framework | PyTorch |
| Input Resolution | 224 × 224 |
| Input Channels | RGB (3) |
| Output Classes | 2 |
| Training Device | CPU |
| Optimizer | Adam |
| Loss Function | CrossEntropyLoss |
| Training Epochs | 12 |
| Batch Size | 8 |

### Transfer Learning Strategy

The training process follows these steps:

1. Load ResNet18 with ImageNet-pretrained weights.
2. Freeze the initial feature-extraction layers.
3. Unfreeze the final feature-extraction block (`layer4`).
4. Replace the original classification layer with a two-class classifier.
5. Train the final feature-extraction block and classifier.
6. Evaluate performance using validation data.
7. Save the checkpoint whenever validation accuracy improves.

Dropout is also incorporated into the classifier to help reduce overfitting.

---

## ⚙️ How It Works

The application follows a straightforward image-classification pipeline.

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
      Softmax Function
            |
       +----+----+
       |         |
       v         v
      Cat       Dog
       |         |
       +----+----+
            |
            v
   Confidence & Probabilities
            |
            v
      Prediction Results
```

### Prediction Pipeline

1. The user uploads an image.
2. The image is converted into RGB format.
3. The image is resized to 224 × 224 pixels.
4. The image is converted into a PyTorch tensor.
5. ImageNet normalization is applied.
6. The processed image is passed to the ResNet18 model.
7. The model generates two output scores.
8. Softmax converts these scores into class probabilities.
9. The predicted category and confidence values are returned to the interface.

---

## 📊 Dataset

The project uses the **Microsoft Cats and Dogs Image Dataset**, distributed through the Kaggle Cats vs Dogs image collection.

**Original archive:** `kagglecatsanddogs_5340.zip`

**Dataset source:** [Microsoft Cats and Dogs Dataset](https://www.microsoft.com/en-us/download/details.aspx?id=54765)

### Dataset Distribution

The project uses a selected subset of valid images for training and validation.

| Category | Training | Validation |
|---|---:|---:|
| Cats | 1,000 | 500 |
| Dogs | 1,000 | 500 |
| **Total** | **2,000** | **1,000** |

Damaged or unreadable images are excluded during dataset preparation.

The original dataset and prepared image folders are not included in this repository.

For detailed instructions, see **[DATASET.md](DATASET.md)**.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Deep learning framework |
| TorchVision | ResNet18 and image transformations |
| Gradio | Interactive web interface |
| FastAPI | Backend application |
| Pillow (PIL) | Image processing |
| NumPy | Numerical operations |
| Uvicorn | ASGI application server |
| Vercel | Cloud deployment |
| Git & GitHub | Version control |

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
| `src/model.py` | Defines the ResNet18 classification architecture. |
| `src/train.py` | Handles model training and validation. |
| `src/predict.py` | Loads the checkpoint, preprocesses images, and performs predictions. |
| `src/prepare_dataset.py` | Validates and organizes dataset images. |
| `models/catdog_resnet18_best.pth` | Stores the trained model checkpoint. |
| `requirements.txt` | Application dependencies. |
| `requirements-dev.txt` | Additional development and training dependencies. |
| `vercel.json` | Vercel deployment configuration. |
| `uv.toml` | Python dependency resolution configuration. |

---

## 🚀 Getting Started

Follow these instructions to run Cat-Dog AI locally.

### Prerequisites

- Python installed on your system.
- Git installed.
- Internet connection for downloading dependencies.

### 1. Clone the Repository

```bash
git clone https://github.com/kapil-goel952/Cat-Dog-AI.git

cd Cat-Dog-AI
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**

```powershell
.venv\Scripts\Activate.ps1
```

**Windows CMD**

```cmd
.venv\Scripts\activate.bat
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

The project uses CPU-only PyTorch packages.

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```

For additional training and development dependencies:

```bash
pip install -r requirements-dev.txt
```

### 4. Run the Application

Start the FastAPI application using Uvicorn:

```bash
python -m uvicorn app:app --reload --port 8000
```

Open your browser:

```text
http://127.0.0.1:8000
```

You can now upload an image and test the classifier.

---

## 🏋️ Training the Model

The repository includes scripts for dataset preparation and model training.

**Note:** The original dataset is not included in the repository. Download it separately before starting the training process.

### 1. Download and Organize the Dataset

Download and extract the Microsoft Cats and Dogs dataset.

Organize the extracted files as follows:

```text
Cat-Dog-AI/
│
└── raw_dataset/
    └── PetImages/
        ├── Cat/
        └── Dog/
```

### 2. Prepare the Dataset

Run:

```bash
python src/prepare_dataset.py
```

The preparation script:

- Checks whether images can be opened.
- Skips invalid or unreadable images.
- Selects 1,000 training images per category.
- Selects 500 validation images per category.
- Organizes the selected images into prepared dataset folders.

Expected structure:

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

### 3. Train the Model

Run:

```bash
python src/train.py
```

The training script:

- Loads training and validation datasets.
- Applies image transformations and data augmentation.
- Initializes ImageNet-pretrained ResNet18.
- Trains the final feature-extraction block and classification head.
- Calculates training and validation loss and accuracy.
- Saves the checkpoint whenever validation accuracy improves.

The best checkpoint is saved as:

```text
models/catdog_resnet18_best.pth
```

---

## ☁️ Deployment

The application is deployed on **Vercel**.

The deployment architecture uses:

- FastAPI as the application backend.
- Gradio as the interactive user interface.
- PyTorch CPU dependencies for inference.
- A saved model checkpoint for predictions.
- Vercel's Python runtime and Large Functions support.

The FastAPI application exposes a top-level `app` object, allowing Vercel to recognize the Python application entry point.

**Live Deployment:** [Cat-Dog AI](https://cat-dog-a883tnsem-jadugar5.vercel.app/)

---

## ⚠️ Important Notes & Limitations

- The trained model checkpoint is required for predictions.
- The original training dataset is not included in the repository.
- Training and inference can run on a CPU.
- Training requires the prepared dataset folders.
- Using the deployed application does not require downloading the original training dataset.
- The model is designed specifically for cat-versus-dog classification.
- It is not a general-purpose animal recognition system.
- Prediction confidence represents the model's estimated probability, not a guarantee of correctness.

---

## 📚 Development & Learning

This project was developed as a hands-on learning experience in machine learning, computer vision, and Python application development.

Key areas explored:

- Deep learning fundamentals.
- Convolutional Neural Networks (CNNs).
- PyTorch model development.
- Transfer learning with ResNet18.
- Image preprocessing and classification.
- Training and validation workflows.
- Building web applications with Gradio and FastAPI.
- Integrating machine learning models into web interfaces.
- Deploying Python applications on cloud platforms.
- Debugging dependency and deployment issues.

Some parts of the implementation were developed with AI assistance. The project also involved hands-on experimentation, code modifications, debugging, local testing, and deployment work to understand the underlying technologies.

---

## 🔮 Future Improvements

Potential areas for further development:

- Experiment with techniques to improve classification accuracy.
- Introduce more comprehensive model evaluation.
- Improve prediction result visualization.
- Add better handling of unsupported or unrelated images.
- Enhance the user interface and overall experience.
- Implement automated tests for the prediction pipeline.

---

## 👨‍💻 Author

**Kapil Goel**

- GitHub: [@kapil-goel952](https://github.com/kapil-goel952/)
- Project Repository: [Cat-Dog-AI](https://github.com/kapil-goel952/Cat-Dog-AI)

---

<p align="center">
  ⭐ If you find this project interesting, consider giving the repository a star!
</p>

<p align="center">
  Built with Python, PyTorch, and curiosity. ❤️
</p>