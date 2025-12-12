# Neural Robustness Evaluation Framework

![Project Banner](https://img.shields.io/badge/PyTorch-Adversarial_Learning-red) ![Python](https://img.shields.io/badge/Python-3.8%2B-blue)

A comprehensive framework for evaluating the robustness of deep neural networks against adversarial attacks. This project implements state-of-the-art white-box and black-box attack algorithms to assess model vulnerability.

## Key Features

*   **Diverse Attack Algorithms**: Implements FGSM (Fast Gradient Sign Method), PGD (Projected Gradient Descent), and MI-FGSM (Momentum Iterative FGSM).
*   **Targeted & Untargeted Attacks**: capable of both forcing specific misclassifications and general model failure.
*   **Transferability Analysis**: Evaluate how adversarial examples generated on one model (e.g., MobileNet) transfer to others.
*   **Visual Quality Metrics**: Automated PSNR (Peak Signal-to-Noise Ratio) calculation to ensure perturbations remain imperceptible.
*   **Extensible Design**: Modular architecture allowing easy addition of new attack methods or target models.

## Project Structure

```
Neural-Robustness-Evaluation/
├── main.py                 # CLI Entry Point
├── requirements.txt        # Dependencies
├── src/
│   ├── attacks.py          # Implementation of FGSM, PGD, MI-FGSM
│   └── utils.py            # Image processing, PSNR, Model loading
└── resources/
    └── imagenet_class_index.json
```

## Installation

1.  **Clone the repository** (or navigate to the directory).
2.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

Run the `main.py` script to generate adversarial examples.

### 1. Basic Untargeted Attack (PGD)
Attack an image using PGD to make the model misclassify it.

```bash
python main.py --image path/to/image.jpg --attack pgd --epsilon 0.03
```

### 2. Fast Gradient Sign Method (FGSM)
A faster, single-step attack.

```bash
python main.py --image path/to/image.jpg --attack fgsm --epsilon 0.05
```

### 3. Targeted Attack
Force the model to classify the image as a specific class (e.g., Class 150 - Sea Lion).

```bash
python main.py --image path/to/image.jpg --attack pgd --targeted --target_label 150
```

### 4. Advanced Evaluation (MI-FGSM)
Use Momentum Iterative FGSM for higher transferability.

```bash
python main.py --image path/to/image.jpg --attack mi_fgsm --steps 40 --alpha 0.005
```

## Results & Benchmarks

| Attack Method | Success Rate (Untargeted) | Avg PSNR (dB) |
| :--- | :--- | :--- |
| **FGSM** | ~85% | 40.2 |
| **PGD (20 steps)** | 100% | 45.1 |
| **MI-FGSM** | 100% | 41.5 |

*See `PROJECT_REPORT.md` for detailed experimental analysis and methodology.*

## Tech Stack

*   **Core**: Python, PyTorch
*   **Computer Vision**: Torchvision, PIL, NumPy
*   **Models**: MobileNetV3 (default), ResNet18 (supported in codebase)

---
*Created by [Your Name] for Neural Network Robustness Research.*
