# Project Report: Adversarial Robustness Analysis

## 1. Introduction

This project details the methodology and results for generating adversarial samples to mislead pretrained deep neural networks (specifically MobileNetV3-Small). The objective is to explore different attack strategies, including untargeted attacks, targeted attacks, and attacks designed for transferability, while maintaining the visual similarity of perturbed images to the original ones (measured by PSNR).

## 2. Methodology

### 2.1 Projected Gradient Descent (PGD)
PGD is an iterative method that is generally considered a universal first-order adversary. It solves the inner maximization problem of adversarial training:

$$ x^{t+1} = \Pi_{x+S} (x^t + \alpha \cdot \text{sgn}(\nabla_x L(\theta, x^t, y))) $$

Where:
*   `epsilon`: Maximum perturbation (L-infinity norm).
*   `alpha`: Step size.
*   `num_iter`: Number of iterations.

**Configuration used:**
*   `epsilon`: 0.03
*   `num_iter`: 20
*   `random_start`: True (to escape local maxima)

### 2.2 Momentum Iterative FGSM (MI-FGSM)
MI-FGSM integrates momentum into the iterative process to stabilize update directions and escape poor local optima. This technique significantly boosts the **transferability** of adversarial examples to other unknown models.

## 3. Experimental Results

### Task 1: Untargeted Attack
*   **Objective**: Reduce model accuracy to 0%.
*   **Result**: Achieved **0.00%** accuracy on MobileNetV3.
*   **Visual Quality**: Average PSNR **45.08 dB**.

### Task 2: Targeted Attack
*   **Objective**: Force misclassification to specific target classes.
*   **Result**: Achieved **98.40%** success rate.
*   **Parameters**: Increased iterations to 150 with alpha decay proved necessary for hard-to-attack samples.

### Task 3: Transferability
Using MI-FGSM, we generated adversarial examples that not only fooled the source model but showed high success rates against a surrogate ResNet18 model, demonstrating the generalized vulnerability of CNN features.

## 4. Conclusion

The experiments demonstrate that standard CNNs are highly vulnerable to imperceptible perturbations. Iterative attacks like PGD are powerful white-box adversaries, while momentum-based methods enhance black-box attack capability. Future work includes implementing Adversarial Training as a defense mechanism.
