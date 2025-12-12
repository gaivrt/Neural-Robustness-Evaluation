import argparse
import torch
import torch.nn as nn
import os
import sys
from PIL import Image

# Add current directory to sys.path to allow imports from src
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src import utils
from src import attacks

def main():
    parser = argparse.ArgumentParser(description="Neural Robustness Evaluation CLI")
    
    # Input/Output
    parser.add_argument("--image", type=str, required=True, help="Path to the input image")
    parser.add_argument("--output", type=str, default="output/adversarial.png", help="Path to save the adversarial image")
    
    # Attack Parameters
    parser.add_argument("--attack", type=str, default="pgd", choices=["pgd", "fgsm", "mi_fgsm"], help="Attack method")
    parser.add_argument("--epsilon", type=float, default=0.03, help="Perturbation magnitude (L-inf norm, normalized space)")
    parser.add_argument("--alpha", type=float, default=0.007, help="Step size for iterative attacks")
    parser.add_argument("--steps", type=int, default=20, help="Number of iterations for PGD/MI-FGSM")
    parser.add_argument("--targeted", action="store_true", help="Perform targeted attack (default: untargeted)")
    parser.add_argument("--target_label", type=int, default=None, help="Target class index for targeted attack")
    
    args = parser.parse_args()
    
    device = utils.get_device()
    print(f"Using device: {device}")
    
    # 1. Load Model (MobileNetV3)
    print("Loading MobileNetV3-Small...")
    model = utils.get_mobilenet_v3_small(pretrained=True).to(device)
    model.eval()
    
    # 2. Load Image
    preprocess = utils.get_imagenet_preprocessing()
    print(f"Loading image: {args.image}")
    model_input, original_01 = utils.load_image_for_model_and_psnr(args.image, preprocess)
    
    if model_input is None:
        print("Failed to load image.")
        return

    model_input = model_input.to(device)
    original_01 = original_01.to(device)
    
    # 3. Determine Label
    # If no label provided, we predict one to use as "ground truth" for untargeted attack
    # For targeted, we need a target label.
    
    with torch.no_grad():
        initial_output = model(model_input)
        pred_prob, pred_label = torch.max(initial_output, 1)
        print(f"Initial Prediction: Class {pred_label.item()} (Conf: {pred_prob.item():.4f})")
        
    if args.targeted:
        if args.target_label is None:
            print("Error: --target_label is required for targeted attacks.")
            return
        label_tensor = torch.tensor([args.target_label], dtype=torch.long, device=device)
        print(f"Targeting Class: {args.target_label}")
    else:
        # Untargeted: use the predicted label as the 'true' label to move away from
        # (Realistically we should use the ground truth, but for arbitrary images we might not know it.
        #  Moving away from the model's current prediction is a standard way to 'break' it.)
        label_tensor = pred_label
        print(f"Untargeted Attack: Maximizing loss for Class {pred_label.item()}")

    loss_fn = nn.CrossEntropyLoss()
    
    # 4. Perform Attack
    print(f"Starting {args.attack.upper()} attack (eps={args.epsilon}, alpha={args.alpha}, steps={args.steps})...")
    
    if args.attack == "pgd":
        adv_params = {
            "model": model,
            "loss_fn": loss_fn,
            "image_normalized": model_input,
            "true_or_original_label": label_tensor,
            "epsilon": args.epsilon,
            "alpha": args.alpha,
            "num_iter": args.steps,
            "device": device,
            "targeted": args.targeted,
            "target_label": label_tensor if args.targeted else None,
            "random_start": True
        }
        adv_image = attacks.pgd_attack(**adv_params)
        
    elif args.attack == "fgsm":
        adv_params = {
            "model": model,
            "loss_fn": loss_fn,
            "image_normalized": model_input,
            "true_label": label_tensor,
            "epsilon": args.epsilon,
            "device": device
        }
        adv_image = attacks.fgsm_attack(**adv_params)
        
    elif args.attack == "mi_fgsm":
        if args.targeted:
            print("Warning: MI-FGSM implementation in attacks.py is currently untargeted only.")
            
        adv_params = {
            "model": model,
            "loss_fn": loss_fn,
            "image_normalized": model_input,
            "true_label": label_tensor,
            "epsilon": args.epsilon,
            "alpha": args.alpha,
            "num_iter": args.steps,
            "decay_factor": 1.0, # Default momentum
            "device": device
        }
        adv_image = attacks.mi_fgsm_attack(**adv_params)
    
    # 5. Evaluate Result
    denorm_adv = utils.denormalize_image(adv_image)
    
    with torch.no_grad():
        final_output = model(adv_image)
        _, final_pred = torch.max(final_output, 1)
        
    print(f"Adversarial Prediction: Class {final_pred.item()}")
    
    if args.targeted:
        success = (final_pred.item() == args.target_label)
        print(f"Attack Success: {success}")
    else:
        success = (final_pred.item() != pred_label.item())
        print(f"Attack Success: {success} (Original: {pred_label.item()} -> New: {final_pred.item()})")
        
    # PSNR
    psnr = utils.calculate_psnr(original_01, denorm_adv)
    print(f"PSNR: {psnr:.2f} dB")
    
    # 6. Save Image
    print(f"Saving adversarial image to {args.output}")
    utils.save_image_tensor(denorm_adv, args.output)

if __name__ == "__main__":
    main()
