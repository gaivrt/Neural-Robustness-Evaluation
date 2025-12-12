# utils.py
import torch
import torchvision.transforms as T
import torchvision.models as models
from PIL import Image
import numpy as np
import os
import math
from typing import Tuple, Optional, Union, List
from tqdm import tqdm

# --- Constants ---
IMAGENET_MEAN: List[float] = [0.485, 0.456, 0.406]
IMAGENET_STD: List[float] = [0.229, 0.224, 0.225]

# --- Device Configuration ---
def get_device() -> torch.device:
    """
    Determines and returns the appropriate PyTorch device (CUDA if available, otherwise CPU).

    Returns:
        torch.device: The selected PyTorch device.
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Image Preprocessing and Handling ---
def get_imagenet_preprocessing() -> T.Compose:
    """
    Returns the standard ImageNet preprocessing transform pipeline.
    The output image is a PyTorch tensor, normalized according to ImageNet statistics.

    Returns:
        T.Compose: A torchvision transform pipeline.
    """
    return T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(), # Converts PIL Image (H x W x C) [0, 255] to Tensor (C x H x W) [0.0, 1.0]
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

def denormalize_image(tensor_image: torch.Tensor) -> torch.Tensor:
    """
    Reverses the ImageNet normalization on a tensor image.
    The output tensor will have values approximately in the [0, 1] range.

    Args:
        tensor_image (torch.Tensor): A normalized image tensor (C x H x W).

    Returns:
        torch.Tensor: A denormalized image tensor, clamped to [0, 1].
    """
    if tensor_image.ndim == 4: # If batched, denormalize the first image
        tensor_image = tensor_image.squeeze(0)
    if tensor_image.ndim != 3:
        raise ValueError(f"Input tensor_image should have 3 dimensions (C,H,W), got {tensor_image.ndim}")

    mean = torch.tensor(IMAGENET_MEAN, device=tensor_image.device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=tensor_image.device).view(3, 1, 1)
    denormalized_image = tensor_image * std + mean
    return torch.clamp(denormalized_image, 0.0, 1.0)

def load_image_for_model_and_psnr(image_path: str,
                                  preprocess_transform: T.Compose
                                 ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Loads an image from a file path, returning both the preprocessed tensor for the model
    and a [0,1] tensor version of the original image (resized and cropped) for PSNR calculation.

    Args:
        image_path (str): Path to the image file.
        preprocess_transform (T.Compose): Preprocessing transform for the model input.

    Returns:
        Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
            - model_input_tensor: Preprocessed tensor for the model (normalized, batched [1, C, H, W]).
            - original_01_tensor_resized: Original image, resized to 224x224, as a tensor scaled to [0,1] (unbatched [C, H, W]).
            Returns (None, None) if loading fails.
    """
    try:
        pil_image = Image.open(image_path).convert('RGB')
        model_input_tensor = preprocess_transform(pil_image).unsqueeze(0) # Add batch dim

        # For PSNR, apply resize and crop to the PIL image first, then convert to [0,1] tensor
        # This ensures it matches the dimensions of the perturbed image.
        psnr_preprocess = T.Compose([
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor() # Scales PIL Image [0,255] HWC to Tensor [0,1] CHW
        ])
        original_01_tensor_resized = psnr_preprocess(pil_image)
        return model_input_tensor, original_01_tensor_resized
    except IOError:
        tqdm.write(f"Error: Cannot load image at {image_path}")
        return None, None
    except Exception as e:
        tqdm.write(f"An unexpected error occurred while loading {image_path}: {e}")
        return None, None


def save_image_tensor(tensor_image_01: torch.Tensor, output_path: str) -> None:
    """
    Saves a PyTorch tensor image (assumed to be in [0,1] range, C x H x W) to a file.

    Args:
        tensor_image_01 (torch.Tensor): Image tensor to save, values in [0,1].
                                        Shape should be (C, H, W). If batched (B, C, H, W), takes the first.
        output_path (str): Path to save the image (e.g., "output/image.png").
    """
    if not isinstance(tensor_image_01, torch.Tensor):
        raise TypeError(f"Expected tensor_image_01 to be a torch.Tensor, got {type(tensor_image_01)}")

    if tensor_image_01.ndim == 4: # Batched
        tensor_image_01 = tensor_image_01.squeeze(0)
    
    if tensor_image_01.ndim != 3:
        raise ValueError(f"Input tensor_image_01 should have 3 dimensions (C,H,W) after unbatching, got {tensor_image_01.ndim}")

    # Ensure output directory exists
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir): # Check if output_dir is not empty
        os.makedirs(output_dir, exist_ok=True)

    # Convert to PIL Image and save
    # Ensure tensor is on CPU and detach from graph
    image_to_save = T.ToPILImage()(tensor_image_01.cpu().detach())
    try:
        image_to_save.save(output_path)
    except IOError as e:
        tqdm.write(f"Error: Cannot save image to {output_path}. Reason: {e}")
    except Exception as e:
        tqdm.write(f"An unexpected error occurred while saving {output_path}: {e}")


# --- Model Loading ---
def get_mobilenet_v3_small(pretrained: bool = True) -> models.MobileNetV3:
    """
    Loads the MobileNetV3-Small model, optionally with pretrained ImageNet weights.
    Sets the model to evaluation mode.

    Args:
        pretrained (bool): If True, loads pretrained weights. Defaults to True.

    Returns:
        models.MobileNetV3: The MobileNetV3-Small model.
    """
    weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.mobilenet_v3_small(weights=weights)
    model.eval()
    return model

# --- Evaluation Metrics ---
def calculate_psnr(img1_tensor_01: torch.Tensor,
                   img2_tensor_01: torch.Tensor,
                   max_pixel_value: float = 1.0) -> float:
    """
    Calculates the Peak Signal-to-Noise Ratio (PSNR) between two image tensors.
    Both input tensors are expected to be in the range [0, max_pixel_value].

    Args:
        img1_tensor_01 (torch.Tensor): First image tensor (e.g., original, values in [0,1]).
        img2_tensor_01 (torch.Tensor): Second image tensor (e.g., adversarial, values in [0,1]).
        max_pixel_value (float): Maximum possible pixel value of the images (e.g., 1.0 for [0,1] range).

    Returns:
        float: PSNR value in dB. Returns float('inf') if images are identical.
    
    Raises:
        ValueError: If input images do not have the same dimensions.
    """
    if img1_tensor_01.shape != img2_tensor_01.shape:
        raise ValueError(f"Input images must have the same dimensions. "
                         f"Got {img1_tensor_01.shape} and {img2_tensor_01.shape}")

    # Ensure tensors are on the same device for comparison
    device = img1_tensor_01.device
    img2_tensor_01 = img2_tensor_01.to(device)

    mse = torch.mean((img1_tensor_01.float() - img2_tensor_01.float()) ** 2)
    if mse.item() == 0:
        return float('inf')

    psnr = 20 * math.log10(max_pixel_value / math.sqrt(mse.item()))
    return psnr

# --- Data Utilities ---
def get_imagenet_class_label(image_path: str) -> Optional[int]:
    """
    Extracts the ImageNet class label from the image path, assuming
    the directory structure '.../DATA_DIR/<class_label>/image_name.JPEG'.

    Args:
        image_path (str): Path to the image.

    Returns:
        Optional[int]: The class label if found, otherwise None.
    """
    try:
        # Example: "subval/0/image.JPEG" -> "0"
        class_label_str = os.path.basename(os.path.dirname(image_path))
        return int(class_label_str)
    except ValueError:
        tqdm.write(f"Warning: Could not parse class label from path {image_path}. "
                   f"Expected parent folder name to be an integer.")
        return None
    except Exception as e:
        tqdm.write(f"Warning: An error occurred while extracting class label from {image_path}: {e}")
        return None

def list_image_files(data_dir: str) -> List[str]:
    """
    Lists all image files (jpg, jpeg, png) recursively within the data_dir.

    Args:
        data_dir (str): The root directory to search for images.

    Returns:
        List[str]: A list of absolute paths to image files.
    """
    image_paths = []
    for root, _, files in os.walk(data_dir):
        for file_name in files:
            if file_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_paths.append(os.path.join(root, file_name))
    if not image_paths:
        tqdm.write(f"Warning: No image files found in {data_dir}")
    return sorted(image_paths) 