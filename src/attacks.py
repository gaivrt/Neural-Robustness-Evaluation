# attacks.py
import torch
import torch.nn as nn # For loss_fn type hint
from typing import Optional, Callable

# Note: The 'utils.py' denormalize_image is not directly used within these attack functions
# as they operate in the normalized space. Denormalization happens *after* the attack.

def fgsm_attack(model: nn.Module,
                loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
                image_normalized: torch.Tensor,
                true_label: torch.Tensor,
                epsilon: float,
                device: torch.device) -> torch.Tensor:
    """
    Performs the Fast Gradient Sign Method (FGSM) untargeted attack.
    This method creates an adversarial example by taking a single step in the
    direction of the sign of the gradient of the loss with respect to the input image.
    The input image is expected to be normalized. The output is also a normalized image.

    Args:
        model (nn.Module): The neural network model to attack.
        loss_fn (Callable): The loss function (e.g., nn.CrossEntropyLoss()).
        image_normalized (torch.Tensor): The original input image tensor, normalized and typically
                                         batched (e.g., [1, C, H, W]). Must have requires_grad=True.
        true_label (torch.Tensor): The true label(s) for the image(s).
        epsilon (float): Perturbation magnitude (L-infinity norm) in the normalized space.
                         Its selection depends on the scale of the normalized input data.
                         For ImageNet normalized data (roughly [-2, 2]), typical values might
                         be equivalent to a few pixels in the [0, 255] range (e.g., 4/255, 8/255
                         when scaled to the normalized range).
        device (torch.device): Device to perform computations on (e.g., 'cuda' or 'cpu').

    Returns:
        torch.Tensor: The perturbed (adversarial) image tensor, in the same normalized space
                      as the input.
    """
    if not image_normalized.requires_grad:
        # This is crucial. Make a clone if the original shouldn't be modified in place,
        # or ensure the caller sets requires_grad=True on the input if it's intended.
        image_normalized = image_normalized.clone().detach().requires_grad_(True)

    # Ensure inputs are on the correct device
    image_normalized = image_normalized.to(device)
    true_label = true_label.to(device)

    # Forward pass
    output = model(image_normalized)
    loss = loss_fn(output, true_label)

    # Zero all existing gradients
    model.zero_grad()

    # Backward pass to compute gradient of loss w.r.t. input image
    loss.backward()

    # Collect the gradient
    # image_normalized.grad will be None if not a leaf tensor or requires_grad=False
    if image_normalized.grad is None:
        raise RuntimeError("Gradient for the input image is None. Ensure image.requires_grad=True.")
    data_grad = image_normalized.grad.data

    # Create the perturbed image using the FGSM formula
    sign_data_grad = data_grad.sign()
    perturbed_image_normalized = image_normalized + epsilon * sign_data_grad

    # The perturbed_image_normalized is still in the normalized space.
    # Clamping to the original data range ([0,1] before normalization) should be done
    # *after* denormalizing this output, or by projecting back into the valid normalized range
    # if the min/max of that range is well-defined and critical during attack.
    # For FGSM, often the epsilon is small enough that the values stay reasonable.
    # Projection is more rigorously handled in PGD.

    return perturbed_image_normalized.detach()


def pgd_attack(model: nn.Module,
               loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
               image_normalized: torch.Tensor,
               true_or_original_label: torch.Tensor, # True for untargeted, original for targeted
               epsilon: float,
               alpha: float,
               num_iter: int,
               device: torch.device,
               targeted: bool = False,
               target_label: Optional[torch.Tensor] = None,
               random_start: bool = True,
               use_alpha_decay: bool = False) -> torch.Tensor:
    """
    Performs the Projected Gradient Descent (PGD) attack.
    Iteratively applies small perturbations and projects the result back into an
    epsilon-ball around the original image (L-infinity norm).
    Operates on normalized images and returns a normalized adversarial image.

    Args:
        model (nn.Module): The model to attack.
        loss_fn (Callable): The loss function.
        image_normalized (torch.Tensor): Original normalized input image (e.g., [1, C, H, W]).
        true_or_original_label (torch.Tensor):
            - For untargeted attack (targeted=False): The true label of the image.
            - For targeted attack (targeted=True): Can be the original label (unused by loss)
                                                   or any placeholder if target_label is provided.
        epsilon (float): Maximum perturbation (L-infinity norm) in normalized space.
        alpha (float): Step size for each iteration in normalized space (alpha < epsilon).
        num_iter (int): Number of PGD iterations.
        device (torch.device): Computation device.
        targeted (bool): If True, performs a targeted attack towards 'target_label'.
                         If False, performs an untargeted attack away from 'true_or_original_label'.
        target_label (Optional[torch.Tensor]): The target label if targeted=True.
        random_start (bool): If True, starts the attack from a random point within the epsilon-ball.
                             This can help escape poor local optima.
        use_alpha_decay (bool): If True, applies alpha decay during each iteration.

    Returns:
        torch.Tensor: The perturbed (adversarial) image tensor, in normalized space.
    """
    # Ensure original image is on device and detached (will be used for projection)
    original_image_normalized = image_normalized.clone().detach().to(device)

    # Initialize the adversarial image
    if random_start:
        # Start from a random point within the epsilon-ball
        random_noise = torch.empty_like(original_image_normalized).uniform_(-epsilon, epsilon)
        perturbed_image_normalized = original_image_normalized + random_noise
        # Ensure the random start is within the valid normalized range if that's a concern,
        # though typically the model handles values outside the strict post-normalization range.
        # If original_image_normalized is e.g. [-2,2], adding uniform noise of +-epsilon
        # might push it slightly further, but usually acceptable for the model.
    else:
        perturbed_image_normalized = original_image_normalized.clone().detach()

    perturbed_image_normalized = perturbed_image_normalized.to(device)

    # Determine the label to use for loss calculation
    if targeted:
        if target_label is None:
            raise ValueError("target_label must be provided for a targeted attack.")
        current_attack_label = target_label.clone().detach().to(device)
    else:
        current_attack_label = true_or_original_label.clone().detach().to(device)

    for i_iter in range(num_iter):
        perturbed_image_normalized.requires_grad = True # Enable gradient computation for current iteration

        # Forward pass
        output = model(perturbed_image_normalized)
        loss = loss_fn(output, current_attack_label)

        # Zero gradients
        model.zero_grad()

        # Backward pass
        loss.backward()

        # Collect gradient - do this before modifying perturbed_image_normalized in no_grad block
        if perturbed_image_normalized.grad is None:
            # This might happen if the image doesn't participate in the graph,
            # or if all paths are cut by detach() or no_grad() too early.
            raise RuntimeError("Gradient for perturbed_image_normalized is None in PGD loop.")
        grad_data = perturbed_image_normalized.grad.data

        with torch.no_grad(): # Operations inside this block should not track gradients
            current_alpha = alpha # Default to fixed alpha
            if use_alpha_decay:
                if num_iter == 1:
                    # current_alpha is already alpha
                    pass
                else:
                    # Linearly decay alpha from its initial value to 0.1 * initial value
                    f = i_iter / (num_iter - 1.0) # f goes from 0 to 1 as i_iter goes from 0 to num_iter-1
                    current_alpha = alpha * (1.0 - 0.9 * f)

            if targeted:
                # For targeted attack, move in the negative gradient direction (minimize loss for target)
                perturbed_image_normalized = perturbed_image_normalized - current_alpha * grad_data.sign()
            else:
                # For untargeted attack, move in the positive gradient direction (maximize loss for true label)
                perturbed_image_normalized = perturbed_image_normalized + current_alpha * grad_data.sign()

            # Projection step: ensure perturbation is within the L-infinity ball around the original image
            eta = perturbed_image_normalized - original_image_normalized
            eta_clamped = torch.clamp(eta, min=-epsilon, max=epsilon)
            perturbed_image_normalized = original_image_normalized + eta_clamped

            # Optional: Clamp the perturbed_image_normalized itself if it needs to stay within
            # a specific range *in the normalized space* (e.g., if ImageNet normalization
            # strictly maps [0,1] to a known min/max in normalized space).
            # However, models are often robust to slight deviations here.
            # The primary constraint is that the *perturbation* (eta) is bounded.
            # If you were to denormalize, clamp to [0,1], and re-normalize each step,
            # that would be a more strict enforcement but computationally heavier.

    return perturbed_image_normalized.detach()


def mi_fgsm_attack(model: nn.Module,
                   loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
                   image_normalized: torch.Tensor,
                   true_label: torch.Tensor, # Always true label for MI-FGSM (untargeted)
                   epsilon: float,
                   alpha: float,
                   num_iter: int,
                   decay_factor: float,
                   device: torch.device) -> torch.Tensor:
    """
    Performs the Momentum Iterative Fast Gradient Sign Method (MI-FGSM) attack.
    This is an untargeted attack that often yields better transferability.
    Operates on normalized images and returns a normalized adversarial image.

    Args:
        model (nn.Module): The model to attack.
        loss_fn (Callable): The loss function.
        image_normalized (torch.Tensor): Original normalized input image.
        true_label (torch.Tensor): True label of the image.
        epsilon (float): Maximum perturbation (L-infinity norm) in normalized space.
        alpha (float): Step size for each iteration in normalized space.
        num_iter (int): Number of iterations.
        decay_factor (float): Momentum decay factor (e.g., 1.0).
        device (torch.device): Computation device.

    Returns:
        torch.Tensor: The perturbed (adversarial) image tensor, in normalized space.
    """
    original_image_normalized = image_normalized.clone().detach().to(device)
    perturbed_image_normalized = image_normalized.clone().detach().to(device)
    momentum = torch.zeros_like(image_normalized, device=device, dtype=torch.float)
    true_label = true_label.to(device)

    for _ in range(num_iter):
        perturbed_image_normalized.requires_grad = True
        output = model(perturbed_image_normalized)
        loss = loss_fn(output, true_label)
        model.zero_grad()
        loss.backward()

        if perturbed_image_normalized.grad is None:
            raise RuntimeError("Gradient for perturbed_image_normalized is None in MI-FGSM loop.")
        grad_data = perturbed_image_normalized.grad.data

        with torch.no_grad():
            # Calculate L1 norm of the gradient for normalization
            # Add a small epsilon to avoid division by zero if gradient is all zeros
            grad_norm_l1 = torch.norm(grad_data.flatten(1), p=1, dim=1, keepdim=True) + 1e-12
            # Reshape grad_norm_l1 to be broadcastable with grad_data
            grad_norm_l1 = grad_norm_l1.view(-1, 1, 1, 1) # Assuming BxCxHxW for grad_data

            # Update momentum: g_{i+1} = mu * g_i + grad_L1_normalized
            momentum = decay_factor * momentum + grad_data / grad_norm_l1

            # Update image: x_adv_{i+1} = x_adv_i + alpha * sign(g_{i+1})
            perturbed_image_normalized = perturbed_image_normalized + alpha * momentum.sign()

            # Projection step
            eta = perturbed_image_normalized - original_image_normalized
            eta_clamped = torch.clamp(eta, min=-epsilon, max=epsilon)
            perturbed_image_normalized = original_image_normalized + eta_clamped

    return perturbed_image_normalized.detach()

# --- Placeholder for Task 4 advanced attack ---
def task4_custom_attack(
    main_model: nn.Module,          # e.g., MobileNetV3-Small
    surrogate_model: nn.Module,     # e.g., ResNet18
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    image_normalized: torch.Tensor, # 原始的、归一化的图像
    true_label: torch.Tensor,       # 真实的标签
    # --- 参数用于攻击代理模型 ---
    epsilon_surrogate: float,
    alpha_surrogate: float,
    num_iter_surrogate: int,
    # --- 参数用于校正主模型 (如果主模型初始分类错误) ---
    alpha_main_correct: float,   # 校正主模型时的步长
    num_iter_main_correct: int,  # 校正主模型的最大迭代次数
    device: torch.device,
    surrogate_attack_random_start: bool = True # New parameter
) -> torch.Tensor:
    """
    Task 4 定制攻击:
    1. 攻击代理模型使其错误分类。
    2. 如果主模型因此也错误分类，则尝试校正主模型，同时保持对代理模型的对抗性。
    扰动始终被约束在原始图像的 epsilon_surrogate L-inf 球内。
    """
    # print(f"\nStarting task4_custom_attack for image. True label: {true_label.item()}")
    # print(f"  Surrogate attack params: eps={epsilon_surrogate}, alpha={alpha_surrogate}, iter={num_iter_surrogate}")
    # print(f"  Main correct params: alpha={alpha_main_correct}, iter={num_iter_main_correct}")

    original_image_for_projection = image_normalized.clone().detach().to(device)

    # --- 阶段一: 攻击代理模型 ---
    adv_img_stage1 = pgd_attack(
        model=surrogate_model,
        loss_fn=loss_fn,
        image_normalized=image_normalized, # 从原始图像开始攻击代理
        true_or_original_label=true_label, # 非定向攻击代理模型 (目标是让代理模型对真实标签的loss变大)
        epsilon=epsilon_surrogate,
        alpha=alpha_surrogate,
        num_iter=num_iter_surrogate,
        device=device,
        targeted=False, # 非定向攻击代理
        random_start=surrogate_attack_random_start # Use the new parameter
    )

    final_adv_image = adv_img_stage1.clone().detach()

    # --- 阶段二: 校正主模型 (如果需要) ---
    main_model_initially_correct = False
    with torch.no_grad():
        main_model_output_after_stage1 = main_model(final_adv_image)
        _, main_model_pred_after_stage1 = torch.max(main_model_output_after_stage1, 1)
        if main_model_pred_after_stage1.item() == true_label.item():
            main_model_initially_correct = True
            # print(f"  Task4: Main model correct after surrogate attack. True: {true_label.item()}, Pred: {main_model_pred_after_stage1.item()}")

    if not main_model_initially_correct:
        # print(f"  Task4: Main model INCORRECT after surrogate attack. True: {true_label.item()}, Pred: {main_model_pred_after_stage1.item()}. Starting correction.")
        for i_correct in range(num_iter_main_correct):
            final_adv_image.requires_grad = True
            main_model_output = main_model(final_adv_image)
            # 我们希望主模型正确分类，所以要最小化其在真实标签上的损失
            correction_loss = loss_fn(main_model_output, true_label)

            main_model.zero_grad()
            if final_adv_image.grad is not None:
                final_adv_image.grad.data.zero_() # 清空旧梯度更安全
            
            correction_loss.backward()

            if final_adv_image.grad is None:
                # print(f"  Task4: Correction iter {i_correct+1}: Grad is None. Stopping correction.")
                break

            with torch.no_grad():
                # Implement linear decay for alpha_main_correct
                current_step_alpha_main_correct = alpha_main_correct
                if num_iter_main_correct > 1:
                    f_correct = i_correct / (num_iter_main_correct - 1.0)
                    current_step_alpha_main_correct = alpha_main_correct * (1.0 - 0.9 * f_correct)
                
                # 沿损失减小的方向更新图像 (即梯度符号的反方向)
                final_adv_image = final_adv_image - current_step_alpha_main_correct * final_adv_image.grad.sign()

                # 关键: 将扰动投影回相对于 *原始图像* 的 epsilon_surrogate L-inf 球内
                eta = final_adv_image - original_image_for_projection # 总扰动
                eta_clamped = torch.clamp(eta, min=-epsilon_surrogate, max=epsilon_surrogate)
                final_adv_image = original_image_for_projection + eta_clamped
            
            # 检查校正后的主模型预测
            with torch.no_grad():
                main_model_output_check = main_model(final_adv_image)
                _, main_model_pred_check = torch.max(main_model_output_check, 1)
                if main_model_pred_check.item() == true_label.item():
                    # print(f"  Task4: Correction iter {i_correct+1}: Main model corrected. Pred: {main_model_pred_check.item()}")
                    break # 校正成功
        # else: # 如果循环正常结束 (没有break)
            # if not main_model_initially_correct: # 只有在尝试过校正时才打印
                # main_pred_after_correction = 'Unknown'
                # with torch.no_grad():
                    # main_model_output_final_check = main_model(final_adv_image)
                    # _, main_pred_after_correction = torch.max(main_model_output_final_check, 1)
                    # main_pred_after_correction = main_pred_after_correction.item()
                # print(f"  Task4: Max correction iters ({num_iter_main_correct}) reached. Final main pred: {main_pred_after_correction}")
    
    # DEBUGGING: 检查最终的分类结果
    # with torch.no_grad():
    #     surrogate_output_final = surrogate_model(final_adv_image)
    #     _, surrogate_pred_final = torch.max(surrogate_output_final, 1)
    #     main_output_final = main_model(final_adv_image)
    #     _, main_pred_final = torch.max(main_output_final, 1)
    #     print(f"  Task4 Final Check: TrueL: {true_label.item()}, MainL: {main_pred_final.item()}, SurrL: {surrogate_pred_final.item()}, PSNR: ...")

    return final_adv_image.detach() 