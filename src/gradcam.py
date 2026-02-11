from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F


def gradcam_single(model, target_layer, x_chw: torch.Tensor, device) -> Tuple[np.ndarray, float]:
    """
    Compute Grad-CAM for a single image.

    x_chw: torch.Tensor (3,H,W) float32 in [0,1]
    returns: cam_hw (H,W) in [0,1], prob float
    """
    model.eval()

    activations = {}
    gradients = {}

    def fwd_hook(_, __, out):
        activations["value"] = out.detach()

    def bwd_hook(_, __, grad_out):
        gradients["value"] = grad_out[0].detach()

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)

    xb = x_chw.unsqueeze(0).to(device)
    xb.requires_grad_(True)

    logits = model(xb)[:, 0]
    prob = torch.sigmoid(logits).item()

    model.zero_grad(set_to_none=True)
    logits.backward(torch.ones_like(logits))

    h1.remove()
    h2.remove()

    # Global-average-pool gradients
    grads = gradients["value"][0]  # (C,H,W)
    acts = activations["value"][0]  # (C,H,W)

    weights = grads.mean(dim=(1, 2), keepdim=True)  # (C,1,1)
    cam = (weights * acts).sum(dim=0)
    cam = F.relu(cam)

    cam = cam.detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-6)

    # Resize to input size if needed
    if cam.shape != (x_chw.shape[1], x_chw.shape[2]):
        cam = torch.from_numpy(cam)[None, None, ...]
        cam = F.interpolate(cam, size=x_chw.shape[1:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].numpy()

    return cam, prob


def plot_gradcam_case(
    image_chw,
    cam_hw,
    prob,
    patient_id=None,
    label=None,
    pred=None,
    bucket=None,
    alpha=0.35,
):
    import matplotlib.pyplot as plt

    if isinstance(image_chw, torch.Tensor):
        img = image_chw[0].detach().cpu().numpy()
    else:
        img = image_chw[0]

    title_meta = []
    if patient_id is not None:
        title_meta.append(f"ID: {patient_id}")
    if label is not None:
        title_meta.append(f"label={label}")
    if prob is not None:
        title_meta.append(f"prob={prob:.3f}")
    if pred is not None:
        title_meta.append(f"pred={pred}")
    if bucket is not None:
        title_meta.append(f"{bucket}")

    title = " | ".join(title_meta)

    plt.figure(figsize=(4, 4))
    plt.imshow(img, cmap="gray")
    plt.imshow(cam_hw, cmap="jet", alpha=alpha)
    plt.title(title)
    plt.axis("off")
    plt.show()
