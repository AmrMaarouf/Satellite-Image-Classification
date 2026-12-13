"""
gradcam_utils.py
Grad-CAM reusable for: ResNet50, ViT (timm / HF / torchvision), SVM (RBF) on top of CNN features.

Install (once, in a notebook cell, then restart the kernel):
    %pip install torch torchvision matplotlib numpy scikit-learn

Usage (save this file as gradcam_utils.py next to your notebook, DON'T paste it in a cell):
    from gradcam_utils import *
"""
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ModuleNotFoundError as e:
    raise ModuleNotFoundError(
        "PyTorch is not installed in this Python environment.\n"
        "Run in a notebook cell:  %pip install torch torchvision\n"
        "then restart the kernel (Kernel > Restart) and run again."
    ) from e

import matplotlib.pyplot as plt


# ----------------------------------------------------------------------
# 1) Core Grad-CAM (works with any model + any target layer)
# ----------------------------------------------------------------------
class GradCAM:
    def __init__(self, model, target_layer, reshape_transform=None):
        self.model = model.eval()
        self.reshape_transform = reshape_transform
        self.acts, self.grads = None, None
        self._h = target_layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, inp, out):
        self.acts = out
        if out.requires_grad:
            out.register_hook(lambda g: setattr(self, "grads", g))

    def remove(self):
        self._h.remove()

    def __call__(self, x, class_idx=None):
        """x: (B,C,H,W) tensor. Returns cam (B,H,W) in [0,1], class_idx (B,)"""
        self.model.zero_grad()
        x = x.clone().requires_grad_(True)
        with torch.enable_grad():
            out = self.model(x)
            if hasattr(out, "logits"):          # HuggingFace
                out = out.logits
            if class_idx is None:
                class_idx = out.argmax(1)
            elif isinstance(class_idx, int):
                class_idx = torch.full((x.size(0),), class_idx, device=x.device)
            score = out.gather(1, class_idx.view(-1, 1)).sum()
            score.backward()

        acts, grads = self.acts, self.grads
        if self.reshape_transform is not None:
            acts, grads = self.reshape_transform(acts), self.reshape_transform(grads)

        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        mn = cam.amin(dim=(1, 2), keepdim=True)
        mx = cam.amax(dim=(1, 2), keepdim=True)
        cam = (cam - mn) / (mx - mn + 1e-8)
        return cam.detach().cpu().numpy(), class_idx.detach().cpu()


# ----------------------------------------------------------------------
# 2) Target layers + reshape for ViT
# ----------------------------------------------------------------------
def vit_reshape_transform(t):
    """(B, 1+N, C) -> (B, C, h, w). Drops CLS token."""
    n = t.shape[1] - 1
    s = int(n ** 0.5)
    t = t[:, -s * s:, :].reshape(t.size(0), s, s, t.size(2))
    return t.permute(0, 3, 1, 2)


def get_target_layer(model, kind):
    """kind: 'resnet' | 'timm_vit' | 'hf_vit' | 'tv_vit'"""
    if kind == "resnet":      # torchvision / timm ResNet50
        return model.layer4[-1]
    if kind == "timm_vit":
        return model.blocks[-1].norm1
    if kind == "hf_vit":
        return model.vit.encoder.layer[-1].layernorm_before
    if kind == "tv_vit":
        return model.encoder.layers[-1].ln_1
    raise ValueError(kind)


def make_gradcam(model, kind):
    layer = get_target_layer(model, kind)
    rt = vit_reshape_transform if kind.endswith("vit") else None
    return GradCAM(model, layer, rt)


# ----------------------------------------------------------------------
# 3) SVM (RBF) -> differentiable torch version
#    Grad-CAM على SVM بيشتغل بس لو الـ SVM واخد features من CNN backbone.
#    Pipeline: image -> backbone -> (Scaler/PCA) -> SVC(rbf)
# ----------------------------------------------------------------------
class TorchRBFSVM(nn.Module):
    """Converts a fitted sklearn Pipeline([StandardScaler?, PCA?, SVC(rbf)]) to torch."""

    def __init__(self, pipe):
        super().__init__()
        steps = pipe.steps if hasattr(pipe, "steps") else [("svc", pipe)]
        self.ops = []
        for i, (_, s) in enumerate(steps[:-1]):
            name = s.__class__.__name__
            if name == "StandardScaler":
                self.register_buffer(f"a{i}", torch.tensor(s.mean_, dtype=torch.float32))
                self.register_buffer(f"b{i}", torch.tensor(s.scale_, dtype=torch.float32))
                self.ops.append(("scale", i))
            elif name == "PCA":
                assert not s.whiten, "PCA whiten=True not supported"
                self.register_buffer(f"a{i}", torch.tensor(s.mean_, dtype=torch.float32))
                self.register_buffer(f"b{i}", torch.tensor(s.components_, dtype=torch.float32))
                self.ops.append(("pca", i))
            else:
                raise ValueError(f"Unsupported step: {name}")

        svc = steps[-1][1]
        assert svc.kernel == "rbf", "Only RBF kernel supported"
        self.gamma = float(svc._gamma)
        self.n_classes = len(svc.classes_)
        self.register_buffer("sv", torch.tensor(svc.support_vectors_, dtype=torch.float32))
        self.register_buffer("dual", torch.tensor(svc.dual_coef_, dtype=torch.float32))
        self.register_buffer("b", torch.tensor(svc.intercept_, dtype=torch.float32))
        self.n_support = svc.n_support_.tolist()

    def forward(self, z):
        for kind, i in self.ops:
            a, b = getattr(self, f"a{i}"), getattr(self, f"b{i}")
            z = (z - a) / b if kind == "scale" else (z - a) @ b.T

        d2 = (z ** 2).sum(1, keepdim=True) + (self.sv ** 2).sum(1) - 2 * z @ self.sv.T
        K = torch.exp(-self.gamma * d2.clamp(min=0))          # (B, n_SV)

        if self.n_classes == 2:
            d = K @ self.dual[0] + self.b[0]
            return torch.stack([-d, d], dim=1)

        # multiclass one-vs-one -> per-class score
        starts = np.cumsum([0] + self.n_support)
        scores = torch.zeros(z.size(0), self.n_classes, device=z.device)
        k = 0
        for i in range(self.n_classes):
            for j in range(i + 1, self.n_classes):
                si, ei, sj, ej = starts[i], starts[i + 1], starts[j], starts[j + 1]
                d = (K[:, si:ei] @ self.dual[j - 1, si:ei]
                     + K[:, sj:ej] @ self.dual[i, sj:ej] + self.b[k])
                scores[:, i] += d
                scores[:, j] -= d
                k += 1
        return scores


class FeatureSVM(nn.Module):
    """image -> backbone features -> SVM scores. Pass it to GradCAM as `model`."""

    def __init__(self, backbone, fitted_pipe):
        super().__init__()
        self.backbone = backbone
        self.svm = TorchRBFSVM(fitted_pipe)

    def forward(self, x):
        f = self.backbone(x)
        if f.ndim > 2:
            f = f.flatten(1)
        return self.svm(f)


def make_gradcam_svm(backbone, fitted_pipe, kind="resnet", device="cpu"):
    """
    backbone: ResNet50 with fc = nn.Identity() (نفس اللي استخرجت منه features للـ SVM)
    Returns (GradCAM, wrapped_model)
    """
    model = FeatureSVM(backbone, fitted_pipe).to(device).eval()
    layer = get_target_layer(backbone, kind)
    rt = vit_reshape_transform if kind.endswith("vit") else None
    return GradCAM(model, layer, rt), model


# ----------------------------------------------------------------------
# 4) Visualization
# ----------------------------------------------------------------------
def overlay_cam(img, cam, alpha=0.45):
    """img: HxWx3 float [0,1]; cam: HxW [0,1]"""
    heat = plt.get_cmap("jet")(cam)[..., :3]
    return np.clip((1 - alpha) * img + alpha * heat, 0, 1)


def denormalize(x, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    """x: (C,H,W) tensor -> HxWx3 numpy [0,1]"""
    m = torch.tensor(mean).view(3, 1, 1)
    s = torch.tensor(std).view(3, 1, 1)
    return (x.cpu() * s + m).permute(1, 2, 0).clamp(0, 1).numpy()


def show_gradcam(cammer, x, class_names=None, mean=(0.485, 0.456, 0.406),
                 std=(0.229, 0.224, 0.225), class_idx=None, max_images=8, title=""):
    """x: batch tensor (B,C,H,W) on same device as model."""
    cams, preds = cammer(x, class_idx)
    n = min(len(x), max_images)
    fig, ax = plt.subplots(2, n, figsize=(2.6 * n, 5.4), squeeze=False)
    for i in range(n):
        img = denormalize(x[i], mean, std)
        lbl = class_names[preds[i]] if class_names else int(preds[i])
        ax[0, i].imshow(img); ax[0, i].set_title(str(lbl), fontsize=9)
        ax[1, i].imshow(overlay_cam(img, cams[i]))
        ax[0, i].axis("off"); ax[1, i].axis("off")
    fig.suptitle(title)
    plt.tight_layout(); plt.show()
    return cams, preds


# NOTE: install once from the terminal (not inside the .py file):
#   pip install torch torchvision matplotlib scikit-learn
