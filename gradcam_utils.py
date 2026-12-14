"""
gradcam_utils.py
Pure TensorFlow / Keras Grad-CAM utilities for:
- ResNet50 (tf.keras.applications.ResNet50, flat or nested backbone)
- ViT (transformers.TFViTForImageClassification with tf-keras)

Usage:
    from gradcam_utils import make_gradcam, overlay_cam, show_gradcam, show_gradcam_comparison
"""

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt


def _normalize_cams(cam):
    """Min-max normalize a (B, H, W) tensor/array to [0, 1]."""
    cam = tf.cast(cam, tf.float32)
    mn = tf.reduce_min(cam, axis=(1, 2), keepdims=True)
    mx = tf.reduce_max(cam, axis=(1, 2), keepdims=True)
    return ((cam - mn) / (mx - mn + 1e-8)).numpy()


def _find_resnet_backbone(model, target_layer_name):
    """Return (submodel_or_None, submodel_index_or_None, layer_name)."""
    try:
        model.get_layer(target_layer_name)
        return None, None, target_layer_name
    except ValueError:
        for idx, layer in enumerate(model.layers):
            if isinstance(layer, tf.keras.Model):
                try:
                    layer.get_layer(target_layer_name)
                    return layer, idx, target_layer_name
                except ValueError:
                    continue
    raise ValueError(
        f"Could not find layer '{target_layer_name}' in model or nested submodels."
    )


class GradCAM:
    """TensorFlow Grad-CAM supporting Keras ResNet50 and HF TFViTForImageClassification."""

    def __init__(self, model, kind="resnet", target_layer="conv5_block3_out", image_size=(224, 224)):
        self.model = model
        self.kind = kind.lower()
        self.target_layer = target_layer
        self.image_size = image_size
        self._resnet_grad_model = None
        self._nested_info = None

        if self.kind == "resnet":
            sub, sub_idx, lname = _find_resnet_backbone(model, target_layer)
            if sub is None:
                self._resnet_grad_model = tf.keras.Model(
                    inputs=model.inputs,
                    outputs=[model.get_layer(lname).output, model.output],
                )
            else:
                conv_model = tf.keras.Model(
                    inputs=sub.inputs,
                    outputs=[sub.get_layer(lname).output, sub.output],
                )
                head_layers = model.layers[sub_idx + 1 :]
                self._nested_info = (conv_model, head_layers)
        elif self.kind == "vit":
            if not (hasattr(model, "vit") and hasattr(model, "classifier")):
                raise ValueError("ViT model must expose .vit and .classifier (TFViTForImageClassification).")
        else:
            raise ValueError(f"Unsupported kind '{kind}'. Expected 'resnet' or 'vit'.")

    def _call_resnet(self, x, class_idx=None):
        x = tf.cast(x, tf.float32)
        with tf.GradientTape() as tape:
            if self._resnet_grad_model is not None:
                conv_out, logits = self._resnet_grad_model(x, training=False)
            else:
                conv_model, head_layers = self._nested_info
                conv_out, feat = conv_model(x, training=False)
                out = feat
                for layer in head_layers:
                    out = layer(out, training=False)
                logits = out

            probs = tf.nn.softmax(logits, axis=-1)
            if class_idx is None:
                class_idx_t = tf.argmax(logits, axis=-1, output_type=tf.int32)
            elif isinstance(class_idx, (int, np.integer)):
                class_idx_t = tf.fill([tf.shape(x)[0]], int(class_idx))
            else:
                class_idx_t = tf.cast(class_idx, tf.int32)

            score = tf.gather(logits, class_idx_t, batch_dims=1)
            loss = tf.reduce_sum(score)

        grads = tape.gradient(loss, conv_out)
        weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
        cam = tf.nn.relu(tf.reduce_sum(weights * conv_out, axis=-1))
        cam = tf.image.resize(cam[..., tf.newaxis], self.image_size, method="bilinear")[..., 0]
        return _normalize_cams(cam), class_idx_t.numpy(), probs.numpy()

    def _call_vit(self, x, class_idx=None):
        x = tf.cast(x, tf.float32)
        # Ensure NCHW (B, 3, H, W) expected by TFViTForImageClassification
        if x.shape.rank == 4 and x.shape[-1] == 3 and x.shape[1] != 3:
            x = tf.transpose(x, perm=[0, 3, 1, 2])

        # Run up to the penultimate encoder block so gradients w.r.t. patch tokens are non-zero
        h = self.model.vit.embeddings(x, training=False)
        for layer in self.model.vit.encoder.layer[:-1]:
            h = layer(h, head_mask=None, output_attentions=False, training=False)[0]

        with tf.GradientTape() as tape:
            tape.watch(h)
            last_hidden = self.model.vit.encoder.layer[-1](
                h, head_mask=None, output_attentions=False, training=False
            )[0]
            seq_out = self.model.vit.layernorm(last_hidden)
            logits = self.model.classifier(seq_out[:, 0, :])
            probs = tf.nn.softmax(logits, axis=-1)

            if class_idx is None:
                class_idx_t = tf.argmax(logits, axis=-1, output_type=tf.int32)
            elif isinstance(class_idx, (int, np.integer)):
                class_idx_t = tf.fill([tf.shape(x)[0]], int(class_idx))
            else:
                class_idx_t = tf.cast(class_idx, tf.int32)

            score = tf.gather(logits, class_idx_t, batch_dims=1)
            loss = tf.reduce_sum(score)

        grads = tape.gradient(loss, h)
        # Drop CLS token at index 0 and reshape 196 patch tokens -> 14x14 spatial map
        acts = h[:, 1:, :]
        g = grads[:, 1:, :]
        n_patches = int(acts.shape[1])
        side = int(round(n_patches ** 0.5))
        c = int(acts.shape[2])

        acts_2d = tf.reshape(acts, (-1, side, side, c))
        grads_2d = tf.reshape(g, (-1, side, side, c))
        weights = tf.reduce_mean(grads_2d, axis=(1, 2), keepdims=True)
        cam = tf.nn.relu(tf.reduce_sum(weights * acts_2d, axis=-1))
        cam = tf.image.resize(cam[..., tf.newaxis], self.image_size, method="bilinear")[..., 0]
        return _normalize_cams(cam), class_idx_t.numpy(), probs.numpy()

    def __call__(self, x, class_idx=None, return_probs=False):
        """
        Compute Grad-CAM heatmaps.
        Args:
            x: batch tensor/array matching the model's expected preprocessing.
            class_idx: optional target class index (int or 1D array). Defaults to argmax.
            return_probs: if True, returns (cams, pred_idx, probs); else (cams, pred_idx).
        """
        if self.kind == "resnet":
            cams, preds, probs = self._call_resnet(x, class_idx)
        else:
            cams, preds, probs = self._call_vit(x, class_idx)
        if return_probs:
            return cams, preds, probs
        return cams, preds


def make_gradcam(model, kind="resnet", target_layer="conv5_block3_out", image_size=(224, 224)):
    """Factory helper matching the team's gradcam_utils interface."""
    return GradCAM(model=model, kind=kind, target_layer=target_layer, image_size=image_size)


def overlay_cam(img_rgb, cam, alpha=0.45, cmap_name="turbo"):
    """
    Overlay a [0, 1] Grad-CAM heatmap onto an RGB image.
    Args:
        img_rgb: HxWx3 uint8 [0..255] or float [0..1].
        cam: HxW float [0..1].
    Returns:
        HxWx3 float32 image in [0, 1].
    """
    img = np.asarray(img_rgb, dtype=np.float32)
    if img.max() > 1.5:
        img = img / 255.0
    img = np.clip(img, 0.0, 1.0)
    heat = plt.get_cmap(cmap_name)(np.clip(cam, 0.0, 1.0))[..., :3].astype(np.float32)
    return np.clip((1.0 - alpha) * img + alpha * heat, 0.0, 1.0)


def show_gradcam(
    cammer,
    images_rgb,
    model_inputs,
    class_names=None,
    true_labels=None,
    class_idx=None,
    max_images=8,
    alpha=0.45,
    cmap_name="turbo",
    title="",
):
    """Display original images alongside Grad-CAM overlays."""
    n = min(len(images_rgb), max_images)
    cams, preds, probs = cammer(model_inputs[:n], class_idx=class_idx, return_probs=True)

    fig, ax = plt.subplots(2, n, figsize=(3.0 * n, 6.2), squeeze=False)
    for i in range(n):
        rgb = np.asarray(images_rgb[i], dtype=np.float32)
        if rgb.max() > 1.5:
            rgb = rgb / 255.0
        rgb = np.clip(rgb, 0.0, 1.0)

        pred_name = class_names[preds[i]] if class_names is not None else str(int(preds[i]))
        conf = probs[i, preds[i]] * 100.0
        top_title = f"True: {class_names[true_labels[i]] if class_names is not None else true_labels[i]}" if true_labels is not None else f"Sample {i}"
        color = "green" if (true_labels is None or int(preds[i]) == int(true_labels[i])) else "red"

        ax[0, i].imshow(rgb)
        ax[0, i].set_title(top_title, fontsize=9)
        ax[0, i].axis("off")

        ax[1, i].imshow(overlay_cam(rgb, cams[i], alpha=alpha, cmap_name=cmap_name))
        ax[1, i].set_title(f"Pred: {pred_name} ({conf:.1f}%)", fontsize=9, color=color)
        ax[1, i].axis("off")

    if title:
        fig.suptitle(title, fontsize=13, y=1.02)
    plt.tight_layout()
    plt.show()
    return cams, preds


def show_gradcam_comparison(
    cammer_resnet,
    cammer_vit,
    images_rgb,
    x_resnet,
    x_vit,
    class_names,
    true_labels,
    max_images=6,
    alpha=0.48,
    title="ResNet50 vs ViT Grad-CAM Comparison",
):
    """Plot a 3-row comparison: Original, ResNet50 Grad-CAM, and ViT Grad-CAM."""
    n = min(len(images_rgb), max_images)
    r_cams, r_preds, r_probs = cammer_resnet(x_resnet[:n], return_probs=True)
    v_cams, v_preds, v_probs = cammer_vit(x_vit[:n], return_probs=True)

    fig, ax = plt.subplots(3, n, figsize=(3.2 * n, 9.5), squeeze=False)
    for i in range(n):
        rgb = np.asarray(images_rgb[i], dtype=np.float32)
        if rgb.max() > 1.5:
            rgb = rgb / 255.0
        rgb = np.clip(rgb, 0.0, 1.0)
        t_lbl = int(true_labels[i])

        ax[0, i].imshow(rgb)
        ax[0, i].set_title(f"True: {class_names[t_lbl]}", fontsize=9, fontweight="bold")
        ax[0, i].axis("off")

        r_c = "green" if int(r_preds[i]) == t_lbl else "red"
        ax[1, i].imshow(overlay_cam(rgb, r_cams[i], alpha=alpha))
        ax[1, i].set_title(
            f"ResNet50: {class_names[r_preds[i]]} ({r_probs[i, r_preds[i]]*100:.1f}%)",
            fontsize=8.5,
            color=r_c,
        )
        ax[1, i].axis("off")

        v_c = "green" if int(v_preds[i]) == t_lbl else "red"
        ax[2, i].imshow(overlay_cam(rgb, v_cams[i], alpha=alpha))
        ax[2, i].set_title(
            f"ViT: {class_names[v_preds[i]]} ({v_probs[i, v_preds[i]]*100:.1f}%)",
            fontsize=8.5,
            color=v_c,
        )
        ax[2, i].axis("off")

    fig.suptitle(title, fontsize=13, y=1.01)
    plt.tight_layout()
    plt.show()
