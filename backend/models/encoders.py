# models/encoders.py
import os
import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor, AutoImageProcessor, AutoModel
from PIL import Image

USE_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class CLIPEncoder:
    def __init__(self, device: str = None):
        self.device = device or USE_DEVICE
        try:
            self.model = CLIPModel.from_pretrained(
                "openai/clip-vit-base-patch32",
                use_safetensors=True
            ).to(self.device)
        except ValueError as e:
            raise RuntimeError(
                "Failed to load CLIP with safetensors. "
                "Delete cached *.bin for this model so *.safetensors can be used. "
                f"Original error: {e}"
            )
        self.proc = CLIPProcessor.from_pretrained(
            "openai/clip-vit-base-patch32",
            use_safetensors=True
        )
        self.model.eval()

    @torch.no_grad()
    def embed_image_masked(self, pil_image, mask_tensor=None):
        """
        Returns a normalized (L2) image embedding vector (D,)
        If mask_tensor is provided (H, W) bool, background is neutralized.
        """
        import numpy as np

        img = pil_image.convert("RGB")
        if mask_tensor is not None:
            if mask_tensor.dtype != torch.bool:
                mask_tensor = mask_tensor.bool()
            mask_np = mask_tensor.cpu().numpy()
            arr = np.array(img)
            bg = 188
            arr[~mask_np] = [bg, bg, bg]
            img = Image.fromarray(arr)

        inputs = self.proc(images=img, return_tensors="pt").to(self.device)
        feats = self.model.get_image_features(**inputs)
        feats = F.normalize(feats, dim=-1)
        return feats[0].detach().cpu()


class VisionBackbone:
    """ViT backbone as an alternative encoder (embeds [CLS])."""
    def __init__(self, device: str = None):
        self.device = device or USE_DEVICE
        try:
            self.model = AutoModel.from_pretrained(
                "google/vit-base-patch16-224-in21k",
                use_safetensors=True
            ).to(self.device)
        except ValueError as e:
            raise RuntimeError(
                "Failed to load ViT with safetensors. "
                "Delete cached *.bin for this model so *.safetensors can be used. "
                f"Original error: {e}"
            )
        self.proc = AutoImageProcessor.from_pretrained(
            "google/vit-base-patch16-224-in21k"
        )
        self.model.eval()

    @torch.no_grad()
    def embed_image_masked(self, pil_image, mask_tensor=None):
        import numpy as np
        img = pil_image.convert("RGB")
        if mask_tensor is not None:
            if mask_tensor.dtype != torch.bool:
                mask_tensor = mask_tensor.bool()
            mask_np = mask_tensor.cpu().numpy()
            arr = np.array(img)
            bg = 188
            arr[~mask_np] = [bg, bg, bg]
            img = Image.fromarray(arr)

        inputs = self.proc(images=img, return_tensors="pt").to(self.device)
        out = self.model(**inputs)
        feats = out.last_hidden_state[:, 0, :]  # CLS
        feats = F.normalize(feats, dim=-1)
        return feats[0].detach().cpu()


def get_image_encoder(name: str = "clip", device: str = None):
    if name.lower().startswith("clip"):
        return CLIPEncoder(device)
    return VisionBackbone(device)
