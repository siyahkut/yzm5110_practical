
from typing import Optional, Union, List, Dict

import torch

from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModel


from ..paths import ROOT, repo_path


class VisualEncoder:
    """
    Frozen visual feature extractor for 5SAssist.

    Supported models:
        - DINOv3 ViT-B/16
        - DINOv2 ViT-B/14
        - DINOv2 ViT-B/14 with Registers
    """

    def __init__(
        self,
        model_path: str,
        image_size: int = 224,
        device: Optional[str] = None
    ):

        # 1. Resolve device
        self.device = torch.device(
            device or (
                "cuda" if torch.cuda.is_available()
                else "cpu"
            )
        )

        # 2. Resolve repository-relative model path
        self.model_path = repo_path(model_path)

        if not self.model_path.is_dir():
            raise FileNotFoundError(
                f"Model directory not found: {self.model_path}"
            )

        self.image_size = image_size

        # 3. Load image processor
        self.processor = AutoImageProcessor.from_pretrained(
            self.model_path,
            local_files_only=True,
            trust_remote_code=False
        )

        # 4. Load pretrained model
        self.model = AutoModel.from_pretrained(
            self.model_path,
            local_files_only=True,
            use_safetensors=True,
            trust_remote_code=False
        )

        # 5. Read model configuration
        self.model_type = self.model.config.model_type

        supported_models = {
            "dinov3_vit",
            "dinov2",
            "dinov2_with_registers"
        }

        if self.model_type not in supported_models:
            raise ValueError(
                f"Unsupported model type: {self.model_type}"
            )

        self.hidden_size = self.model.config.hidden_size
        self.patch_size = self.model.config.patch_size

        self.num_register_tokens = getattr(
            self.model.config,
            "num_register_tokens",
            0
        )

        # 6. Validate image resolution
        if (
            self.image_size <= 0
            or self.image_size % self.patch_size != 0
        ):
            raise ValueError(
                f"Image size ({self.image_size}) must be "
                f"a positive multiple of patch size "
                f"({self.patch_size})."
            )

        self.grid_size = (
            self.image_size // self.patch_size
        )

        self.num_patches = self.grid_size ** 2

        # 7. Move model to device
        self.model = self.model.to(self.device)

        # 8. Freeze pretrained encoder
        self.model.requires_grad_(False)
        self.model.eval()

    def preprocess(
        self,
        images: Union[Image.Image, List[Image.Image]]
    ) -> Dict[str, torch.Tensor]:
        """
        Convert input images into normalized pixel tensors.
        """

        if isinstance(images, Image.Image):
            images = [images]

        if not images:
            raise ValueError("No input images provided.")

        processed_images = []

        for image in images:

            # Correct image orientation
            image = ImageOps.exif_transpose(image)

            # Convert grayscale/RGBA images to RGB
            image = image.convert("RGB")

            # Resize to configured resolution
            image = image.resize(
                (self.image_size, self.image_size),
                Image.Resampling.BICUBIC
            )

            processed_images.append(image)

        # Apply model-specific normalization
        inputs = self.processor(
            images=processed_images,
            do_resize=False,
            do_center_crop=False,
            return_tensors="pt"
        )

        return {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

    @torch.no_grad()
    def encode(
        self,
        images: Union[Image.Image, List[Image.Image]]
    ) -> Dict[str, torch.Tensor]:
        """
        Extract CLS, register and spatial patch features.
        """

        # 1. Preprocess input images
        inputs = self.preprocess(images)

        # 2. Forward pass
        outputs = self.model(**inputs)

        # Shape: [batch_size, token_count, hidden_size]
        all_tokens = outputs.last_hidden_state

        patch_start = 1 + self.num_register_tokens

        expected_tokens = (
            1
            + self.num_register_tokens
            + self.num_patches
        )

        # 3. Validate output token structure
        if (
            all_tokens.ndim != 3
            or all_tokens.shape[1] != expected_tokens
            or all_tokens.shape[2] != self.hidden_size
        ):
            raise RuntimeError(
                f"Unexpected encoder output shape: "
                f"{tuple(all_tokens.shape)}. "
                f"Expected [B, {expected_tokens}, "
                f"{self.hidden_size}]."
            )

        # 4. Extract CLS token
        cls_token = all_tokens[:, 0, :]

        # 5. Extract register tokens
        register_tokens = all_tokens[
            :, 1:patch_start, :
        ]

        # 6. Extract spatial patch tokens
        patch_tokens = all_tokens[
            :, patch_start:, :
        ]

        # 7. Reshape patches into a spatial feature map
        # Shape: [B, Grid Height, Grid Width, Hidden Size]
        patch_grid = patch_tokens.reshape(
            patch_tokens.shape[0],
            self.grid_size,
            self.grid_size,
            self.hidden_size
        )

        return {
            "pixel_values": inputs["pixel_values"],
            "all_tokens": all_tokens,
            "cls_token": cls_token,
            "register_tokens": register_tokens,
            "patch_tokens": patch_tokens,
            "patch_grid": patch_grid
        }

    def get_info(self) -> dict:
        """
        Return encoder configuration and parameter statistics.
        """

        total_parameters = sum(
            parameter.numel()
            for parameter in self.model.parameters()
        )

        trainable_parameters = sum(
            parameter.numel()
            for parameter in self.model.parameters()
            if parameter.requires_grad
        )

        return {
            "model_type": self.model_type,
            "model_path": self.model_path.relative_to(
                ROOT
            ).as_posix(),
            "device": str(self.device),
            "image_size": self.image_size,
            "patch_size": self.patch_size,
            "hidden_size": self.hidden_size,
            "grid_size": self.grid_size,
            "num_patches": self.num_patches,
            "register_tokens": self.num_register_tokens,
            "total_parameters": total_parameters,
            "trainable_parameters": trainable_parameters,
            "frozen": trainable_parameters == 0
        }
