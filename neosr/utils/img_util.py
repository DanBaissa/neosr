import math
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import torch
import tifffile
from numpy.typing import ArrayLike, DTypeLike
from torch import Tensor
from torchvision.utils import make_grid


def _looks_like_tiff(content: bytes) -> bool:
    return bytes(content[:4]) in {
        b"II*\x00",
        b"MM\x00*",
        b"II+\x00",
        b"MM\x00+",
    }


def _normalize_float_image(img: np.ndarray) -> np.ndarray:
    if np.issubdtype(img.dtype, np.integer):
        return img.astype(np.float32) / float(np.iinfo(img.dtype).max)
    return img.astype(np.float32, copy=False)


def _ensure_hwc(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img)
    if img.ndim == 2:
        return img[:, :, None]
    return img


def img2tensor(
    imgs: np.ndarray | ArrayLike | list[np.ndarray | ArrayLike],
    bgr2rgb: bool = True,
    float32: bool = True,
    color: bool = True,
) -> list[Tensor] | Tensor:
    """Numpy array to tensor."""

    def _totensor(img, bgr2rgb: bool, float32: bool, color: bool) -> Tensor:
        img = np.asarray(img)
        if color:
            if img.ndim == 2:
                img = img[:, :, None]
            if img.ndim == 3 and img.shape[2] == 3 and bgr2rgb:
                if img.dtype == "float64":
                    img = img.astype("float32")
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = torch.from_numpy(img.transpose(2, 0, 1))
        else:
            if img.ndim == 2:
                gray = img
            elif img.shape[2] == 1:
                gray = img[:, :, 0]
            elif img.shape[2] == 3 and bgr2rgb:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            elif img.shape[2] == 3:
                gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            else:
                gray = img.astype(np.float32, copy=False).mean(axis=2)
                if not float32:
                    gray = gray.astype(img.dtype, copy=False)
            img = torch.from_numpy(gray[None, ...])

        if float32:
            img = img.float()

        return img

    if isinstance(imgs, list):
        return [_totensor(img, bgr2rgb, float32, color) for img in imgs]
    return _totensor(imgs, bgr2rgb, float32, color)


def tensor2img(
    tensor: Tensor | list[Tensor],
    rgb2bgr: bool = True,
    out_type: DTypeLike = np.uint8,
    min_max: tuple[int, int] = (0, 1),
) -> list[np.ndarray] | np.ndarray:
    """Convert torch Tensors into image numpy arrays."""
    if not (
        torch.is_tensor(tensor)
        or (isinstance(tensor, list) and all(torch.is_tensor(t) for t in tensor))
    ):
        msg = f"tensor or list of tensors expected, got {type(tensor)}"
        raise TypeError(msg)

    if torch.is_tensor(tensor):
        tensor = [tensor]  # type: ignore[reportAssignmentType,list-item]

    result = []
    for tensor_ in tensor:
        n_tensor = tensor_.squeeze(0).float().detach().cpu().clamp_(*min_max)
        n_tensor = (n_tensor - min_max[0]) / (min_max[1] - min_max[0])

        n_dim = n_tensor.dim()
        if n_dim == 4:
            img_np = make_grid(
                n_tensor, nrow=int(math.sqrt(n_tensor.size(0))), normalize=False
            ).numpy()
            img_np = img_np.transpose(1, 2, 0)
            if rgb2bgr and img_np.ndim == 3 and img_np.shape[2] == 3:
                img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        elif n_dim == 3:
            img_np = n_tensor.numpy().transpose(1, 2, 0)
            if img_np.shape[2] == 1:
                img_np = np.squeeze(img_np, axis=2)
            elif rgb2bgr and img_np.shape[2] == 3:
                img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        elif n_dim == 2:
            img_np = n_tensor.numpy()
        else:
            msg = f"Only support 4D, 3D or 2D tensor. But received with dimension: {n_dim}"
            raise TypeError(msg)
        target_dtype = np.dtype(out_type)
        if np.issubdtype(target_dtype, np.integer):
            img_np = (img_np * float(np.iinfo(target_dtype).max)).round()
        img_np = img_np.astype(target_dtype, copy=False)
        result.append(img_np)
    if len(result) == 1:
        result = result[0]
    return result


def tensor2img_fast(
    tensor, rgb2bgr: bool = True, min_max: tuple[int, int] = (0, 1)
) -> ArrayLike:
    """This implementation is slightly faster than tensor2img."""
    output = tensor.squeeze(0).detach().clamp_(*min_max).permute(1, 2, 0)
    output = (output - min_max[0]) / (min_max[1] - min_max[0]) * 255
    output = output.type(torch.uint8).cpu().numpy()
    if rgb2bgr and output.ndim == 3 and output.shape[2] == 3:
        output = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
    return output


def imfrombytes(
    content: bytes, flag: str = "color", float32: bool = False
) -> np.ndarray | ArrayLike:
    """Read an image from bytes."""
    if _looks_like_tiff(content):
        img = np.asarray(tifffile.imread(BytesIO(content)))
    else:
        img_np = np.frombuffer(content, np.uint8)
        imread_flags = {
            "color": cv2.IMREAD_COLOR,
            "grayscale": cv2.IMREAD_GRAYSCALE,
            "unchanged": cv2.IMREAD_UNCHANGED,
        }
        img = cv2.imdecode(img_np, imread_flags[flag])

    if img is None:
        raise AttributeError("Unable to decode image bytes.")

    img = np.asarray(img)
    if flag == "grayscale":
        if img.ndim == 3 and img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        elif img.ndim == 3:
            img = img.astype(np.float32, copy=False).mean(axis=2)
    elif flag == "color":
        if img.ndim == 2:
            img = np.repeat(img[:, :, None], 3, axis=2)
        elif img.ndim == 3 and img.shape[2] > 3:
            img = img[:, :, :3]
    else:
        img = _ensure_hwc(img)

    if float32:
        img = _normalize_float_image(img)
    return img


def imwrite(
    img: np.ndarray,
    file_path: str,
    params: Sequence[int] | None = [],
    auto_mkdir: bool = True,
) -> None:
    """Write image to file."""
    if auto_mkdir:
        dir_name = Path(Path(file_path).parent).resolve()
        Path(dir_name).mkdir(parents=True, exist_ok=True)

    suffix = Path(file_path).suffix.lower()
    try:
        if suffix in {".tif", ".tiff"}:
            tifffile.imwrite(file_path, np.asarray(img))
            return

        output = np.asarray(img)
        if output.ndim == 3 and output.shape[2] == 1:
            output = output[:, :, 0]
        if output.ndim == 3 and output.shape[2] not in {3, 4}:
            raise OSError(
                f"Unsupported channel count {output.shape[2]} for '{file_path}'. Use TIFF for multiband output."
            )
        cv2.imencode(suffix, np.ascontiguousarray(output), params or [])[1].tofile(
            file_path
        )
    except Exception as exc:
        raise OSError("Failed to write images.") from exc


def crop_border(imgs: np.ndarray | list[np.ndarray], crop_border: int) -> ArrayLike:
    """Crop borders of images."""
    if crop_border == 0:
        return imgs
    if isinstance(imgs, list):
        return [
            v[crop_border:-crop_border, crop_border:-crop_border, ...] for v in imgs
        ]
    return imgs[crop_border:-crop_border, crop_border:-crop_border, ...]
