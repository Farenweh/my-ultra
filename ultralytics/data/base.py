# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import json
import math
import os
import random
import shutil
import tempfile
import time
from collections.abc import Sequence
from copy import copy, deepcopy
from multiprocessing.pool import ThreadPool
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, get_worker_info

from ultralytics.data.utils import (
    FORMATS_HELP_MSG,
    HELP_URL,
    IMG_FORMATS,
    _replace_image,
    check_file_speeds,
    get_fraction_count,
    get_split_fraction,
    tile_windows,
)
from ultralytics.utils import DEFAULT_CFG, LOCAL_RANK, LOGGER, NUM_THREADS, RANK, TQDM, IterableSimpleNamespace
from ultralytics.utils.patches import imread

from .metadata import MMapLabelSequence, NpyPathSequence, load_or_create_image_inventory


class BaseDataset(Dataset):
    """Base dataset class for loading and processing image data.

    This class provides core functionality for loading images, caching, and preparing data for training and inference in
    object detection tasks.

    Attributes:
        img_path (str | list[str]): Path to the folder containing images.
        imgsz (int | tuple[int, int]): Target image size for resizing, or fixed (height, width) for evaluation.
        augment (bool): Whether to apply data augmentation.
        single_cls (bool): Whether to treat all objects as a single class.
        prefix (str): Prefix to print in log messages.
        fraction (float | int): Dataset ratio or image count to use.
        channels (int): Number of channels in the images (1 for grayscale, 3 for color). Color images loaded with OpenCV
            are in BGR channel order.
        cv2_flag (int): OpenCV flag for reading images.
        im_files (list[str]): List of image file paths.
        labels (list[dict]): List of label data dictionaries.
        ni (int): Number of images in the dataset.
        rect (bool): Whether to use rectangular training.
        batch_size (int): Size of batches.
        stride (int): Stride used in the model.
        pad (float): Padding value.
        buffer (list): Buffer for mosaic images.
        max_buffer_length (int): Maximum buffer size.
        ims (list): List of loaded images.
        im_hw0 (list): List of original image dimensions (h, w).
        im_hw (list): List of resized image dimensions (h, w).
        npy_files (list[Path]): List of numpy file paths.
        cache (str | None): Cache setting ('ram', 'disk', or None for no caching).
        transforms (callable): Image transformation function.
        batch_shapes (np.ndarray): Batch shapes for rectangular training.
        batch (np.ndarray): Batch index of each image.

    Methods:
        get_img_files: Read image files from the specified path.
        update_labels: Update labels to include only specified classes.
        load_image: Load an image from the dataset.
        cache_images: Cache images to memory or disk.
        cache_images_to_disk: Save an image as an *.npy file for faster loading.
        check_cache_disk: Check image caching requirements vs available disk space.
        check_cache_ram: Check image caching requirements vs available memory.
        set_rectangle: Sort images by aspect ratio and set batch shapes for rectangular training.
        get_image_and_label: Get and return label information from the dataset.
        update_labels_info: Custom label format method to be implemented by subclasses.
        build_transforms: Build transformation pipeline to be implemented by subclasses.
        get_labels: Get labels method to be implemented by subclasses.
    """

    class _ImageCache:
        """Store images in one tensor, shared copy-on-write by fork workers and as shared memory by pickled ones."""

        def __init__(self, images: list[np.ndarray]):
            """Pack images into one contiguous uint8 tensor and their layouts into NumPy arrays."""
            self.shapes = np.array([im.shape for im in images])
            self.dtypes = np.array([im.dtype.str for im in images])
            self.offsets = np.concatenate(([0], np.cumsum([im.nbytes for im in images])))
            self.buffer = torch.empty(int(self.offsets[-1]), dtype=torch.uint8)
            buffer = self.buffer.numpy()
            for i, im in enumerate(images):
                buffer[self.offsets[i] : self.offsets[i + 1]] = im.reshape(-1).view(np.uint8)
                images[i] = None

        def __getitem__(self, i: int) -> np.ndarray:
            """Return an image view by index."""
            i = range(len(self.shapes))[i]
            return (
                self.buffer.numpy()[self.offsets[i] : self.offsets[i + 1]].view(self.dtypes[i]).reshape(self.shapes[i])
            )

        def __getstate__(self) -> dict[str, Any]:
            """Pickle the buffer by value, as each worker's own copy, when Linux shared memory is too small to share it."""
            state = self.__dict__.copy()
            shm = Path("/dev/shm")  # also carries worker batches, so require the same 2x margin as check_cache_ram()
            if not self.buffer.is_shared() and shm.is_dir() and shutil.disk_usage(shm).free < 2 * self.offsets[-1]:
                LOGGER.warning(f"{shm} too small to share {self.offsets[-1] / (1 << 30):.1f}GB image cache, copying it")
                state["buffer"] = self.buffer.numpy()
            return state

        def __setstate__(self, state: dict[str, Any]):
            """Restore the buffer as a tensor."""
            state["buffer"] = torch.as_tensor(state["buffer"])
            self.__dict__.update(state)

    def __init__(
        self,
        img_path: str | list[str],
        imgsz: int | tuple[int, int] = 640,
        cache: bool | str | None = False,
        augment: bool = True,
        hyp: IterableSimpleNamespace = DEFAULT_CFG,
        prefix: str = "",
        rect: bool = False,
        batch_size: int = 16,
        stride: int = 32,
        pad: float = 0.5,
        single_cls: bool = False,
        classes: list[int] | None = None,
        fraction: float = 1.0,
        channels: int = 3,
        tile: bool | int | list[int] = False,
        metadata_cache: str = "auto",
        data_verify: str = "fast",
        data_retries: int = 3,
    ):
        """Initialize BaseDataset with given configuration and options.

        Args:
            img_path (str | list[str]): Path to the folder containing images or list of image paths.
            imgsz (int | tuple[int, int]): Image size for resizing, or fixed (height, width) for evaluation.
            cache (bool | str | None): Cache images to RAM (True or 'ram') or disk ('disk'); False or None disables.
            augment (bool): If True, data augmentation is applied.
            hyp (IterableSimpleNamespace): Hyperparameters to apply data augmentation.
            prefix (str): Prefix to print in log messages.
            rect (bool): If True, rectangular training is used.
            batch_size (int): Size of batches.
            stride (int): Stride used in the model.
            pad (float): Padding value.
            single_cls (bool): If True, single class training is used.
            classes (list[int], optional): List of included classes.
            fraction (float | int): Dataset ratio or image count to use.
            tile (bool | int | list[int]): Use native image windows; True uses imgsz, and a positive int or [h, w] sets
                the window size.
            channels (int): Number of channels in the images (1 for grayscale, 3 for color). Color images loaded with
                OpenCV are in BGR channel order.
            metadata_cache (str): 元数据缓存策略，可选'auto'、'shared'或显式本地目录。
            data_verify (str): 数据集校验策略，可选'fast'或'full'。
            data_retries (int): 首次失败后的重试次数；训练可替代样本，验证只重试原图。
        """
        super().__init__()
        self.img_path = img_path
        self.imgsz = imgsz
        self.augment = augment
        self.single_cls = single_cls
        self.prefix = prefix
        self.fraction = get_split_fraction(fraction, "train")
        self.channels = channels
        self.metadata_cache = str(metadata_cache)
        self.data_verify = str(data_verify).lower()
        if self.data_verify not in {"fast", "full"}:
            raise ValueError("data_verify必须是'fast'或'full'")
        self.data_retries = max(int(data_retries), 0)
        self._data_error_report: Path | None = None
        self.cv2_flag = {1: cv2.IMREAD_GRAYSCALE, 3: cv2.IMREAD_COLOR}.get(channels, cv2.IMREAD_UNCHANGED)
        self.im_files = self.get_img_files(self.img_path)
        self.labels: Sequence[dict[str, Any]] = self.get_labels()
        if isinstance(self.labels, MMapLabelSequence):
            self.im_files = self.labels.im_files
        self.update_labels(include_class=classes)  # single_cls and include_class
        self.tile = tile
        self.tile_counts = []
        self._source_image = (None, None)
        self.source_images = None
        if tile:
            labels, self.labels = self.labels, []
            for source_index, label in enumerate(labels):
                windows = tile_windows(label["shape"], self.imgsz if tile is True else tile, hyp.tile_overlap)
                self.tile_counts.append(len(windows))
                self.labels.extend(
                    {
                        **label,
                        "source_index": source_index,
                        "source_shape": label["shape"],
                        "tile": window,
                        "shape": (window[3] - window[1], window[2] - window[0]),
                    }
                    for window in windows
                )
            self.im_files = [label["im_file"] for label in self.labels]
        if not augment:  # only validation consumes complete source groups
            self.source_offsets = np.cumsum([0, *self.tile_counts])
        self.ni = len(self.labels)  # number of images or tiles
        self.rect = rect and not (tile and not augment)  # keep validation tiles contiguous by source
        self.batch_size = batch_size
        self.stride = stride
        self.pad = pad
        if self.rect:
            assert self.batch_size is not None
            self.set_rectangle()

        # Buffer thread for mosaic images
        self.buffer = []  # indices of recently loaded images kept in memory for mosaic
        self.max_buffer_length = min((self.ni, self.batch_size * 8, 1000)) if self.augment else 0

        # Cache images (options are cache = True, False, None, "ram", "disk")
        self.ims, self.im_hw0, self.im_hw = [None] * self.ni, [None] * self.ni, [None] * self.ni
        # image.npy caches persist across runs and versions: renaming, moving, or invalidating them orphans every
        # existing user cache and forces a full recache, so keep this exact naming
        self.npy_files = NpyPathSequence(self.im_files)
        self.cache = cache.lower() if isinstance(cache, str) else "ram" if cache is True else None
        if self.cache == "ram" and self.check_cache_ram():
            if hyp.deterministic:
                LOGGER.warning(
                    "cache='ram' may produce non-deterministic training results. "
                    "Consider cache='disk' as a deterministic alternative if your disk space allows."
                )
            self.cache_images()
        elif self.cache == "disk" and self.check_cache_disk():
            self.cache_images()

        # Transforms
        self.transforms = self.build_transforms(hyp=copy(hyp))  # subclasses zero unsupported keys, never the caller's

    def get_img_files(self, img_path: str | list[str]) -> list[str]:
        """Read image files from the specified path.

        A text file lists one image path per line, and paths starting with `./` resolve relative to the text file.

        Args:
            img_path (str | list[str]): Path or list of paths to image directories, image files, or text files.

        Returns:
            (list[str]): List of image file paths.

        Raises:
            FileNotFoundError: If no images are found or the path doesn't exist.
        """
        try:
            f = []  # image files
            for p in img_path if isinstance(img_path, list) else [img_path]:
                p = Path(p)  # os-agnostic
                if p.is_dir():  # dir
                    inventory, _ = load_or_create_image_inventory(p, full_verify=self.data_verify == "full")
                    f += inventory
                elif p.is_file() and p.suffix[1:].lower() in IMG_FORMATS:  # image file
                    f.append(str(p))
                elif p.is_file():  # text file
                    with open(p, encoding="utf-8") as t:
                        t = t.read().strip().splitlines()
                        parent = str(p.parent) + os.sep
                        f += [x.replace("./", parent, 1) if x.startswith("./") else x for x in t]  # local to global
                else:
                    raise FileNotFoundError(f"{self.prefix}{p} does not exist")
            im_files = sorted(x.replace("/", os.sep) for x in f if x.rpartition(".")[-1].lower() in IMG_FORMATS)
            # self.img_files = sorted([x for x in f if x.suffix[1:].lower() in IMG_FORMATS])  # pathlib
            assert im_files, f"{self.prefix}No images found in {img_path}. {FORMATS_HELP_MSG}"
        except Exception as e:
            raise FileNotFoundError(f"{self.prefix}Error loading data from {img_path}\n{HELP_URL}") from e
        count = get_fraction_count(len(im_files), self.fraction)
        im_files = im_files[:count] if count < len(im_files) else im_files
        check_file_speeds(im_files, prefix=self.prefix)  # check image read speeds
        return im_files

    def update_labels(self, include_class: list[int] | None) -> None:
        """Update labels to include only specified classes, and set all classes to 0 if single_cls is True.

        Args:
            include_class (list[int], optional): List of classes to include. If None, all classes are included.
        """
        if isinstance(self.labels, MMapLabelSequence):
            self.labels = self.labels.with_filter(include_class, self.single_cls)
            self.im_files = self.labels.im_files
            return
        if include_class is None and not self.single_cls:
            return
        include_class_array = np.array(include_class).reshape(1, -1)
        for i in range(len(self.labels)):
            if include_class is not None:
                cls = self.labels[i]["cls"]
                bboxes = self.labels[i]["bboxes"]
                segments = self.labels[i]["segments"]
                keypoints = self.labels[i].get("keypoints")
                j = (cls == include_class_array).any(1)
                self.labels[i]["cls"] = cls[j]
                self.labels[i]["bboxes"] = bboxes[j]
                if segments:
                    self.labels[i]["segments"] = [segments[si] for si, idx in enumerate(j) if idx]
                if keypoints is not None:
                    self.labels[i]["keypoints"] = keypoints[j]
            if self.single_cls:
                self.labels[i]["cls"][:] = 0

    def _load_source(self, i: int) -> np.ndarray:
        """Decode one source, sharing RAM cache entries and retaining only the last tiled source per worker."""
        f, fn = self.im_files[i], self.npy_files[i]
        if self.tile:
            if self.source_images is not None:
                return self.source_images[self.labels[i]["source_index"]]
            if self._source_image[0] == f:
                return self._source_image[1]
        if self.cache == "disk" and fn.exists():
            try:
                im = np.load(fn)
                npy_channels = im.shape[-1] if im.ndim >= 3 else 1
                if npy_channels != self.channels or im.dtype == np.uint16:
                    LOGGER.warning(
                        f"{self.prefix}Refreshing stale *.npy image file {fn} with {npy_channels} channels and "
                        f"{im.dtype} dtype"
                    )
                    im = imread(f, flags=self.cv2_flag)
                    _replace_image(
                        fn, lambda tmp: np.save(tmp, im, allow_pickle=False)
                    )  # keep disk-cache benefits for this image
            except Exception as e:
                LOGGER.warning(f"{self.prefix}Removing corrupt *.npy image file {fn} due to: {e}")
                Path(fn).unlink(missing_ok=True)
                im = imread(f, flags=self.cv2_flag)  # BGR
        else:  # read image
            im = imread(f, flags=self.cv2_flag)  # BGR
        if im is None:
            raise FileNotFoundError(f"Image Not Found {f}")
        if self.tile:
            self._source_image = (f, im)
        return im

    def load_image(
        self, i: int, rect_mode: bool = True, resize_short: bool = False
    ) -> tuple[np.ndarray, tuple[int, int], tuple[int, int]]:
        """Load an image from dataset index 'i'.

        仅在启用磁盘图片缓存时读取 NPY，避免其他模式下额外查询共享盘元数据。

        Args:
            i (int): Index of the image to load.
            rect_mode (bool): Whether to use rectangular resizing (long side to imgsz).
            resize_short (bool): Whether to resize the shorter side (instead of the longer side) to imgsz while
                maintaining aspect ratio. Only used when rect_mode is True.

        Returns:
            im (np.ndarray): Loaded image as a NumPy array.
            hw_original (tuple[int, int]): Original image dimensions in (height, width) format.
            hw_resized (tuple[int, int]): Resized image dimensions in (height, width) format.

        Raises:
            FileNotFoundError: If the image file is not found.
        """
        im = self.ims[i]
        if im is None:  # not cached in RAM
            im = self._load_source(i)
            if self.tile:
                x1, y1, x2, y2 = self.labels[i]["tile"]
                im = im[y1:y2, x1:x2].copy()

            h0, w0 = im.shape[:2]  # orig hw
            shape = tuple(self.imgsz) if isinstance(self.imgsz, (tuple, list)) else (self.imgsz, self.imgsz)
            imgsz = max(shape)
            if rect_mode:  # resize long side to imgsz while maintaining aspect ratio
                if resize_short:  # resize short side to imgsz while maintaining aspect ratio
                    r = imgsz / min(h0, w0)  # ratio
                    if r != 1:  # if sizes are not equal
                        w, h = (math.ceil(w0 * r), imgsz) if h0 < w0 else (imgsz, math.ceil(h0 * r))
                        im = cv2.resize(im, (w, h), interpolation=cv2.INTER_LINEAR)
                else:
                    r = imgsz / max(h0, w0)  # ratio
                    if r != 1:  # if sizes are not equal
                        w, h = (min(math.ceil(w0 * r), imgsz), min(math.ceil(h0 * r), imgsz))
                        im = cv2.resize(im, (w, h), interpolation=cv2.INTER_LINEAR)
            elif (h0, w0) != shape:  # resize by stretching to the requested shape
                im = cv2.resize(im, shape[::-1], interpolation=cv2.INTER_LINEAR)
            if im.ndim == 2:
                im = im[..., None]

            # Add to buffer if training with augmentations
            if self.augment and self.cache != "ram":
                self.ims[i], self.im_hw0[i], self.im_hw[i] = im, (h0, w0), im.shape[:2]  # im, hw_original, hw_resized
                self.buffer.append(i)
                if 1 < len(self.buffer) >= self.max_buffer_length:  # prevent empty buffer
                    j = self.buffer.pop(0)
                    if self.cache != "ram":
                        self.ims[j], self.im_hw0[j], self.im_hw[j] = None, None, None

            return im, (h0, w0), im.shape[:2]

        return self.ims[i], self.im_hw0[i], self.im_hw[i]

    def cache_images(self) -> None:
        """Cache images to memory or disk for faster training."""
        indices = (
            list({label["source_index"]: i for i, label in enumerate(self.labels)}.values())
            if self.tile
            else range(self.ni)
        )
        if self.tile and self.cache == "ram":
            images = [None] * len(self.tile_counts)
            for i in indices:
                images[self.labels[i]["source_index"]] = self._load_source(i)
            self.source_images = self._ImageCache(images)
            self._source_image = (None, None)
            return
        b, gb = 0, 1 << 30  # bytes of cached images, bytes per gigabytes
        fcn, storage = (self.cache_images_to_disk, "Disk") if self.cache == "disk" else (self.load_image, "RAM")
        with ThreadPool(NUM_THREADS) as pool:
            results = pool.imap(fcn, indices)
            pbar = TQDM(zip(indices, results), total=len(indices), disable=LOCAL_RANK > 0)
            for i, x in pbar:
                if self.cache == "disk":
                    b += self.npy_files[i].stat().st_size if self.npy_files[i].exists() else 0  # failed writes unlink
                else:  # 'ram'
                    self.ims[i], self.im_hw0[i], self.im_hw[i] = x  # im, hw_orig, hw_resized = load_image(self, i)
                    b += self.ims[i].nbytes
                pbar.desc = f"{self.prefix}Caching images ({b / gb:.1f}GB {storage})"
            pbar.close()
        if self.cache == "ram":
            self.ims = self._ImageCache(self.ims)

    def cache_images_to_disk(self, i: int) -> None:
        """Save an image as an *.npy file for faster loading."""
        f = self.npy_files[i]
        if not f.exists() or f.stat().st_mtime < Path(self.im_files[i]).stat().st_mtime:  # missing or stale
            try:
                _replace_image(
                    f, lambda tmp: np.save(tmp, imread(self.im_files[i], flags=self.cv2_flag), allow_pickle=False)
                )
            except Exception as e:
                f.unlink(missing_ok=True)
                LOGGER.warning(f"{self.prefix}Failed to cache image {f}: {e}")

    def check_cache_disk(self, safety_margin: float = 0.1) -> bool:
        """Check if there's enough disk space for caching images.

        Args:
            safety_margin (float): Safety margin factor for disk space calculation.

        Returns:
            (bool): True if there's enough disk space, False otherwise.
        """
        b, gb = 0, 1 << 30  # bytes of cached images, bytes per gigabytes
        files = list(dict.fromkeys(self.im_files))
        n = min(len(files), 30)  # extrapolate from 30 random images
        for _ in range(n):
            im_file = random.choice(files)
            im = imread(im_file, flags=self.cv2_flag)
            if im is None:
                continue
            b += im.nbytes
            if not os.access(Path(im_file).parent, os.W_OK):
                self.cache = None
                LOGGER.warning(f"{self.prefix}Skipping caching images to disk, directory not writable")
                return False
        disk_required = b * len(files) / n * (1 + safety_margin)  # bytes required to cache dataset to disk
        total, _used, free = shutil.disk_usage(Path(self.im_files[0]).parent)
        if disk_required > free:
            self.cache = None
            LOGGER.warning(
                f"{self.prefix}{disk_required / gb:.1f}GB disk space required, "
                f"with {int(safety_margin * 100)}% safety margin but only "
                f"{free / gb:.1f}/{total / gb:.1f}GB free, not caching images to disk"
            )
            return False
        return True

    def check_cache_ram(self, safety_margin: float = 1.0) -> bool:
        """Check if there's enough RAM for caching images.

        Args:
            safety_margin (float): Safety margin factor for RAM calculation.

        Returns:
            (bool): True if there's enough RAM, False otherwise.
        """
        b, gb = 0, 1 << 30  # bytes of cached images, bytes per gigabytes
        indices = (
            list({label["source_index"]: i for i, label in enumerate(self.labels)}.values())
            if self.tile
            else range(self.ni)
        )
        n = min(len(indices), 30)  # extrapolate from 30 random source images
        for _ in range(n):
            i = random.choice(indices)
            b += (self._load_source(i) if self.tile else self.load_image(i)[0]).nbytes
        mem_required = b * len(indices) / n * (1 + safety_margin)  # bytes required to cache dataset into RAM
        mem = __import__("psutil").virtual_memory()
        if mem_required > mem.available:
            self.cache = None
            LOGGER.warning(
                f"{self.prefix}{mem_required / gb:.1f}GB RAM required to cache images "
                f"with {int(safety_margin * 100)}% safety margin but only "
                f"{mem.available / gb:.1f}/{mem.total / gb:.1f}GB available, not caching images"
            )
            return False
        return True

    def set_rectangle(self) -> None:
        """Sort images by aspect ratio and set batch shapes for rectangular training."""
        bi = np.floor(np.arange(self.ni) / self.batch_size).astype(int)  # batch index
        nb = bi[-1] + 1  # number of batches

        s = (
            np.asarray(self.labels.shapes_array)
            if isinstance(self.labels, MMapLabelSequence)
            else np.array([x["shape"] for x in self.labels])
        )  # hw
        ar = s[:, 0] / s[:, 1]  # aspect ratio
        irect = ar.argsort()
        if isinstance(self.labels, MMapLabelSequence):
            self.labels = self.labels.reordered(irect)
            self.im_files = self.labels.im_files
        else:
            self.im_files = [self.im_files[i] for i in irect]
            self.labels = [self.labels[i] for i in irect]
        ar = ar[irect]

        # Set training image shapes
        shapes = [[1, 1]] * nb
        for i in range(nb):
            ari = ar[bi == i]
            mini, maxi = ari.min(), ari.max()
            if maxi < 1:
                shapes[i] = [maxi, 1]
            elif mini > 1:
                shapes[i] = [1, 1 / mini]

        self.batch_shapes = np.ceil(np.array(shapes) * self.imgsz / self.stride + self.pad).astype(int) * self.stride
        self.batch = bi  # batch index of image

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Return transformed label information for given index."""
        current = index
        for attempt in range(self.data_retries + 1):
            try:
                return self.transforms(self.get_image_and_label(current))
            except (FileNotFoundError, OSError) as error:
                report = self._record_data_error(current, error, attempt)
                if attempt >= self.data_retries:
                    raise RuntimeError(
                        f"读取数据样本失败，原始索引={index}，图片={self.im_files[index]}，"
                        f"共尝试{attempt + 1}次，已重试{attempt}次；错误报告：{report}"
                    ) from error
                if self.augment and len(self) > 1:
                    current = self._replacement_index(current)
        raise RuntimeError("数据样本重试流程异常结束")

    def _replacement_index(self, failed_index: int) -> int:
        """从当前rank对应的近似分布式步长中选择替代样本。"""
        world_size = max(int(os.getenv("WORLD_SIZE", "1")), 1)
        rank = max(int(os.getenv("RANK", str(max(RANK, 0)))), 0) % world_size
        if self.rect and hasattr(self, "batch"):
            same_shape = np.flatnonzero(self.batch == self.batch[failed_index]).tolist()
            rank_candidates = [index for index in same_shape if index % world_size == rank]
            candidates = rank_candidates if len(rank_candidates) > 1 else same_shape
        else:
            candidates = range(rank, len(self), world_size)
        if len(candidates) <= 1:
            return failed_index if self.rect else (failed_index + 1) % len(self)
        replacement = candidates[random.randrange(len(candidates))]
        return replacement if replacement != failed_index else candidates[(candidates.index(replacement) + 1) % len(candidates)]

    def _record_data_error(self, index: int, error: Exception, attempt: int) -> Path:
        """为读取失败样本追加一条worker本地JSONL记录。"""
        worker = get_worker_info()
        worker_id = worker.id if worker is not None else 0
        if self._data_error_report is None:
            report_root = Path(tempfile.gettempdir()) / "ultralytics-data-errors"
            report_root.mkdir(parents=True, exist_ok=True)
            self._data_error_report = report_root / f"rank{max(RANK, 0)}-worker{worker_id}-pid{os.getpid()}.jsonl"
        record = {
            "time": time.time(),
            "rank": max(RANK, 0),
            "worker": worker_id,
            "index": int(index),
            "im_file": str(self.im_files[index]) if 0 <= index < len(self.im_files) else "",
            "attempt": int(attempt),
            "error": repr(error),
        }
        with open(self._data_error_report, "a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
        action = (
            f"正在重试（{attempt + 1}/{self.data_retries}）"
            if attempt < self.data_retries
            else "重试次数已耗尽"
        )
        LOGGER.warning(f"{self.prefix}读取样本失败，{action}：{record['im_file']}，{error}")
        return self._data_error_report

    def get_image_and_label(self, index: int, full: bool = False) -> dict[str, Any]:
        """Get and return label information from the dataset.

        Args:
            index (int): Index of the image to retrieve.
            full (bool): Return the original source and targets instead of a tile.

        Returns:
            (dict[str, Any]): Label dictionary with image and metadata.
        """
        label = deepcopy(self.labels[index])
        label.pop("shape", None)
        if full:
            for key in ("tile", "source_index", "source_shape"):
                label.pop(key, None)
            image = self._load_source(index)
            label["img"] = image if image.ndim == 3 else image[..., None]
            label["ori_shape"] = label["resized_shape"] = image.shape[:2]
        else:
            label["img"], label["ori_shape"], label["resized_shape"] = self.load_image(index)
        label["ratio_pad"] = (
            label["resized_shape"][0] / label["ori_shape"][0],
            label["resized_shape"][1] / label["ori_shape"][1],
        )
        if full:
            label["ratio_pad"] = (label["ratio_pad"], (0.0, 0.0))
        elif self.rect:
            label["rect_shape"] = self.batch_shapes[self.batch[index]]
        return self.update_labels_info(label)

    def __len__(self) -> int:
        """Return the length of the labels list for the dataset."""
        return len(self.labels)

    def get_class_counts(self, num_classes: int) -> np.ndarray | None:
        """紧凑元数据可用时返回缓存的类别计数。"""
        if not isinstance(self.labels, MMapLabelSequence) or not self.labels.summary_valid:
            return None
        counts = np.asarray(self.labels.summary.get("class_counts", ()), dtype=np.float32)
        counts = np.pad(counts, (0, max(0, num_classes - len(counts))))[:num_classes]
        if self.labels.include_class is not None:
            selected = np.zeros(num_classes, dtype=bool)
            selected[np.asarray(self.labels.include_class, dtype=int).ravel()] = True
            counts[~selected] = 0
        if self.labels.single_cls:
            counts = np.pad(np.array([counts.sum()], dtype=np.float32), (0, max(0, num_classes - 1)))[:num_classes]
        return counts

    def get_plot_labels(self) -> tuple[np.ndarray, np.ndarray] | None:
        """返回紧凑元数据中有上限的绘图抽样。"""
        if not isinstance(self.labels, MMapLabelSequence):
            return None
        root = self.labels.cache_dir
        boxes, cls = np.load(root / "plot_bboxes.npy"), np.load(root / "plot_cls.npy")
        if self.labels.include_class is not None:
            selected = (cls == self.labels.include_class).any(1)
            boxes, cls = boxes[selected], cls[selected]
        if self.labels.single_cls:
            cls[:] = 0
        return boxes, cls

    def get_max_num_obj(self) -> int | None:
        """返回缓存的单张图片最大目标数。"""
        if (
            not isinstance(self.labels, MMapLabelSequence)
            or not self.labels.summary_valid
            or self.labels.include_class is not None
        ):
            return None
        return int(self.labels.summary.get("max_num_obj", 0))

    def update_labels_info(self, label: dict[str, Any]) -> dict[str, Any]:
        """Customize your label format here."""
        return label

    def build_transforms(self, hyp: IterableSimpleNamespace):
        """Build the augmentation pipeline; subclasses must override this.

        Args:
            hyp (IterableSimpleNamespace): Hyperparameters for the transforms.

        Returns:
            (Compose): Composed transforms applied to each sample.

        Raises:
            NotImplementedError: If a subclass does not override this method.

        Examples:
            >>> from ultralytics.data.augment import Compose
            >>> from ultralytics.data.base import BaseDataset
            >>> class CustomDataset(BaseDataset):
            ...     def build_transforms(self, hyp):
            ...         return Compose([])  # add training or validation transforms here
        """
        raise NotImplementedError

    def get_labels(self) -> Sequence[dict[str, Any]]:
        """Users can customize their own format here.

        Examples:
            Ensure output is a dictionary with the following keys:
            >>> dict(
            ...     im_file=im_file,
            ...     shape=shape,  # format: (height, width)
            ...     cls=cls,
            ...     bboxes=bboxes,  # xywh
            ...     segments=segments,  # xy
            ...     keypoints=keypoints,  # xy
            ...     normalized=True,  # or False
            ...     bbox_format="xywh",  # or xyxy, ltwh
            ... )
        """
        raise NotImplementedError
