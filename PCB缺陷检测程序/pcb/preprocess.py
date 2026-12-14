"""模块一（前半）：图像预处理——灰度化、滤波去噪、光照校正。

对应开题报告研究内容：针对工业采集图像中存在的噪声、光照不均以及位置偏移问题，
先对图像进行灰度化、滤波去噪和光照校正，为后续差分检测提供稳定输入。
"""

from typing import Dict

import cv2
import numpy as np

from .config import PreprocessConfig


def to_gray(img: np.ndarray) -> np.ndarray:
    """灰度化。"""
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def denoise(gray: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    """双边滤波去噪：平滑噪声同时保留导体边缘（相比高斯滤波更利于差分检测保边）。"""
    return cv2.bilateralFilter(
        gray, cfg.bilateral_d, cfg.bilateral_sigma_color, cfg.bilateral_sigma_space
    )


def illumination_correct(gray: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    """光照（平场）校正。

    原理：用大幅度高斯模糊估计背景照度场 bg，再做除法校正
        corrected = gray / bg * mean(bg)
    从而抑制光照不均造成的整体亮度漂移，避免差分结果出现大面积伪缺陷。
    """
    h, w = gray.shape[:2]
    sigma = max(8.0, cfg.illum_sigma_ratio * max(h, w))
    bg = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigma)
    mean = float(bg.mean()) or 1.0
    corrected = gray.astype(np.float32) / (bg + 1e-3) * mean
    return np.clip(corrected, 0, 255).astype(np.uint8)


def preprocess(img: np.ndarray, cfg: PreprocessConfig) -> Dict[str, np.ndarray]:
    """完整预处理链，返回各阶段图像（便于论文插图与调试）。"""
    gray = to_gray(img)
    denoised = denoise(gray, cfg)
    corrected = illumination_correct(denoised, cfg) if cfg.illum_enable else denoised
    return {"gray": gray, "denoised": denoised, "corrected": corrected}
