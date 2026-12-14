"""Shared CPU input preparation for training and raw-image prediction."""

import cv2
import numpy as np


def encode(sentence, enc):
    eot = enc.encoder["<|endoftext|>"]
    seq = [enc.encoder["<|startoftext|>"]] + enc.encode(sentence)[:15] + [eot]
    return np.array(seq + [0] * (17 - len(seq)), np.int32)


MEAN = [0.48145466, 0.4578275, 0.40821073]
STD = [0.26862954, 0.26130258, 0.27577711]


def warp_rgb(img, size):
    h, w = img.shape[:2]
    scale = min(size / h, size / w)
    bx, by = (size - w * scale) / 2, (size - h * scale) / 2
    a = np.float32([[0, 0], [w, 0], [0, h]])
    b = np.float32([[bx, by], [size - bx, by], [bx, size - by]])
    mat, inv = cv2.getAffineTransform(a, b), cv2.getAffineTransform(b, a)
    x = cv2.warpAffine(
        img, mat, (size, size), flags=cv2.INTER_CUBIC, borderValue=[v * 255 for v in MEAN]
    )
    return x, mat, inv


def image_input(img, size):
    x, mat, inv = warp_rgb(img, size)
    x = (x.astype(np.float32) / 255 - np.float32(MEAN)) / np.float32(STD)
    return x.transpose(2, 0, 1).copy(), mat, inv
