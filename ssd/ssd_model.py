"""A compact Single Shot MultiBox Detector (SSD) in TensorFlow / Keras 3.

Mirrors the detector family from the referenced tutorial: a MobileNetV2
backbone, a handful of prediction scales with anchor boxes, a multibox
loss with hard-negative mining, and NMS at inference time.

Everything is expressed with plain Keras layers plus a manual training
loop, so it runs on the TensorFlow 2.2x / Keras 3 stack without the
(largely unmaintained) TensorFlow Object Detection API.

Anchors and the ground-truth matching are computed with NumPy inside the
data pipeline, which keeps the graph simple and keeps training stable.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from keras import layers

IMAGE_SIZE = 192
# (feature-map stride, anchor side lengths as a fraction of the image)
ANCHOR_SPEC = [
    (16, (0.20, 0.32, 0.48)),
    (32, (0.55, 0.70, 0.85)),
    (64, (0.95,)),
]
IOU_POSITIVE = 0.5
IOU_NEGATIVE = 0.35
NEG_POS_RATIO = 3.0


# --------------------------------------------------------------------------- #
# Anchors
# --------------------------------------------------------------------------- #
def build_anchors(image_size: int = IMAGE_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(xyxy, cxcywh)`` anchors in normalised coordinates."""
    boxes: list[list[float]] = []
    for stride, scales in ANCHOR_SPEC:
        grid = image_size // stride
        for i in range(grid):
            for j in range(grid):
                cx = (j + 0.5) / grid
                cy = (i + 0.5) / grid
                for side in scales:
                    boxes.append([cx, cy, side, side])
    cxcywh = np.asarray(boxes, dtype=np.float32)
    xyxy = np.concatenate(
        [cxcywh[:, :2] - cxcywh[:, 2:] / 2, cxcywh[:, :2] + cxcywh[:, 2:] / 2], axis=1
    )
    return xyxy.astype(np.float32), cxcywh


# --------------------------------------------------------------------------- #
# Box maths
# --------------------------------------------------------------------------- #
def jaccard(box_a: np.ndarray, box_b: np.ndarray) -> np.ndarray:
    """IoU between ``(N,4)`` and ``(M,4)`` xyxy boxes -> ``(N,M)``."""
    tl = np.maximum(box_a[:, None, :2], box_b[None, :, :2])
    br = np.minimum(box_a[:, None, 2:], box_b[None, :, 2:])
    inter = np.clip(br - tl, 0.0, None).prod(axis=2)
    area_a = (box_a[:, 2] - box_a[:, 0]) * (box_a[:, 3] - box_a[:, 1])
    area_b = (box_b[:, 2] - box_b[:, 0]) * (box_b[:, 3] - box_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.maximum(union, 1e-9)


def encode_boxes(gt: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    """Anchor-relative offsets ``(t, 4)`` for ``(N,4)`` xyxy pairs."""
    acx, acy, aw, ah = (anchors[:, 0], anchors[:, 1], anchors[:, 2], anchors[:, 3])
    gcx = (gt[:, 0] + gt[:, 2]) / 2
    gcy = (gt[:, 1] + gt[:, 3]) / 2
    gw = gt[:, 2] - gt[:, 0]
    gh = gt[:, 3] - gt[:, 1]
    return np.stack(
        [
            (gcx - acx) / aw,
            (gcy - acy) / ah,
            np.log(np.maximum(gw, 1e-9) / aw),
            np.log(np.maximum(gh, 1e-9) / ah),
        ],
        axis=1,
    ).astype(np.float32)


def decode_boxes(pred: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    """Inverse of :func:`encode_boxes`: offsets -> xyxy boxes."""
    acx, acy, aw, ah = (anchors[:, 0], anchors[:, 1], anchors[:, 2], anchors[:, 3])
    cx = pred[:, 0] * aw + acx
    cy = pred[:, 1] * ah + acy
    w = np.exp(pred[:, 2]) * aw
    h = np.exp(pred[:, 3]) * ah
    return np.concatenate([cx[:, None] - w[:, None] / 2, cy[:, None] - h[:, None] / 2,
                           cx[:, None] + w[:, None] / 2, cy[:, None] + h[:, None] / 2], axis=1)


def sqrt_iou(box_a: np.ndarray, box_b: np.ndarray) -> np.ndarray:
    """Jaccard with the corners' IoU used for the SSD matching threshold."""
    return np.sqrt(np.clip(jaccard(box_a, box_b), 0.0, 1.0))


def match_targets(
    gt_boxes: np.ndarray,
    gt_labels: np.ndarray,
    anchors_xyxy: np.ndarray,
    anchors_cxcywh: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Assign every anchor a class (0 = background) and a box offset."""
    n_anchors = anchors_xyxy.shape[0]
    cls_target = np.zeros(n_anchors, dtype=np.int32)
    box_target = np.zeros((n_anchors, 4), dtype=np.float32)
    if gt_boxes.shape[0] == 0:
        return cls_target, box_target

    overlap = sqrt_iou(gt_boxes, anchors_xyxy)  # (num_gt, num_anchors)
    best_gt = overlap.argmax(axis=0)
    best_iou = overlap[best_gt, np.arange(n_anchors)]

    # Force every ground-truth box to own its best anchor.
    best_anchor = overlap.argmax(axis=1)
    best_gt[best_anchor] = np.arange(gt_boxes.shape[0])
    best_iou[best_anchor] = 1.0

    positive = best_iou >= IOU_POSITIVE
    cls_target[positive] = gt_labels[best_gt[positive]]
    box_target[positive] = encode_boxes(
        gt_boxes[best_gt[positive]], anchors_cxcywh[positive]
    )
    return cls_target, box_target


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def _head(x, num_anchors: int, num_classes: int, name: str):
    """Two separable convs, then class and box predictions for each anchor."""
    y = layers.SeparableConv2D(256, 3, padding="same", activation="relu", name=f"{name}_c1")(x)
    y = layers.SeparableConv2D(256, 3, padding="same", activation="relu", name=f"{name}_c2")(y)
    height, width = int(y.shape[1]), int(y.shape[2])
    cls = layers.Conv2D(num_anchors * (num_classes + 1), 3, padding="same",
                        name=f"{name}_cls")(y)
    box = layers.Conv2D(num_anchors * 4, 3, padding="same", name=f"{name}_box")(y)
    cls = layers.Reshape((height * width * num_anchors, num_classes + 1))(cls)
    box = layers.Reshape((height * width * num_anchors, 4))(box)
    return cls, box


def build_ssd(num_classes: int, image_size: int = IMAGE_SIZE):
    """Return a Keras model mapping an image to ``(class_logits, box_offsets)``."""
    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(image_size, image_size, 3), include_top=False, weights="imagenet"
    )
    # Reuse the backbone's own Input so the extracted layers stay connected
    # (Keras 3 rejects a graph built on a detached Input).
    inputs = backbone.input
    # 1/16 and 1/32 feature maps from the backbone.
    feat16 = backbone.get_layer("block_13_expand_relu").output
    feat32 = backbone.get_layer("out_relu").output

    # An extra 1/64 level made from the 1/32 map.
    extra = layers.Conv2D(256, 1, padding="same", activation="relu", name="extra_1")(feat32)
    extra = layers.SeparableConv2D(512, 3, strides=2, padding="same", activation="relu",
                                   name="extra_2")(extra)

    feats = [feat16, feat32, extra]
    cls_all, box_all = [], []
    for (stride, scales), feat in zip(ANCHOR_SPEC, feats):
        c, b = _head(feat, len(scales), num_classes, name=f"head_{stride}")
        cls_all.append(c)
        box_all.append(b)

    cls_logits = layers.Concatenate(axis=1, name="class_logits")(cls_all)
    box_offsets = layers.Concatenate(axis=1, name="box_offsets")(box_all)
    model = tf.keras.Model(inputs, [cls_logits, box_offsets], name="ssd_signs")
    return model


# --------------------------------------------------------------------------- #
# Loss
# --------------------------------------------------------------------------- #
def ssd_loss(
    cls_logits: tf.Tensor,
    box_offsets: tf.Tensor,
    cls_target: tf.Tensor,
    box_target: tf.Tensor,
) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
    """Multibox loss with hard-negative mining (3:1 ratio)."""
    positive = tf.cast(cls_target > 0, tf.float32)          # (batch, anchors)
    num_pos = tf.maximum(tf.reduce_sum(positive, axis=1), 1.0)  # (batch,)

    ce = tf.keras.losses.SparseCategoricalCrossentropy(
        from_logits=True, reduction="none"
    )(cls_target, cls_logits)  # (batch, anchors)

    # Hard-negative mining: keep the worst background anchors only.
    bg = tf.cast(cls_target == 0, tf.float32)
    worst_bg = ce * bg + (1.0 - bg) * 1e6           # positives parked out of range
    n_anchors = tf.cast(tf.shape(cls_target)[1], tf.float32)
    k = tf.cast(tf.minimum(n_anchors, tf.round(NEG_POS_RATIO * num_pos)), tf.int32)
    # Double argsort gives each anchor its rank in descending loss order.
    rank = tf.argsort(tf.argsort(worst_bg, direction="DESCENDING"), axis=1)
    mined = tf.cast(rank < k[:, None], tf.float32) * bg

    pos_loss = tf.reduce_sum(ce * positive, axis=1)
    neg_loss = tf.reduce_sum(ce * mined, axis=1)
    cls_loss = tf.reduce_sum(pos_loss + neg_loss) / tf.reduce_sum(num_pos)

    # Localisation: smooth-L1 over the positive anchors only.
    diff = tf.abs(box_offsets - box_target)
    smooth = tf.where(diff < 1.0, 0.5 * tf.square(diff), diff - 0.5)
    box_loss = tf.reduce_sum(tf.reduce_sum(smooth, axis=2) * positive) / tf.reduce_sum(num_pos)

    total = cls_loss + 2.0 * box_loss
    return total, cls_loss, box_loss


class SSDTrainer(tf.keras.Model):
    """Keras wrapper holding the detector and stepping the multibox loss."""

    def __init__(self, num_classes: int, image_size: int = IMAGE_SIZE, **kwargs):
        super().__init__(**kwargs)
        self.num_classes = num_classes
        self.image_size = image_size
        self.detector = build_ssd(num_classes, image_size)
        self.loss_tracker = tf.keras.metrics.Mean(name="loss")

    def call(self, inputs, training=False):
        return self.detector(inputs, training=training)

    def train_step(self, data):
        images, (cls_target, box_target) = data
        with tf.GradientTape() as tape:
            cls_logits, box_offsets = self(images, training=True)
            loss, _, _ = ssd_loss(cls_logits, box_offsets, cls_target, box_target)
        grads = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        self.loss_tracker.update_state(loss)
        return {"loss": self.loss_tracker.result()}

    @property
    def metrics(self):
        return [self.loss_tracker]


# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #
def detect(
    cls_logits: np.ndarray,
    box_offsets: np.ndarray,
    anchors_cxcywh: np.ndarray,
    score_threshold: float = 0.35,
    iou_threshold: float = 0.45,
) -> list[dict]:
    """Turn one image's raw outputs into a list of detections."""
    probabilities = tf.nn.softmax(cls_logits, axis=-1).numpy()
    labels = probabilities.argmax(axis=-1).astype(np.int32)
    scores = probabilities[np.arange(len(labels)), labels]
    boxes = decode_boxes(box_offsets, anchors_cxcywh)

    keep = (labels > 0) & (scores >= score_threshold)
    if not keep.any():
        return []
    boxes, labels, scores = boxes[keep], labels[keep], scores[keep]
    boxes = np.clip(boxes, 0.0, 1.0)

    chosen = tf.image.non_max_suppression(
        boxes, scores, max_output_size=10, iou_threshold=iou_threshold
    ).numpy()
    return [
        {"label": int(labels[i]), "score": float(scores[i]), "box": boxes[i].tolist()}
        for i in chosen
    ]
