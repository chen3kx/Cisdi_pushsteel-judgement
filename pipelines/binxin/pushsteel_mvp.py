#!/usr/bin/env python3
"""Offline push-steel billet-arrival diagnosis for local video files.

The tool replays a video frame by frame, runs the steel-segmentation ONNX
model, and reproduces the *arrival* part of ``pushsteel/logic_process`` per
fluid (stream).  It writes a rendered video plus machine-readable JSONL
evidence so a missing/incorrect arrival event can be traced to the detector,
ROI, Y-line, or debounce stage.

Detection mode for the shipped model ``bx_steelSeg_input_704_*.onnx``
--------------------------------------------------------------------
The model's box output ``[1, N, 6]`` (xyxy, confidence, class) is accurate,
but its mask output ``[1, N, 176, 176]`` contains substantial background
activation outside each detection. For ROI overlap, each kept box is
rasterised as a rectangle and the overlap ratio is

    area(box ∩ roi_polygon) / area(box)

which is the same numerator/denominator semantics as the production mask
logic, evaluated on the reliable box geometry. For annotation only, each
raw model mask is clipped to its detection box, then its largest component
provides the contour and rotated visual box. This does not alter events.

Parameter names follow the site configuration JSON (``algorithmParamList``):
``conf``, ``overlap_ratio``, ``m_in_place_count_th``, ``m_tapping_count_th``.
"""

from __future__ import annotations

import json
import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

import math


def _dashed_line(image, pt1, pt2, color, thickness=3, dash=22, gap=14):
    """Draw a dashed line segment pt1->pt2 (used for per-fluid arrival lines)."""
    x1, y1 = pt1
    x2, y2 = pt2
    length = math.hypot(x2 - x1, y2 - y1)
    if length <= 0:
        return
    ux, uy = (x2 - x1) / length, (y2 - y1) / length
    dist = 0.0
    while dist < length:
        end = min(dist + dash, length)
        cv2.line(image,
                 (int(round(x1 + ux * dist)), int(round(y1 + uy * dist))),
                 (int(round(x1 + ux * end)), int(round(y1 + uy * end))),
                 color, thickness, cv2.LINE_AA)
        dist += dash + gap


# ============================ 本地排查配置 ============================
# 留空则自动在本脚本所在目录解析：视频取唯一 *.mp4，模型取 *.onnx。
# ROI 可用相机标签指定（2qh_left/2qh_right/3qh_left/3qh_right/5qh_left/5qh_right），
# 也可在命令行覆盖：python pushsteel_mvp.py 2qh_left
BASE_DIR = Path(__file__).resolve().parent
VIDEO_PATH: Path | None = None          # 例: BASE_DIR / "xxx.mp4"
ONNX_PATH: Path | None = None           # 例: BASE_DIR / "bx_steelSeg_input_704_260818.onnx"
ROI_TAG = "2qh_left"                    # 本段现场视频对应相机（流 1-4）
ROI_JSON_PATH: Path | None = None      # 指定后优先于 ROI_TAG
OUTPUT_DIR: Path | None = None          # 例: BASE_DIR / "output" / ROI_TAG
IMAGE_SIZE = 704
WRITE_ANNOTATED_VIDEO = True
# 该 ONNX 的 mask 分支经验证已退化（见模块说明），使用检测框矩形做 ROI 重叠。
USE_SEGMENTATION_MASKS = False
DRAW_MODEL_MASK_BOXES = True   # 仅用于标注：mask 先裁到检测框，再取主连通域外接框
# ======================================================================


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _config_root(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict) and isinstance(raw.get("data"), dict):
        return raw["data"]
    if isinstance(raw, dict):
        return raw
    raise ValueError("ROI parameter file must be a JSON object or an API response with data")


def _param_map(config: dict[str, Any]) -> dict[str, str]:
    values = (config.get("algorithmParamList")
              or config.get("algorithmParamPOList")
              or config.get("param")
              or [])
    if isinstance(values, dict):
        return {str(key): str(value) for key, value in values.items()}
    return {
        str(item["name"]): str(item.get("value", ""))
        for item in values
        if isinstance(item, dict) and item.get("name")
    }


def _roi_items(config: dict[str, Any]) -> list[dict[str, Any]]:
    return config.get("roiInfoSetExt") or config.get("roiInfoVOList") or []


def _polygon_mask(location: list[Any], image_shape: tuple[int, int]) -> np.ndarray | None:
    if len(location) < 6 or len(location) % 2:
        return None
    height, width = image_shape
    points = np.asarray(location, dtype=np.int32).reshape(-1, 2)
    mask = np.zeros((height, width), dtype=np.uint8)
    # The production C++ implementation uses cv::fillConvexPoly.
    cv2.fillConvexPoly(mask, points, 255)
    return mask


@dataclass
class Detection:
    index: int
    bbox: list[int]              # x1, y1, x2, y2 on the original video frame
    confidence: float
    area: int                    # pixels (rectangle area in bbox mode)
    global_overlap: float


class PushSteelArrivalLogic:
    """Python reproduction of the pushsteel per-fluid arrival logic only."""

    def __init__(self, roi_file: Path, image_shape: tuple[int, int, int]):
        self.raw_config = _config_root(_load_json(roi_file))
        self.params = _param_map(self.raw_config)
        self.height, self.width = image_shape[:2]
        self.roi_items = _roi_items(self.raw_config)

        self.fluids = [int(part.strip())
                       for part in self.params.get("fluid_str", "1,2,3,4").split(",")
                       if part.strip()]
        self.confidence_threshold = self._number(["conf"], 0.5)
        # 现场字段名为 overlap_ratio；保留 *_th 旧名作为回退。
        self.overlap_threshold = self._number(["overlap_ratio", "overlap_ratio_th"], 0.75)
        # 边界流（本配置 fluids 的最小/最大流号，如 1 与 4）可用更宽松的逐流 overlap。
        # 缺省 -1 表示与中流相同；仅对边界流生效，中流仍严格用 overlap_threshold。
        edge_th = self._number(["edge_overlap_ratio_th", "edge_overlap_ratio"], -1.0)
        self.edge_overlap_threshold = edge_th if edge_th > 0 else self.overlap_threshold
        # 边界流“插入深度”门槛：框底必须越过到位线至少该像素数才算到位，
        # 避免钢刚进入 ROI（仅越线几像素）就被点亮。0 表示与中流一致（仅接触即可）。
        self.edge_insert_px = self._number(["edge_insert_px"], 0.0, float)
        self.global_overlap_threshold = self._number(["global_overlap_threshold"], 0.3)
        self.min_steel_area = self._number(["min_steel_area"], 0, int)
        # 现场字段名为 m_in_place_count_th；保留 m_place_count_th 作为回退。
        self.place_threshold = self._number(["m_in_place_count_th", "m_place_count_th"], 5, int)
        self.decay_step = self._number(["alarm_decay_step"], 2, int)

        self.global_mask, self.global_polygon = self._load_global_roi()
        self.global_y_line = self._line_y("y_threshold")
        self.fluid_masks: dict[int, np.ndarray] = {}
        self.fluid_polygons: dict[int, list[Any]] = {}
        self.fluid_y_lines: dict[int, float] = {}
        self.fluid_line_segments: dict[int, tuple[int, int, int, int] | None] = {}
        for fluid in self.fluids:
            polygon = self._find("roi_{}".format(fluid), "POLYGON")
            if polygon is None:
                print("warning: fluid {} ROI not configured; it will be skipped".format(fluid),
                      file=sys.stderr)
                continue
            mask = _polygon_mask(polygon, (self.height, self.width))
            if mask is None:
                print("warning: fluid {} ROI is invalid; it will be skipped".format(fluid),
                      file=sys.stderr)
                continue
            self.fluid_masks[fluid] = mask
            self.fluid_polygons[fluid] = polygon
            line_y = self._line_y("line_{}".format(fluid))
            self.fluid_y_lines[fluid] = line_y if line_y >= 0 else self._line_y("line")
            segment = self._line_segment("line_{}".format(fluid))
            self.fluid_line_segments[fluid] = segment or self._line_segment("line")
        if not self.fluid_masks:
            raise ValueError("No valid roi_{stream} POLYGON entries were found")

        # Configuration scope = union of THIS file's fluid ROIs. A detection is
        # ignored entirely unless it lies inside this camera's own half, so each
        # config file only judges targets within its configured streams.
        self.scope_mask = np.zeros((self.height, self.width), dtype=np.uint8)
        for roi_mask in self.fluid_masks.values():
            self.scope_mask = cv2.bitwise_or(self.scope_mask, roi_mask)

        self.counts = {fluid: 0 for fluid in self.fluid_masks}
        self.states = {fluid: False for fluid in self.fluid_masks}
        valid = sorted(self.fluid_masks)
        self.edge_fluids = {valid[0], valid[-1]} if len(valid) >= 2 else set()

    def _number(self, names: list[str], default: float, cast=float) -> Any:
        for name in names:
            if name in self.params and self.params[name] != "":
                try:
                    return cast(self.params[name])
                except (TypeError, ValueError):
                    pass
        return default

    def _find(self, name: str, shape_type: str) -> list[Any] | None:
        for item in self.roi_items:
            if item.get("name") == name and item.get("shapeType") == shape_type:
                return item.get("location") or []
        return None

    def _line_y(self, name: str) -> float:
        # The production check is scalar: the first endpoint's y is the per-fluid
        # arrival threshold; the box bottom must reach it regardless of box x.
        location = self._find(name, "LINE")
        return float(location[1]) if location is not None and len(location) >= 2 else -1.0

    def _line_segment(self, name: str) -> tuple[int, int, int, int] | None:
        # Full drawn segment (x0,y0,x1,y1); used only for faithful visualisation.
        location = self._find(name, "LINE")
        if location is not None and len(location) >= 4:
            return int(location[0]), int(location[1]), int(location[2]), int(location[3])
        return None

    def _load_global_roi(self) -> tuple[np.ndarray, list[Any]]:
        polygon = self._find("roi", "POLYGON")
        mask = _polygon_mask(polygon or [], (self.height, self.width))
        if mask is not None:
            return mask, polygon or []
        full_frame = [0, 0, self.width - 1, 0, self.width - 1, self.height - 1, 0, self.height - 1]
        return _polygon_mask(full_frame, (self.height, self.width)), full_frame  # type: ignore[return-value]

    def _rect_roi_overlap(self, box: list[int], roi_mask: np.ndarray) -> float:
        """Fraction of the detection rectangle lying inside the ROI polygon."""
        x1, y1, x2, y2 = box
        area = (x2 - x1 + 1) * (y2 - y1 + 1)
        if area <= 0:
            return 0.0
        inside = int(cv2.countNonZero(roi_mask[y1:y2 + 1, x1:x2 + 1]))
        return inside / area

    def _update_state(self, fluid: int, single_in_place: bool) -> None:
        if single_in_place:
            self.counts[fluid] = min(self.place_threshold, self.counts[fluid] + 1)
            if self.counts[fluid] >= self.place_threshold:
                self.states[fluid] = True
            return
        self.counts[fluid] -= self.decay_step if self.states[fluid] else 1
        # C++ keeps detSignal=1 while the counter is exactly zero; only go LOW
        # once it crosses below zero.
        if self.counts[fluid] < 0:
            self.counts[fluid] = 0
            self.states[fluid] = False

    def process(self, predictions: np.ndarray) -> dict[str, Any]:
        kept: list[Detection] = []
        display_steels: list[Detection] = []   # 模型级展示框：只过 conf/面积/作业高度/与四绿框有交集，
                                               # 不受判定用全局ROI阈值裁剪（用于渲染第二根钢等）
        filtered = {"confidence": 0, "area": 0, "global_y": 0, "global_roi": 0, "out_of_scope": 0}
        for index, prediction in enumerate(predictions):
            confidence = float(prediction[4])
            if confidence < self.confidence_threshold:
                filtered["confidence"] += 1
                continue
            x1 = int(max(0, min(round(float(prediction[0])), self.width - 1)))
            y1 = int(max(0, min(round(float(prediction[1])), self.height - 1)))
            x2 = int(max(0, min(round(float(prediction[2])), self.width - 1)))
            y2 = int(max(0, min(round(float(prediction[3])), self.height - 1)))
            box = [x1, y1, x2, y2]
            area = (x2 - x1 + 1) * (y2 - y1 + 1)
            if area < self.min_steel_area or area == 0:
                filtered["area"] += 1
                continue
            if self.global_y_line >= 0 and y2 < self.global_y_line:
                filtered["global_y"] += 1
                continue
            # Configuration scope: ignore every detection outside this file's own
            # fluid ROIs (the other camera half / unrelated scene regions).
            scope_overlap = self._rect_roi_overlap(box, self.scope_mask)
            if scope_overlap <= 0.0:
                filtered["out_of_scope"] += 1
                continue
            # 模型级展示框：与四绿框有实际交集即纳入渲染（基于模型判钢，不被判定用ROI占比裁剪）。
            if scope_overlap > 0.03:
                display_steels.append(Detection(index, box, confidence, area, scope_overlap))
            global_overlap = self._rect_roi_overlap(box, self.global_mask)
            if global_overlap < self.global_overlap_threshold:
                filtered["global_roi"] += 1
                continue
            kept.append(Detection(index, box, confidence, area, global_overlap))

        fluid_results: dict[str, Any] = {}
        for fluid, roi_mask in self.fluid_masks.items():
            candidates = []
            fluid_th = self.edge_overlap_threshold if fluid in self.edge_fluids else self.overlap_threshold
            for detection in kept:
                ratio = self._rect_roi_overlap(detection.bbox, roi_mask)
                if ratio > fluid_th:  # 边界流用更宽松阈值；严格大于与 C++ 一致
                    candidates.append((detection, ratio))
            selected, selected_ratio = (
                max(candidates, key=lambda item: item[0].bbox[3]) if candidates else (None, 0.0))
            line_y = self.fluid_y_lines[fluid]
            insert_px = self.edge_insert_px if fluid in self.edge_fluids else 0.0
            single = selected is not None and (
                line_y < 0 or selected.bbox[3] >= line_y + insert_px)
            previous = self.states[fluid]
            self._update_state(fluid, single)
            fluid_results[str(fluid)] = {
                "candidate_count": len(candidates),
                "single_in_place": single,
                "in_place": self.states[fluid],
                "state_changed": previous != self.states[fluid],
                "place_counter": self.counts[fluid],
                "line_y": line_y if line_y >= 0 else None,
                "line_segment": list(self.fluid_line_segments[fluid])
                if self.fluid_line_segments.get(fluid) else None,
                "selected_detection_index": selected.index if selected else None,
                "selected_bbox": selected.bbox if selected else None,
                "selected_confidence": round(selected.confidence, 6) if selected else None,
                "selected_roi_overlap": round(selected_ratio, 6) if selected else 0.0,
            }
        return {"detections_kept": kept,
                "display_steels": display_steels,
                "filtered": filtered, "fluids": fluid_results}

    def draw_geometry(self, image: np.ndarray) -> None:
        # 全局 ROI 大框（天蓝色）按需求不绘制；仍保留可选全局 Y 线。
        if self.global_y_line >= 0:
            _dashed_line(image, (0, int(self.global_y_line)),
                         (self.width - 1, int(self.global_y_line)), (0, 165, 255), 2)
        for fluid, polygon in self.fluid_polygons.items():
            colour = (0, 255, 0) if not self.states[fluid] else (0, 128, 255)
            cv2.polylines(image, [np.asarray(polygon, dtype=np.int32).reshape(-1, 2)],
                          True, colour, 3 if self.states[fluid] else 2)
            segment = self.fluid_line_segments.get(fluid)
            threshold_y = self.fluid_y_lines[fluid]
            if segment is not None:
                # 到位线按需求画成虚线（真实配置的斜线段）。
                x0, y0, x1, y1 = segment
                line_colour = (0, 128, 255) if self.states[fluid] else (0, 255, 255)
                _dashed_line(image, (x0, y0), (x1, y1), line_colour, 3)
                cv2.circle(image, (x0, y0), 6, line_colour, -1)
                cv2.putText(image, "line_{} y_th={}".format(fluid, int(threshold_y)),
                            (x0 - 60, max(y0 - 14, 24)),
                            cv2.FONT_HERSHEY_SIMPLEX, .9, line_colour, 2, cv2.LINE_AA)
            elif threshold_y >= 0:
                # Fallback only when the JSON gives no 4-point segment.
                y = int(threshold_y)
                _dashed_line(image, (0, y), (self.width - 1, y), (0, 255, 255), 2)


class YoloSegOnnx:
    """Loads the model. Boxes are always returned; masks only when explicitly enabled."""

    def __init__(self, model_path: Path, image_size: tuple[int, int], want_masks: bool):
        import onnxruntime as ort

        available = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
        self.session = ort.InferenceSession(str(model_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [item.name for item in self.session.get_outputs()]
        self.image_size = image_size
        self.want_masks = want_masks
        print("ONNX providers: {}".format(self.session.get_providers()))

    def infer(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        original_height, original_width = frame.shape[:2]
        input_height, input_width = self.image_size
        gain = min(input_height / original_height, input_width / original_width)
        resized_width, resized_height = round(original_width * gain), round(original_height * gain)
        resized = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
        pad_x, pad_y = (input_width - resized_width) / 2, (input_height - resized_height) / 2
        image = cv2.copyMakeBorder(
            resized,
            int(round(pad_y - .1)), int(round(pad_y + .1)),
            int(round(pad_x - .1)), int(round(pad_x + .1)),
            cv2.BORDER_CONSTANT, value=(114, 114, 114))
        tensor = np.ascontiguousarray(
            image[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32)[None] / 255.0
        outputs = self.session.run(self.output_names, {self.input_name: tensor})
        if len(outputs) < 1:
            raise RuntimeError("Model has no outputs")
        boxes = np.squeeze(outputs[0], axis=0)
        if boxes.ndim != 2 or boxes.shape[1] < 6:
            raise RuntimeError(
                "Unsupported detection output shape {}, expected [1,N,>=6]".format(outputs[0].shape))
        boxes = boxes.copy()
        boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - pad_x) / gain).clip(0, original_width - 1)
        boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - pad_y) / gain).clip(0, original_height - 1)

        raw_masks = None
        if self.want_masks:
            if len(outputs) < 2:
                raise RuntimeError("Mask annotation requested but model exposes no mask output")
            mask_logits = np.squeeze(outputs[1], axis=0)
            if (mask_logits.ndim != 3 or len(boxes) != len(mask_logits)):
                raise RuntimeError(
                    "Unsupported mask shape {}, expected [1,N,H,W] aligned with boxes".format(
                        outputs[1].shape))
            raw_masks = mask_logits
        return boxes[:, :6], raw_masks


# 可视化：在模型检测框内对白热钢芯取最小外接旋转矩形，得到贴合钢方向的斜框；
# 仅对“被某流选中”的钢绘制。纯渲染，不参与判定。
STEEL_BOX_MARGIN = 1.0    # 斜框直接取热钢 1%–99% 分位范围，贴合钢体（调优后不再外扩）
BOX_COAST_FRAMES = 4     # 短暂丢失保留帧数（约0.16s@25fps）
# 仅当检测框与“四条流道绿框并集”有足够交集才画框+置信度（基于模型判钢，
# 但仍排除远端辊道辉光等几乎不在流道内的大框）。纯渲染门限，不参与判定。
STEEL_DRAW_SCOPE_OVERLAP = 0.35
# 渲染层旋转框 NMS：两个框 IoU 超过该值视为对同一根钢的重复检测，只保留一个。
STEEL_BOX_NMS_IOU = 0.35


def _measure_steel(frame: np.ndarray, bbox: list[int], locked_theta: float | None = None):
    """提取检测框内热钢像素并测量旋转矩形。

    投影一致性：所有帧统一在 locked_theta 方向上投影，使长度/位置逐帧可比，
    不会因角度逐帧跳变而“忽长忽短”。locked_theta=None 时按热像素自估方向。
    返回 (cx, cy, length, short, theta_measured, theta_self) 或 None。仅用于可视化。"""
    x1, y1, x2, y2 = bbox
    x1 = max(0, x1); y1 = max(0, y1)
    x2 = min(frame.shape[1] - 1, x2); y2 = min(frame.shape[0] - 1, y2)
    ww, hh = x2 - x1 + 1, y2 - y1 + 1
    if ww < 8 or hh < 8:
        return None
    crop = frame[y1:y2 + 1, x1:x2 + 1]
    v = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[:, :, 2]
    bb, rr = crop[:, :, 0].astype(np.int16), crop[:, :, 2].astype(np.int16)
    raw_hot = ((v >= 180) & ((rr - bb) >= 8)).astype(np.uint8)
    # 25x25 膨胀仅用于沿长轴连接刀片暗缝，保证长度测量不被截断
    hot = raw_hot * 255
    hot = cv2.morphologyEx(hot, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    nlab, labels, stats, _ = cv2.connectedComponentsWithStats(hot)
    box_area = ww * hh
    seg_ids = [c for c in range(1, nlab) if stats[c, cv2.CC_STAT_AREA] >= 0.02 * box_area]
    if not seg_ids:
        return None
    c_main = max(seg_ids, key=lambda c: stats[c, cv2.CC_STAT_AREA])

    def seg_points(c):
        ys, xs = np.where(labels == c)
        return np.column_stack([xs, ys]).astype(np.float64)

    # 门控方向：锁定优先（逐帧统一）；首帧无锁时用最大段图像矩自估。
    if locked_theta is not None:
        gate_theta = locked_theta
    else:
        mm = np.zeros(hot.shape, np.uint8)
        mm[labels == c_main] = 1
        mo = cv2.moments(mm, binaryImage=True)
        gate_theta = math.degrees(0.5 * math.atan2(2.0 * mo["mu11"], mo["mu20"] - mo["mu02"]))
        gate_theta = (gate_theta + 90.0) % 180.0 - 90.0
    ug_rad = math.radians(gate_theta)
    ug = np.array([math.cos(ug_rad), math.sin(ug_rad)])
    vg = np.array([-ug[1], ug[0]])
    Pm = seg_points(c_main)
    cmn = Pm.mean(0)
    t1m, t2m = Pm @ ug, Pm @ vg
    half2 = (t2m.max() - t2m.min()) / 2.0
    mlen = t1m.max() - t1m.min()
    rel_lo, rel_hi = -mlen * 0.4, mlen * 2.3   # 沿轴跨刀片暗缝、连到同一根钢远端
    agg = np.zeros(hot.shape, np.uint8)
    for c in seg_ids:
        P = seg_points(c)
        rel = P.mean(0) - cmn
        mc1, mc2 = rel @ ug, rel @ vg
        if c == c_main or (rel_lo <= mc1 <= rel_hi and abs(mc2) <= half2 * 1.8):
            agg[labels == c] = 1
    # 聚合掩膜的自然方向（自估），供跟踪器极慢校正锁定方向。
    mo2 = cv2.moments(agg, binaryImage=True)
    self_theta = math.degrees(0.5 * math.atan2(2.0 * mo2["mu11"], mo2["mu20"] - mo2["mu02"]))
    self_theta = (self_theta + 90.0) % 180.0 - 90.0
    measure_theta = locked_theta if locked_theta is not None else self_theta
    # 在测量轴上投影。长度取膨胀聚合掩膜（跨刀片暗缝）；宽度取未膨胀核心，贴合钢体。
    ma = math.radians(measure_theta)
    u2 = np.array([math.cos(ma), math.sin(ma)])
    v2 = np.array([-u2[1], u2[0]])
    ys, xs = np.where(agg > 0)
    Q = np.column_stack([xs, ys]).astype(np.float64)
    if len(Q) < 80:
        return None
    q1 = Q @ u2
    lo1, hi1 = np.percentile(q1, 1.5), np.percentile(q1, 98.5)
    length = float(hi1 - lo1)

    # 宽度：用更亮的热钢芯 V≥200（V180 会把钢旁暗红热雾吃进来，实测同规格三根
    # 在 V200 下宽度收敛、极差仅~10px），只取主段、5%–95% 分位，贴合钢体。
    width_hot = ((v >= 200) & ((rr - bb) >= 8)).astype(np.uint8)
    raw_n, raw_lab, raw_st, _ = cv2.connectedComponentsWithStats(width_hot)
    if raw_n <= 1:
        return None
    rc_main = 1 + int(np.argmax(raw_st[1:, cv2.CC_STAT_AREA]))
    rys, rxs = np.where(raw_lab == rc_main)
    R = np.column_stack([rxs, rys]).astype(np.float64)
    r2 = R @ v2
    rlo, rhi = np.percentile(r2, 5), np.percentile(r2, 95)
    short = float(rhi - rlo)

    # 中心：沿长轴取聚合段中点，沿短轴取核心中点
    mid1 = (lo1 + hi1) / 2.0
    mid2 = (rlo + rhi) / 2.0
    cc = u2 * mid1 + v2 * mid2
    return (float(cc[0] + x1), float(cc[1] + y1), length, short, measure_theta, self_theta)


def _rect_corners(rect):
    """由 (cx,cy,long,short,theta_deg) 生成四个整型角点（长短轴已含外扩）。"""
    cx, cy, length, short, theta = rect
    rad = math.radians(theta)
    ux, uy = math.cos(rad), math.sin(rad)          # 长轴单位向量
    vx, vy = -uy, ux                               # 短轴单位向量
    hlx, hly = ux * length / 2.0, uy * length / 2.0
    hsx, hsy = vx * short / 2.0, vy * short / 2.0
    pts = [(cx + hlx + hsx, cy + hly + hsy),
           (cx + hlx - hsx, cy + hly - hsy),
           (cx - hlx - hsx, cy - hly - hsy),
           (cx - hlx + hsx, cy - hly + hsy)]
    return np.asarray(pts, dtype=np.int32)


def _rot_poly_iou(poly_a: np.ndarray, poly_b: np.ndarray, scale: float = 0.25) -> float:
    """两个旋转四边形的 IoU。在二者联合包围盒内降采样栅格化，准确、开销小（渲染层用）。"""
    pa, pb = np.asarray(poly_a, np.float64), np.asarray(poly_b, np.float64)
    allpts = np.vstack([pa, pb])
    x_min, y_min = allpts[:, 0].min(), allpts[:, 1].min()
    x_max, y_max = allpts[:, 0].max(), allpts[:, 1].max()
    w = max(int(math.ceil((x_max - x_min) * scale)) + 2, 2)
    h = max(int(math.ceil((y_max - y_min) * scale)) + 2, 2)
    ma = np.zeros((h, w), np.uint8)
    mb = np.zeros((h, w), np.uint8)
    def to_local(p):
        q = (p - np.array([x_min, y_min])) * scale
        return np.round(q).astype(np.int32)
    cv2.fillPoly(ma, [to_local(pa)], 1)
    cv2.fillPoly(mb, [to_local(pb)], 1)
    inter = int((ma & mb).sum())
    if inter == 0:
        return 0.0
    union = int((ma | mb).sum())
    return inter / max(union, 1)


# 被推钢机立柱遮挡、轴向指向画面深处的斜钢：用透视梯形把整根钢补到所属流道末尾。
# 远端锚定流道绿框“末尾短边”，近端用检测端，宽度按流道近/远截面宽度比例透视收窄。
_PERSPECTIVE_MIN_UP = 0.30     # 钢轴向朝上(深入)分量阈值，低于它视为水平钢不补
_PERSPECTIVE_MIN_OWN = 0.45    # 检测框在所属单流绿框内占比阈值
_PERSPECTIVE_MIN_GAP = 120.0   # 检测端距流道末尾至少该像素才需要补
_PERSPECTIVE_MAX_FAR_HW = 0.6  # 远端半宽不超过近端的该比例（护栏）


def _span_width(poly: np.ndarray, y: float):
    """流道多边形在水平行 y 处的截面 (x_min,x_max)，作为透视尺度参照。"""
    xs = []
    for i in range(len(poly)):
        ax, ay = poly[i]; bx, by = poly[(i + 1) % len(poly)]
        if abs(by - ay) < 1e-6:
            continue
        if (ay - y) * (by - y) <= 0:
            t = (y - ay) / (by - ay)
            if -0.02 <= t <= 1.02:
                xs.append(ax + t * (bx - ax))
    return (min(xs), max(xs)) if len(xs) >= 2 else None


def _fluid_far_end(poly: np.ndarray) -> np.ndarray:
    """流道末尾（最靠上）短边的中点：取最上顶点与其两个不同邻居的中心。"""
    k = int(np.argmin(poly[:, 1]))
    top = poly[k]
    neigh = []
    n = len(poly)
    for j in (k - 1, k + 1, k + 2, k - 2):
        q = poly[j % n]
        far_q = abs(q[0] - top[0]) + abs(q[1] - top[1]) > 2
        fresh = all(abs(q[0] - r[0]) + abs(q[1] - r[1]) > 2 for r in neigh)
        if far_q and fresh:
            neigh.append(q)
        if len(neigh) == 2:
            break
    return (neigh[0] + neigh[1]) / 2.0 if len(neigh) == 2 else top


def _cap_end_by_perspective(poly: np.ndarray, near_c: np.ndarray) -> np.ndarray:
    """钢中心在“近截面”的相对横向位置 → 线性映射到流道远端帽边上的位置。
    钢随平移移动时，远端在帽边上同步滑动，而不是钉死在流道消失顶点。"""
    k = int(np.argmin(poly[:, 1]))
    n = len(poly)
    neigh = []
    for j in (k - 1, k + 1, k + 2, k - 2):
        q = poly[j % n]
        if abs(q[0] - poly[k][0]) + abs(q[1] - poly[k][1]) > 2 and \
           all(abs(q[0] - r[0]) + abs(q[1] - r[1]) > 2 for r in neigh):
            neigh.append(q)
        if len(neigh) == 2:
            break
    if len(neigh) != 2:
        return _fluid_far_end(poly)
    cap_l, cap_r = (neigh[0], neigh[1]) if neigh[0][0] <= neigh[1][0] else (neigh[1], neigh[0])
    span = _span_width(poly, float(near_c[1]))
    if not span or span[1] - span[0] < 1:
        return (cap_l + cap_r) / 2.0
    frac = (float(near_c[0]) - span[0]) / (span[1] - span[0])
    frac = min(max(frac, 0.0), 1.0)
    return cap_l + frac * (cap_r - cap_l)


def _cap_vertices(poly: np.ndarray):
    """流道远端帽边的两个顶点（最上顶点的两个不同邻居），按 x 排序返回。"""
    k = int(np.argmin(poly[:, 1]))
    neigh = []
    n = len(poly)
    for j in (k - 1, k + 1, k + 2, k - 2):
        q = poly[j % n]
        if abs(q[0] - poly[k][0]) + abs(q[1] - poly[k][1]) > 2 and \
           all(abs(q[0] - r[0]) + abs(q[1] - r[1]) > 2 for r in neigh):
            neigh.append(q)
        if len(neigh) == 2:
            break
    if len(neigh) != 2:
        return None
    a, b = neigh
    return (a, b) if a[0] <= b[0] else (b, a)


def _track_length_rect(logic: "PushSteelArrivalLogic", rect, bbox):
    """钢被推钢机遮挡时：保持等宽斜框，沿钢方向把长度延长到所属流道远端帽边，
    即“默认钢材长度＝当前轨道可见长度”。返回新的旋转矩形参数；不满足条件返回 None。"""
    cx, cy, length, short, theta = rect
    rad = math.radians(theta)
    ux, uy = math.cos(rad), math.sin(rad)
    if uy > 0:
        ux, uy = -ux, -uy                 # u 指向画面上方(深入流道)
    if -uy < _PERSPECTIVE_MIN_UP:
        return None
    owner, best = None, 0.0
    for f, msk in logic.fluid_masks.items():
        ov = logic._rect_roi_overlap(bbox, msk)
        if ov > best:
            owner, best = f, ov
    if owner is None or best < _PERSPECTIVE_MIN_OWN:
        return None
    poly = np.asarray(logic.fluid_polygons[owner]).reshape(-1, 2).astype(np.float64)
    cap = _cap_vertices(poly)
    if cap is None:
        return None
    near_c = np.array([cx - ux * length / 2.0, cy - uy * length / 2.0])
    # 远端：钢横向位置透视映射到流道帽边上的点（必在帽边上、随钢平移滑动）。
    far_c = _cap_end_by_perspective(poly, near_c)
    if far_c[1] > near_c[1] - _PERSPECTIVE_MIN_GAP:
        return None                     # 检测端已接近帽边，无需延长
    axis = far_c - near_c
    new_length = float(np.linalg.norm(axis))
    if new_length < length * 1.15:
        return None                     # 检测框已基本覆盖轨道长度（非遮挡截断），不延长
    new_center = (far_c + near_c) / 2.0
    new_theta = math.degrees(math.atan2(axis[1], axis[0]))
    new_theta = (new_theta + 90.0) % 180.0 - 90.0
    return (float(new_center[0]), float(new_center[1]), new_length, short, new_theta)


def _perspective_quad(logic: "PushSteelArrivalLogic", rect, bbox):
    """返回补全整根钢的透视四边形；不满足条件返回 None。仅用于可视化。"""
    cx, cy, length, short, theta = rect
    rad = math.radians(theta)
    ux, uy = math.cos(rad), math.sin(rad)
    if uy > 0:
        ux, uy = -ux, -uy                 # u 指向画面上方(深入流道)
    if -uy < _PERSPECTIVE_MIN_UP:
        return None
    # 所属流道：框内占比最大且达标的单流绿框
    owner, best = None, 0.0
    for f, msk in logic.fluid_masks.items():
        ov = logic._rect_roi_overlap(bbox, msk)
        if ov > best:
            owner, best = f, ov
    if owner is None or best < _PERSPECTIVE_MIN_OWN:
        return None
    poly = np.asarray(logic.fluid_polygons[owner]).reshape(-1, 2).astype(np.float64)
    near_c = np.array([cx - ux * length / 2.0, cy - uy * length / 2.0])
    hw = short / 2.0
    # 远端＝钢横向位置透视映射到流道帽边上的点（随钢平移滑动，不钉死消失顶点）。
    end_c = _cap_end_by_perspective(poly, near_c)
    if end_c[1] > near_c[1] - _PERSPECTIVE_MIN_GAP:
        return None                     # 检测端已接近流道末尾，无需补
    d = end_c - near_c
    d = d / max(np.linalg.norm(d), 1e-6)
    nrm = np.array([-d[1], d[0]])
    sw_near = _span_width(poly, near_c[1])
    sw_far = _span_width(poly, end_c[1])
    ratio = ((sw_far[1] - sw_far[0]) / (sw_near[1] - sw_near[0])
             if sw_near and sw_far and (sw_near[1] - sw_near[0]) > 1 else 0.3)
    ratio = min(max(ratio, 0.12), _PERSPECTIVE_MAX_FAR_HW)
    fhw = max(hw * ratio, 10.0)
    return np.asarray([near_c + nrm * hw, near_c - nrm * hw,
                       end_c - nrm * fhw, end_c + nrm * fhw], dtype=np.int32)


class BoxSmoother:
    """跨帧跟踪 + 投影一致平滑。仅渲染用。

    物理约束：钢沿轨道平移时方向恒定、真实长度恒定，只有位置变化。
    对每根钢：锁定方向 theta_lock，长度只在锁定方向上取历史最长 L_max，
    中心实时跟随，短边/置信度慢平滑，方向仅极慢校正（逐帧<0.1°，不可见），
    消除“忽长忽短、扭来扭去”。"""

    POS_ALPHA = 0.55       # 中心跟随速度（较快，实时）
    SMOOTH_ALPHA = 0.25    # 短边/置信度平滑（较慢，稳定）
    THETA_ALPHA = 0.015    # 锁定方向极慢校正（仅修持续偏差，不产生可见抖动）
    THETA_DRIFT = 8.0      # 仅当自估方向偏差超过该度数才允许慢校正

    def __init__(self, coast: int = BOX_COAST_FRAMES):
        self.coast = coast
        self._id = 0
        self.frame_no = 0
        self.tracks: dict[int, dict[str, Any]] = {}
        # 轨迹坟场：保存被删除轨迹的锁定方向与最长长度，供短时间内同位置的同一根钢继承。
        self.graveyard: list[dict[str, Any]] = []
        self.grave_life = 60          # 重现窗口（帧，约2.4s@25fps）
        self.grave_dist = 260.0       # 中心曼哈顿距离门限（像素）

    @staticmethod
    def _iou(a: list[int], b: list[int]) -> float:
        ax1, ay1, ax2, ay2 = a; bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0, ix2 - ix1 + 1), max(0, iy2 - iy1 + 1)
        inter = iw * ih
        if inter <= 0:
            return 0.0
        union = (ax2 - ax1 + 1) * (ay2 - ay1 + 1) + (bx2 - bx1 + 1) * (by2 - by1 + 1) - inter
        return inter / union

    def _raw(self, frame: np.ndarray, det: Detection, lock: float | None):
        mz = _measure_steel(frame, det.bbox, lock)
        if mz is None:
            return None
        cx, cy, length, short, theta, self_theta = mz
        return (cx, cy, length, short, theta, self_theta, det.confidence)

    def update(self, frame: np.ndarray, detections: list[Detection]) -> dict[int, tuple]:
        self.frame_no += 1
        unused = set(self.tracks)
        pairs = []
        for det in detections:
            for tid in list(unused):
                ov = self._iou(det.bbox, self.tracks[tid]["bbox"])
                if ov > 0.3:
                    pairs.append((ov, det.index, tid))
        pairs.sort(reverse=True)
        idx_to_tid: dict[int, int] = {}
        for _, idx, tid in pairs:
            if idx in idx_to_tid or tid not in unused:
                continue
            idx_to_tid[idx] = tid
            unused.discard(tid)

        out: dict[int, tuple] = {}
        for det in detections:
            tid = idx_to_tid.get(det.index)
            if tid is None:
                rfree = self._raw(frame, det, None)
                if rfree is None:
                    continue
                cx, cy, length, short, theta, self_theta, conf = rfree
                inherit = None
                for gi, gv in enumerate(self.graveyard):
                    if self.frame_no - gv["f"] > self.grave_life:
                        continue
                    if abs(cx - gv["cx"]) + abs(cy - gv["cy"]) <= self.grave_dist:
                        inherit = gi
                        break
                self._id += 1
                tid = self._id
                if inherit is not None:
                    gv = self.graveyard.pop(inherit)
                    theta_lock = gv["theta"]
                    rlock = self._raw(frame, det, theta_lock)
                    if rlock is not None:
                        cx, cy, length, short, theta, self_theta, conf = rlock
                    l_max = max(length, gv["lmax"])
                else:
                    theta_lock = self_theta
                    l_max = length
                self.tracks[tid] = {
                    "cx": cx, "cy": cy, "theta_lock": theta_lock,
                    "l_max": l_max, "short": short, "conf": conf,
                    "bbox": det.bbox, "miss": 0}
            else:
                tr = self.tracks[tid]
                r = self._raw(frame, det, tr["theta_lock"])
                if r is None:
                    tr["miss"] += 1
                else:
                    cx, cy, length, short, theta, self_theta, conf = r
                    tr["cx"] += self.POS_ALPHA * (cx - tr["cx"])
                    tr["cy"] += self.POS_ALPHA * (cy - tr["cy"])
                    if length > tr["l_max"] * 1.005:
                        tr["l_max"] = length
                    tr["short"] += self.SMOOTH_ALPHA * (short - tr["short"])
                    tr["conf"] += self.SMOOTH_ALPHA * (conf - tr["conf"])
                    drift = (self_theta - tr["theta_lock"] + 90.0) % 180.0 - 90.0
                    if abs(drift) > self.THETA_DRIFT:
                        tr["theta_lock"] = (tr["theta_lock"] + self.THETA_ALPHA * drift
                                            + 90.0) % 180.0 - 90.0
                    tr["bbox"] = det.bbox
                    tr["miss"] = 0
            tr = self.tracks[tid]
            rect = (tr["cx"], tr["cy"],
                    tr["l_max"] * STEEL_BOX_MARGIN, tr["short"] * STEEL_BOX_MARGIN,
                    tr["theta_lock"])
            out[det.index] = (rect, tr["conf"])

        for tid in list(unused):
            self.tracks[tid]["miss"] += 1
            if self.tracks[tid]["miss"] > self.coast:
                tr = self.tracks.pop(tid)
                self.graveyard.append({
                    "f": self.frame_no, "cx": tr["cx"], "cy": tr["cy"],
                    "theta": tr["theta_lock"], "lmax": tr["l_max"]})
        self.graveyard = [g for g in self.graveyard
                          if self.frame_no - g["f"] <= self.grave_life]
        return out


def _mask_outline_box(raw_mask: np.ndarray, bbox: list[int], image_shape: tuple[int, ...]
                      ) -> tuple[np.ndarray, np.ndarray] | None:
    """Project one model mask into its detection box; return main contour and rotated box."""
    height, width = image_shape[:2]
    x1, y1, x2, y2 = bbox
    box_width, box_height = x2 - x1 + 1, y2 - y1 + 1
    if box_width < 3 or box_height < 3:
        return None
    gain = min(IMAGE_SIZE / height, IMAGE_SIZE / width)
    pad_x = (IMAGE_SIZE - round(width * gain)) / 2
    pad_y = (IMAGE_SIZE - round(height * gain)) / 2
    sx1 = max(0, min(IMAGE_SIZE - 1, round(x1 * gain + pad_x)))
    sy1 = max(0, min(IMAGE_SIZE - 1, round(y1 * gain + pad_y)))
    sx2 = max(sx1 + 1, min(IMAGE_SIZE, round((x2 + 1) * gain + pad_x)))
    sy2 = max(sy1 + 1, min(IMAGE_SIZE, round((y2 + 1) * gain + pad_y)))
    model_mask = cv2.resize(raw_mask, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
    crop = model_mask[sy1:sy2, sx1:sx2]
    if crop.size == 0:
        return None
    projected = cv2.resize(crop, (box_width, box_height), interpolation=cv2.INTER_LINEAR)
    binary = (projected > 0.0).astype(np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count < 2:
        return None
    component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[component, cv2.CC_STAT_AREA] < max(16, 0.01 * box_width * box_height):
        return None
    contour = max(cv2.findContours((labels == component).astype(np.uint8),
                                  cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
                  key=cv2.contourArea)
    contour = contour + np.array([[[x1, y1]]], dtype=np.int32)
    rotated = cv2.boxPoints(cv2.minAreaRect(contour)).round().astype(np.int32)
    return contour, rotated


def _render(frame: np.ndarray, result: dict[str, Any], logic: PushSteelArrivalLogic,
            selected_indices: set[int], smoother: BoxSmoother | None = None,
            raw_masks: np.ndarray | None = None) -> np.ndarray:
    image = frame.copy()
    # 绘制对象＝模型判出的钢（display_steels），不被判定用的 ROI 占比阈值裁剪。
    steels = result.get("display_steels") or result["detections_kept"]
    if smoother is not None:
        smoothed = smoother.update(frame, steels)
    # 第一步：收集所有通过 scope 门限的候选框（不立即绘制）。
    candidates = []   # (priority, is_selected, pts, conf_show, mask_contour)
    for det in steels:
        # 与四绿框并集交集不足（远端辊道辉光、画面边缘碎段）不画。大框本身不显示。
        if logic._rect_roi_overlap(det.bbox, logic.scope_mask) < STEEL_DRAW_SCOPE_OVERLAP:
            continue
        is_selected = det.index in selected_indices
        contour = None
        if raw_masks is not None:
            geometry = _mask_outline_box(raw_masks[det.index], det.bbox, frame.shape)
            if geometry is None:
                continue
            contour, pts = geometry
            conf_show = det.confidence
        elif smoother is not None and det.index in smoothed:
            rect, conf_show = smoothed[det.index]
            pts = _rect_corners(rect)
        else:
            mz = _measure_steel(frame, det.bbox)
            if mz is None:
                continue
            cx, cy, length, short, theta, self_theta = mz
            rect = (cx, cy, length * STEEL_BOX_MARGIN, short * STEEL_BOX_MARGIN, self_theta)
            conf_show = det.confidence
            pts = _rect_corners(rect)
        # 排序优先级：选中红框永远保留；其余按置信度
        priority = (1 if is_selected else 0, float(conf_show))
        candidates.append((priority, is_selected, pts, conf_show, contour))

    # 第二步：旋转框 NMS——同一区域只保留优先级最高的一个，消除重叠/重复检测框。
    candidates.sort(key=lambda c: c[0], reverse=True)
    kept = []
    for cand in candidates:
        _, is_sel, pts, _, _ = cand
        duplicate = False
        for _, _, kpts, _, _ in kept:
            if _rot_poly_iou(pts, kpts) > STEEL_BOX_NMS_IOU:
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)

    # 第三步：绘制去重后的框。
    for _, is_selected, pts, conf_show, contour in kept:
        colour = (0, 0, 255) if is_selected else (0, 140, 255)
        if contour is not None:
            cv2.drawContours(image, [contour], -1, colour, 2, cv2.LINE_AA)
        cv2.polylines(image, [pts], True, colour, 3 if is_selected else 2, cv2.LINE_AA)
        anchor = pts[np.argmin(pts[:, 1] + pts[:, 0] * 0.15)]
        label = "{:.2f}".format(conf_show)
        lx, ly = int(anchor[0]), max(int(anchor[1]) - 8, 22)
        cv2.putText(image, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX,
                    .8 if is_selected else .65, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(image, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX,
                    .8 if is_selected else .65, colour, 2, cv2.LINE_AA)
    logic.draw_geometry(image)
    y = 46
    for fluid, state in result["fluids"].items():
        text = "F{} single={} in={} count={} cand={} overlap={:.2f}".format(
            fluid, int(state["single_in_place"]), int(state["in_place"]),
            state["place_counter"], state["candidate_count"], state["selected_roi_overlap"])
        cv2.putText(image, text, (24, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(image, text, (24, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (0, 255, 0) if state["in_place"] else (255, 255, 255), 2, cv2.LINE_AA)
        y += 38
    return image


def _resolve_paths() -> tuple[Path, Path, Path, Path]:
    parser = argparse.ArgumentParser(description="Render one local video with JSON ROI logic")
    parser.add_argument("tag", nargs="?", default=ROI_TAG,
                        help="ROI JSON tag, e.g. 2tg_left")
    parser.add_argument("--video", type=Path, help="explicit input video path")
    parser.add_argument("--onnx", type=Path, help="explicit ONNX model path")
    parser.add_argument("--roi", type=Path, help="explicit ROI JSON path")
    parser.add_argument("--output", type=Path, help="explicit output directory")
    args = parser.parse_args()
    tag = args.tag
    video = VIDEO_PATH or args.video or next(BASE_DIR.glob("*.mp4"))
    onnx = ONNX_PATH or args.onnx or next(BASE_DIR.glob("*.onnx"))
    roi = ROI_JSON_PATH or args.roi or (BASE_DIR / "{}.json".format(tag))
    out_dir = OUTPUT_DIR or args.output or (BASE_DIR / "output" / tag)
    def absolute(path: Path) -> Path:
        return path if path.is_absolute() else BASE_DIR / path

    video, onnx, roi, out_dir = (absolute(video), absolute(onnx),
                                  absolute(roi), absolute(out_dir))
    return video, onnx, roi, out_dir


def main() -> None:
    video_path, onnx_path, roi_path, output_dir = _resolve_paths()
    for label, path in (("video", video_path), ("ONNX", onnx_path), ("ROI", roi_path)):
        if not path.is_file():
            raise FileNotFoundError("{} file not found: {}".format(label, path))
    output_dir.mkdir(parents=True, exist_ok=True)
    print("video : {}\nmodel : {}\nroi   : {}\nout   : {}".format(
        video_path.name, onnx_path.name, roi_path.name, output_dir))

    capture = cv2.VideoCapture(str(video_path))
    ok, frame = capture.read()
    if not ok:
        raise RuntimeError("Cannot read the first video frame: {}".format(video_path))
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    logic = PushSteelArrivalLogic(roi_path, frame.shape)
    print("fluids={} conf={} overlap_ratio={} place_count_th={} decay_step={}".format(
        list(logic.fluid_masks), logic.confidence_threshold,
        logic.overlap_threshold, logic.place_threshold, logic.decay_step))
    engine = YoloSegOnnx(onnx_path, (IMAGE_SIZE, IMAGE_SIZE), DRAW_MODEL_MASK_BOXES)
    box_smoother = BoxSmoother() if WRITE_ANNOTATED_VIDEO and not DRAW_MODEL_MASK_BOXES else None

    writer = None
    if WRITE_ANNOTATED_VIDEO:
        output_video = output_dir / "annotated.mp4"
        writer = cv2.VideoWriter(str(output_video), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                 (frame.shape[1], frame.shape[0]))
        if not writer.isOpened():
            raise RuntimeError("Cannot create output video: {}".format(output_video))

    events: list[dict[str, Any]] = []
    started, frame_index = time.perf_counter(), 0
    with (output_dir / "frames.jsonl").open("w", encoding="utf-8") as evidence:
        while True:
            predictions, raw_masks = engine.infer(frame)
            result = logic.process(predictions)
            fluids = result["fluids"]
            record = {
                "frame_index": frame_index,
                "timestamp_ms": round(frame_index * 1000 / fps, 3),
                "filtered": result["filtered"],
                "detections_kept": len(result["detections_kept"]),
                "fluids": fluids,
            }
            evidence.write(json.dumps(record, ensure_ascii=False) + "\n")
            for fluid, state in fluids.items():
                if state["state_changed"]:
                    events.append({
                        "frame_index": frame_index,
                        "timestamp_ms": record["timestamp_ms"],
                        "fluid": int(fluid),
                        "event": "ARRIVED" if state["in_place"] else "LEFT",
                        "evidence": state,
                    })
            if writer:
                selected = {s["selected_detection_index"]
                            for s in fluids.values() if s["selected_detection_index"] is not None}
                writer.write(_render(frame, result, logic, selected, box_smoother, raw_masks))
            frame_index += 1
            ok, frame = capture.read()
            if not ok:
                break
    capture.release()
    if writer:
        writer.release()

    summary = {
        "video": str(video_path.resolve()),
        "onnx": str(onnx_path.resolve()),
        "roi": str(roi_path.resolve()),
        "overlap_geometry": "bbox_rectangle" if not USE_SEGMENTATION_MASKS else "instance_mask",
        "annotation_geometry": "model_mask_cropped_to_detection_box" if DRAW_MODEL_MASK_BOXES
                               else "image_colour_rotated_box",
        "frame_count": frame_index,
        "fps": fps,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "events": events,
        "effective_parameters": {
            "conf": logic.confidence_threshold,
            "overlap_ratio": logic.overlap_threshold,
            "m_in_place_count_th": logic.place_threshold,
            "alarm_decay_step": logic.decay_step,
            "global_overlap_threshold": logic.global_overlap_threshold,
            "min_steel_area": logic.min_steel_area,
            "fluid_str": ",".join(map(str, logic.fluids)),
        },
        "raw_parameters": logic.params,
    }
    (output_dir / "events.json").write_text(
        json.dumps(events, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Completed {} frames in {}s. Events: {}".format(
        frame_index, summary["elapsed_seconds"],
        [(e["event"], "F{}".format(e["fluid"]), "{:.1f}s".format(e["timestamp_ms"] / 1000))
         for e in events] or "none"))
    print("Evidence: {}".format(output_dir))


if __name__ == "__main__":
    main()
