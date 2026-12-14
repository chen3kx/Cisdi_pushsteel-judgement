#!/usr/bin/env python3
"""Batch render videos with 3lianzhu model and 3_left config."""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


# ============================ 批量渲染配置 ============================
INPUT_DIR = Path(__file__).parent / "3—_input"
ONNX_PATH = Path(__file__).parent / "3lianzhu.onnx"
ROI_JSON_PATH = Path(__file__).parent / "3_left.json"
OUTPUT_BASE = Path(__file__).parent / "3_output"
IMAGE_SIZE = 704
WRITE_ANNOTATED_VIDEO = True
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
    values = config.get("algorithmParamList") or config.get("algorithmParamPOList") or config.get("param") or []
    if isinstance(values, dict):
        return {str(key): str(value) for key, value in values.items()}
    return {
        str(item["name"]): str(item.get("value", ""))
        for item in values
        if isinstance(item, dict) and item.get("name")
    }


def _roi_items(config: dict[str, Any]) -> list[dict[str, Any]]:
    return config.get("roiInfoSetExt") or config.get("roiInfoVOList") or []


def _number(params: dict[str, str], name: str, default: float, cast=float) -> Any:
    try:
        return cast(params.get(name, default))
    except (TypeError, ValueError):
        return default


def _polygon_mask(location: list[Any], image_shape: tuple[int, int]) -> np.ndarray | None:
    if len(location) < 6 or len(location) % 2:
        return None
    height, width = image_shape
    points = np.asarray(location, dtype=np.int32).reshape(-1, 2)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, points, 255)
    return mask


def _overlap(mask: np.ndarray, roi_mask: np.ndarray) -> float:
    area = int(cv2.countNonZero(mask))
    if area == 0:
        return 0.0
    return float(cv2.countNonZero(cv2.bitwise_and(mask, roi_mask))) / area


def _bbox(mask: np.ndarray) -> list[int]:
    x, y, width, height = cv2.boundingRect(mask)
    return [int(x), int(y), int(x + width - 1), int(y + height - 1)]


@dataclass
class Detection:
    index: int
    bbox: list[int]
    confidence: float
    area: int
    mask: np.ndarray
    global_overlap: float


class PushSteelArrivalLogic:
    """Python reproduction of the pushsteel per-fluid arrival logic only."""

    def __init__(self, roi_file: Path, image_shape: tuple[int, int, int]):
        self.raw_config = _config_root(_load_json(roi_file))
        self.params = _param_map(self.raw_config)
        self.height, self.width = image_shape[:2]
        self.roi_items = _roi_items(self.raw_config)

        self.fluids = [int(part.strip()) for part in self.params.get("fluid_str", "1,2,3,4").split(",") if part.strip()]
        self.confidence_threshold = _number(self.params, "confidence_threshold", 0.5)
        self.overlap_threshold = _number(self.params, "overlap_ratio_threshold", 0.8)
        self.global_overlap_threshold = _number(self.params, "global_overlap_threshold", 0.8)
        self.min_steel_area = _number(self.params, "min_steel_area", 0, int)
        self.place_threshold = _number(self.params, "place_count_threshold", 5, int)
        self.decay_step = _number(self.params, "alarm_decay_step", 2, int)

        self.global_mask, self.global_polygon = self._load_global_roi()
        self.global_y_line = self._line_y("y_threshold")
        self.fluid_masks: dict[int, np.ndarray] = {}
        self.fluid_polygons: dict[int, list[Any]] = {}
        self.fluid_y_lines: dict[int, float] = {}
        for fluid in self.fluids:
            polygon = self._find("roi_{}".format(fluid), "POLYGON")
            if polygon is None:
                print("warning: fluid {} ROI not configured; it will be skipped".format(fluid), file=sys.stderr)
                continue
            mask = _polygon_mask(polygon, (self.height, self.width))
            if mask is None:
                print("warning: fluid {} ROI is invalid; it will be skipped".format(fluid), file=sys.stderr)
                continue
            self.fluid_masks[fluid] = mask
            self.fluid_polygons[fluid] = polygon
            line_y = self._line_y("line_{}".format(fluid))
            self.fluid_y_lines[fluid] = line_y if line_y >= 0 else self._line_y("line")
        if not self.fluid_masks:
            raise ValueError("No valid roi_{stream} POLYGON entries were found")

        self.counts = {fluid: 0 for fluid in self.fluid_masks}
        self.states = {fluid: False for fluid in self.fluid_masks}

    def _find(self, name: str, shape_type: str) -> list[Any] | None:
        for item in self.roi_items:
            if item.get("name") == name and item.get("shapeType") == shape_type:
                return item.get("location") or []
        return None

    def _line_y(self, name: str) -> float:
        location = self._find(name, "LINE")
        return float(location[1]) if location is not None and len(location) >= 2 else -1.0

    def _load_global_roi(self) -> tuple[np.ndarray, list[Any]]:
        polygon = self._find("roi", "POLYGON")
        mask = _polygon_mask(polygon or [], (self.height, self.width))
        if mask is not None:
            return mask, polygon or []
        full_frame = [0, 0, self.width - 1, 0, self.width - 1, self.height - 1, 0, self.height - 1]
        return _polygon_mask(full_frame, (self.height, self.width)), full_frame

    def _update_state(self, fluid: int, single_in_place: bool) -> None:
        if single_in_place:
            self.counts[fluid] = min(self.place_threshold, self.counts[fluid] + 1)
            if self.counts[fluid] >= self.place_threshold:
                self.states[fluid] = True
            return
        self.counts[fluid] -= self.decay_step if self.states[fluid] else 1
        if self.counts[fluid] < 0:
            self.counts[fluid] = 0
            self.states[fluid] = False

    def process(self, predictions: np.ndarray, masks: np.ndarray) -> dict[str, Any]:
        kept: list[Detection] = []
        filtered = {"confidence": 0, "area": 0, "global_y": 0, "global_roi": 0}
        for index, (prediction, raw_mask) in enumerate(zip(predictions, masks)):
            confidence = float(prediction[4])
            if confidence < self.confidence_threshold:
                filtered["confidence"] += 1
                continue
            mask = (raw_mask > 0).astype(np.uint8) * 255
            area = int(cv2.countNonZero(mask))
            if area < self.min_steel_area or area == 0:
                filtered["area"] += 1
                continue
            box = _bbox(mask)
            if self.global_y_line >= 0 and box[3] < self.global_y_line:
                filtered["global_y"] += 1
                continue
            global_overlap = _overlap(mask, self.global_mask)
            if global_overlap < self.global_overlap_threshold:
                filtered["global_roi"] += 1
                continue
            kept.append(Detection(index, box, confidence, area, mask, global_overlap))

        fluid_results: dict[str, Any] = {}
        for fluid, roi_mask in self.fluid_masks.items():
            candidates = []
            for detection in kept:
                ratio = _overlap(detection.mask, roi_mask)
                if ratio > self.overlap_threshold:
                    candidates.append((detection, ratio))
            selected, selected_ratio = (max(candidates, key=lambda item: item[0].bbox[3]) if candidates else (None, 0.0))
            line_y = self.fluid_y_lines[fluid]
            overlap_pass = selected is not None
            single = overlap_pass and (line_y < 0 or selected.bbox[3] >= line_y)
            previous = self.states[fluid]
            self._update_state(fluid, single)
            fluid_results[str(fluid)] = {
                "candidate_count": len(candidates),
                "overlap_threshold": self.overlap_threshold,
                "overlap_pass": overlap_pass,
                "single_in_place": single,
                "in_place": self.states[fluid],
                "push_steel": self.states[fluid],
                "state_changed": previous != self.states[fluid],
                "place_counter": self.counts[fluid],
                "required_consecutive_frames": self.place_threshold,
                "line_y": line_y if line_y >= 0 else None,
                "selected_detection_index": selected.index if selected else None,
                "selected_bbox": selected.bbox if selected else None,
                "selected_confidence": round(selected.confidence, 6) if selected else None,
                "selected_roi_overlap": round(selected_ratio, 6) if selected else 0.0,
            }
        return {"detections_kept": kept, "filtered": filtered, "fluids": fluid_results}

    def draw_geometry(self, image: np.ndarray) -> None:
        cv2.polylines(image, [np.asarray(self.global_polygon, dtype=np.int32).reshape(-1, 2)], True, (255, 255, 0), 2)
        if self.global_y_line >= 0:
            cv2.line(image, (0, int(self.global_y_line)), (self.width - 1, int(self.global_y_line)), (0, 165, 255), 2)
        for fluid, polygon in self.fluid_polygons.items():
            cv2.polylines(image, [np.asarray(polygon, dtype=np.int32).reshape(-1, 2)], True, (0, 255, 0), 2)
            if self.fluid_y_lines[fluid] >= 0:
                cv2.line(image, (0, int(self.fluid_y_lines[fluid])), (self.width - 1, int(self.fluid_y_lines[fluid])), (0, 255, 255), 1)

    def reset(self):
        """Reset per-video state."""
        self.counts = {fluid: 0 for fluid in self.fluid_masks}
        self.states = {fluid: False for fluid in self.fluid_masks}


class YoloSegOnnx:
    def __init__(self, model_path: Path, image_size: tuple[int, int], confidence_threshold: float):
        import onnxruntime as ort

        providers = [provider for provider in ("CUDAExecutionProvider", "CPUExecutionProvider") if provider in ort.get_available_providers()]
        self.session = ort.InferenceSession(str(model_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [item.name for item in self.session.get_outputs()]
        self.image_size = image_size
        self.confidence_threshold = confidence_threshold
        print("ONNX providers: {}".format(self.session.get_providers()))

    def infer(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        original_height, original_width = frame.shape[:2]
        input_height, input_width = self.image_size
        gain = min(input_height / original_height, input_width / original_width)
        resized_width, resized_height = round(original_width * gain), round(original_height * gain)
        resized = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
        pad_x, pad_y = (input_width - resized_width) / 2, (input_height - resized_height) / 2
        image = cv2.copyMakeBorder(resized, int(round(pad_y - .1)), int(round(pad_y + .1)), int(round(pad_x - .1)), int(round(pad_x + .1)), cv2.BORDER_CONSTANT, value=(114, 114, 114))
        tensor = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32)[None] / 255.0
        outputs = self.session.run(self.output_names, {self.input_name: tensor})
        if len(outputs) != 2:
            raise RuntimeError("Expected exactly 2 ONNX outputs, got {}".format(len(outputs)))
        boxes, mask_logits = np.squeeze(outputs[0], axis=0), np.squeeze(outputs[1], axis=0)
        if boxes.ndim != 2 or boxes.shape[1] < 6 or mask_logits.ndim != 3 or len(boxes) != len(mask_logits):
            raise RuntimeError("Unsupported ONNX output shapes: detections={}, masks={}. Expected [1,N,6] and [1,N,H,W].".format(outputs[0].shape, outputs[1].shape))
        if not len(boxes):
            return np.zeros((0, 6), dtype=np.float32), np.zeros((0, original_height, original_width), dtype=np.uint8)
        boxes = boxes.copy()
        boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - pad_x) / gain).clip(0, original_width - 1)
        boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - pad_y) / gain).clip(0, original_height - 1)
        resized_masks = cv2.resize(mask_logits.transpose(1, 2, 0), (input_width, input_height), interpolation=cv2.INTER_LINEAR)
        if len(boxes) == 1:
            resized_masks = resized_masks[None]
        else:
            resized_masks = resized_masks.transpose(2, 0, 1)
        y0, y1, x0, x1 = int(pad_y), input_height - int(pad_y), int(pad_x), input_width - int(pad_x)
        cropped = resized_masks[:, y0:y1, x0:x1]
        restored = np.stack([cv2.resize(mask, (original_width, original_height), interpolation=cv2.INTER_LINEAR) for mask in cropped])

        # The exported instance masks are not guaranteed to be clipped to the
        # corresponding detection.  Restrict each mask to its restored bbox so
        # background logits cannot dominate the ROI overlap calculation.
        binary_masks = (restored > 0.5).astype(np.uint8)
        for index, box in enumerate(boxes):
            x1, y1, x2, y2 = np.rint(box[:4]).astype(int)
            clipped = np.zeros_like(binary_masks[index])
            if x2 >= x1 and y2 >= y1:
                clipped[max(0, y1):min(original_height, y2 + 1), max(0, x1):min(original_width, x2 + 1)] = binary_masks[index][max(0, y1):min(original_height, y2 + 1), max(0, x1):min(original_width, x2 + 1)]
            binary_masks[index] = clipped
        return boxes[:, :6], binary_masks


def _render(frame: np.ndarray, result: dict[str, Any], logic: PushSteelArrivalLogic) -> np.ndarray:
    image = frame.copy()
    for detection in result["detections_kept"]:
        # Draw contour
        contours, _ = cv2.findContours(detection.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image, contours, -1, (0, 0, 255), 2)
        # Draw bounding box with confidence
        x1, y1, x2, y2 = detection.bbox
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        # Draw confidence text
        conf_text = "{:.2f}".format(detection.confidence)
        cv2.putText(image, conf_text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2, cv2.LINE_AA)
    logic.draw_geometry(image)
    y = 28
    for fluid, state in result["fluids"].items():
        text = "F{} overlap={} push={} frames={}/{} cand={} ratio={:.2f}".format(fluid, int(state["overlap_pass"]), int(state["push_steel"]), state["place_counter"], state["required_consecutive_frames"], state["candidate_count"], state["selected_roi_overlap"])
        cv2.putText(image, text, (18, y), cv2.FONT_HERSHEY_SIMPLEX, .58, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, text, (18, y), cv2.FONT_HERSHEY_SIMPLEX, .58, (255, 255, 255), 1, cv2.LINE_AA)
        y += 24
    return image


def process_video(video_path: Path, engine: YoloSegOnnx, output_dir: Path) -> dict[str, Any]:
    """Process a single video and return summary."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    capture = cv2.VideoCapture(str(video_path))
    ok, frame = capture.read()
    if not ok:
        raise RuntimeError("Cannot read the first video frame: {}".format(video_path))
    
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    logic = PushSteelArrivalLogic(ROI_JSON_PATH, frame.shape)
    
    writer = None
    if WRITE_ANNOTATED_VIDEO:
        output_video = output_dir / "annotated.mp4"
        writer = cv2.VideoWriter(str(output_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame.shape[1], frame.shape[0]))
        if not writer.isOpened():
            raise RuntimeError("Cannot create output video: {}".format(output_video))

    events: list[dict[str, Any]] = []
    started, frame_index = time.perf_counter(), 0
    
    with (output_dir / "frames.jsonl").open("w", encoding="utf-8") as evidence:
        while True:
            predictions, masks = engine.infer(frame)
            result = logic.process(predictions, masks)
            fluids = result["fluids"]
            record = {"frame_index": frame_index, "timestamp_ms": round(frame_index * 1000 / fps, 3), "filtered": result["filtered"], "detections_kept": len(result["detections_kept"]), "fluids": fluids}
            evidence.write(json.dumps(record, ensure_ascii=False) + "\n")
            for fluid, state in fluids.items():
                if state["state_changed"]:
                    events.append({"frame_index": frame_index, "timestamp_ms": record["timestamp_ms"], "fluid": int(fluid), "event": "PUSH_STEEL" if state["push_steel"] else "PUSH_CLEARED", "evidence": state})
            if writer:
                writer.write(_render(frame, result, logic))
            frame_index += 1
            ok, frame = capture.read()
            if not ok:
                break
    
    capture.release()
    if writer:
        writer.release()
    
    summary = {
        "video": str(video_path.resolve()),
        "onnx": str(ONNX_PATH.resolve()),
        "roi": str(ROI_JSON_PATH.resolve()),
        "frame_count": frame_index,
        "fps": fps,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "events": events,
        "parameters": logic.params,
    }
    (output_dir / "events.json").write_text(json.dumps(events, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    
    return summary


def main() -> None:
    if not ONNX_PATH.is_file():
        raise FileNotFoundError("ONNX file not found: {}".format(ONNX_PATH))
    if not ROI_JSON_PATH.is_file():
        raise FileNotFoundError("ROI file not found: {}".format(ROI_JSON_PATH))
    if not INPUT_DIR.is_dir():
        raise FileNotFoundError("Input directory not found: {}".format(INPUT_DIR))
    
    OUTPUT_BASE.mkdir(parents=True, exist_ok=True)
    
    # Find all MP4 files
    video_files = sorted(INPUT_DIR.glob("*.mp4"))
    if not video_files:
        raise RuntimeError("No MP4 files found in {}".format(INPUT_DIR))
    
    print("Found {} videos to process".format(len(video_files)))
    
    # Read confidence threshold from config
    config = _config_root(_load_json(ROI_JSON_PATH))
    params = _param_map(config)
    confidence_threshold = _number(params, "confidence_threshold", 0.3)
    print("Confidence threshold from config: {}".format(confidence_threshold))
    
    # Initialize ONNX engine once (reuse for all videos)
    engine = YoloSegOnnx(ONNX_PATH, (IMAGE_SIZE, IMAGE_SIZE), confidence_threshold)
    
    results = []
    for video_path in video_files:
        video_name = video_path.stem
        output_dir = OUTPUT_BASE / video_name
        print("\nProcessing: {} -> {}".format(video_name, output_dir))
        
        summary = process_video(video_path, engine, output_dir)
        results.append(summary)
        
        # Print per-video summary
        event_count = len(summary["events"])
        pushed = sum(1 for e in summary["events"] if e["event"] == "PUSH_STEEL")
        print("  Frames: {}, Events: {} (PUSH_STEEL: {}, PUSH_CLEARED: {})".format(summary["frame_count"], event_count, pushed, event_count - pushed))
    
    # Overall summary
    print("\n" + "=" * 60)
    print("Batch processing complete. {} videos processed.".format(len(results)))
    print("Output directory: {}".format(OUTPUT_BASE))
    
    # Write batch summary
    batch_summary = {
        "total_videos": len(results),
        "results": [
            {
                "video": r["video"],
                "frame_count": r["frame_count"],
                "fps": r["fps"],
                "elapsed_seconds": r["elapsed_seconds"],
                "events": len(r["events"]),
            }
            for r in results
        ],
    }
    (OUTPUT_BASE / "batch_summary.json").write_text(json.dumps(batch_summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
