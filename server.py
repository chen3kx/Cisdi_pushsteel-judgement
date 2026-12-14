#!/usr/bin/env python3
"""本地 ROI 视频渲染台 —— 建邦 / 镔鑫 双品牌。

一个纯标准库的本地 HTTP 服务：

  * 品牌：建邦（judgements forjianbang）、镔鑫（judgement），各自保留一份 ROI JSON 库；
  * 视频：网页里上传，或选用 videos/ 目录与 ROI_VIDEO_DIRS 指定的外部目录里已有的 mp4；
  * 渲染：子进程调用 runner.py，复用现场脚本的推理 + 判定逻辑（不改原文件）；
  * 产物：annotated.mp4 / events.json / frames.jsonl / summary.json / render.log，
          另生成网页可播放的 preview.webm（VP8，可关闭）。

启动：  python server.py [--port 8765] [--no-browser]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

BASE = Path(__file__).resolve().parent
PIPELINE_DIR = BASE / "pipelines"
CONFIG_DIR = BASE / "configs"
UPLOAD_DIR = BASE / "uploads"
OUTPUT_DIR = BASE / "outputs"
MODEL_DIR = BASE / "models"
VIDEO_DIR = BASE / "videos"
HISTORY_DIR = BASE / "configs" / "_history"


def _extra_video_dirs() -> list[Path]:
    """可选：用环境变量 ROI_VIDEO_DIRS 追加视频扫描目录，分隔符取系统 pathsep。"""
    raw = os.environ.get("ROI_VIDEO_DIRS", "")
    found: list[Path] = []
    for chunk in raw.split(os.pathsep):
        chunk = chunk.strip().strip('"')
        if chunk:
            path = Path(chunk)
            if path.is_dir():
                found.append(path)
    return found

BRANDS: dict[str, dict[str, Any]] = {
    "jianbang": {
        "label": "建邦",
        "dir": PIPELINE_DIR / "jianbang",
        "pipeline": "batch_render.py",
        "hint": "事件：PUSH_STEEL / PUSH_CLEARED；参数名 confidence_threshold / overlap_ratio_threshold / place_count_threshold",
        "arrive_events": {"PUSH_STEEL"},
        "model_hint": ("2", "2lianzhu.onnx"),
        "default_model": "3lianzhu.onnx",
    },
    "binxin": {
        "label": "镔鑫",
        "dir": PIPELINE_DIR / "binxin",
        "pipeline": "pushsteel_mvp.py",
        "hint": "事件：ARRIVED / LEFT；参数名 conf / overlap_ratio / m_in_place_count_th",
        "arrive_events": {"ARRIVED"},
        "model_hint": ("", "bx_steelSeg_input_704_260818.onnx"),
        "default_model": "bx_steelSeg_input_704_260818.onnx",
    },
}
BRAND_ORDER = ["jianbang", "binxin"]

VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv"}
PREVIEW_MAX_WIDTH = 960
PREVIEW_MAX_FPS = 12.0


# --------------------------------------------------------------------------- #
# 配置库
# --------------------------------------------------------------------------- #
def _safe_name(name: str) -> str:
    stem = Path(name).name
    if stem.lower().endswith(".json"):
        stem = stem[:-5]
    stem = re.sub(r"[^\w\u4e00-\u9fff.\-]+", "_", stem).strip("._")
    return stem or "config"


def _config_root(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict) and isinstance(raw.get("data"), dict):
        return raw["data"]
    return raw if isinstance(raw, dict) else {}


def _param_map(config: dict[str, Any]) -> dict[str, str]:
    values = (config.get("algorithmParamList") or config.get("algorithmParamPOList")
              or config.get("param") or [])
    if isinstance(values, dict):
        return {str(k): str(v) for k, v in values.items()}
    return {str(item["name"]): str(item.get("value", ""))
            for item in values if isinstance(item, dict) and item.get("name")}


def _roi_items(config: dict[str, Any]) -> list[dict[str, Any]]:
    items = config.get("roiInfoSetExt") or config.get("roiInfoVOList") or []
    return [item for item in items if isinstance(item, dict)]


def _first(params: dict[str, str], *names: str, default: str = "-") -> str:
    for name in names:
        value = params.get(name)
        if value not in (None, ""):
            return str(value)
    return default


def config_meta(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:  # noqa: BLE001 - 报错给页面看
        return {"name": path.stem, "file": path.name, "error": "JSON 解析失败: {}".format(exc)}
    config = _config_root(raw)
    params = _param_map(config)
    items = _roi_items(config)
    rois = [it for it in items if str(it.get("shapeType", "")).upper() == "POLYGON"
            and str(it.get("name", "")).startswith("roi_")]
    lines = [it for it in items if str(it.get("shapeType", "")).upper() == "LINE"]
    xs: list[float] = []
    ys: list[float] = []
    for item in items:
        location = item.get("location") or []
        for index in range(0, len(location) - 1, 2):
            xs.append(float(location[index]))
            ys.append(float(location[index + 1]))
    bbox = [min(xs), min(ys), max(xs), max(ys)] if xs else None
    stat = path.stat()
    return {
        "name": path.stem,
        "file": path.name,
        "size": stat.st_size,
        "mtime": stat.st_mtime,
        "fluids": _first(params, "fluid_str", default="1,2,3,4"),
        "conf": _first(params, "confidence_threshold", "conf"),
        "overlap": _first(params, "overlap_ratio_threshold", "overlap_ratio"),
        "place": _first(params, "place_count_threshold", "m_in_place_count_th"),
        "camera": _first(params, "camera_name", default="-"),
        "roi_count": len(rois),
        "line_count": len(lines),
        "param_count": len(params),
        "bbox": bbox,
        "frame": [int(round(bbox[2])) + 1, int(round(bbox[3])) + 1] if bbox else None,
        "valid": bool(rois),
    }


def brand_config_dir(brand: str) -> Path:
    return CONFIG_DIR / brand


def seed_configs() -> None:
    """配置随包分发：这里只保证每个品牌的配置目录存在（不覆盖用户改过的文件）。"""
    for brand in BRAND_ORDER:
        brand_config_dir(brand).mkdir(parents=True, exist_ok=True)


def list_configs(brand: str) -> list[dict[str, Any]]:
    directory = brand_config_dir(brand)
    if not directory.is_dir():
        return []
    metas = [config_meta(path) for path in sorted(directory.glob("*.json"))]
    metas.sort(key=lambda item: item["name"].lower())
    return metas


def list_models(brand: str) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    seen: set[str] = set()
    for directory, source in ((MODEL_DIR / brand, "包内模型"), (PIPELINE_DIR / brand, "文件夹内")):
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.onnx")):
            key = path.name.lower()
            if key in seen:
                continue
            seen.add(key)
            stat = path.stat()
            found.append({
                "name": path.name,
                "path": str(path),
                "size": stat.st_size,
                "mtime": stat.st_mtime,
                "source": source,
            })
    order = {item["name"]: index for index, item in enumerate(found)}
    found.sort(key=lambda item: (item["name"] != BRANDS[brand]["default_model"], order[item["name"]]))
    return found


def default_model(brand: str, config_name: str) -> str:
    models = [item["name"] for item in list_models(brand)]
    if not models:
        return ""
    prefix, hint_model = BRANDS[brand]["model_hint"]
    if prefix and config_name.startswith(prefix) and hint_model in models:
        return hint_model
    fallback = BRANDS[brand]["default_model"]
    return fallback if fallback in models else models[0]


def video_registry() -> list[dict[str, Any]]:
    """上传目录 + 两套工程目录顶层视频，统一用 id 引用（避免路径注入）。"""
    entries: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(path: Path, source: str) -> None:
        resolved = str(path.resolve())
        if resolved in seen or not path.is_file():
            return
        seen.add(resolved)
        stat = path.stat()
        entries.append({
            "id": hashlib.sha1(resolved.encode("utf-8")).hexdigest()[:12],
            "name": path.name,
            "path": resolved,
            "size": stat.st_size,
            "mtime": stat.st_mtime,
            "source": source,
        })

    if UPLOAD_DIR.is_dir():
        for path in sorted(UPLOAD_DIR.iterdir(), key=lambda p: p.stat().st_mtime if p.is_file() else 0,
                           reverse=True):
            if path.suffix.lower() in VIDEO_SUFFIXES:
                add(path, "上传")
    scan: list[tuple[Path, str]] = []
    if VIDEO_DIR.is_dir():
        scan.append((VIDEO_DIR, "videos 目录"))
    for extra in _extra_video_dirs():
        scan.append((extra, extra.name))
    for directory, source in scan:
        for path in sorted(directory.glob("*")):
            if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES:
                add(path, source)
    return entries


def resolve_video(video_id: str) -> dict[str, Any] | None:
    for entry in video_registry():
        if entry["id"] == video_id:
            return entry
    return None


# --------------------------------------------------------------------------- #
# 视频工具
# --------------------------------------------------------------------------- #
def probe_video(path: Path) -> dict[str, Any]:
    import cv2

    capture = cv2.VideoCapture(str(path))
    info = {
        "frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
        "fps": float(capture.get(cv2.CAP_PROP_FPS) or 0),
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
    }
    if not info["width"]:
        ok, frame = capture.read()
        if ok:
            info["height"], info["width"] = frame.shape[:2]
    capture.release()
    info["duration"] = round(info["frames"] / info["fps"], 2) if info["fps"] else 0
    return info


def _draw_roi_overlay(config: dict[str, Any], frame, scale_text: float = 1.0):
    """把 ROI / 到位线画到一帧上，用于核对配置与机位是否匹配。"""
    import cv2
    import numpy as np

    height, width = frame.shape[:2]
    thickness = max(2, int(round(width / 900)))
    for item in _roi_items(config):
        name = str(item.get("name", ""))
        shape = str(item.get("shapeType", "")).upper()
        location = item.get("location") or []
        if not location:
            continue
        try:
            points = np.asarray(location, dtype=np.int32).reshape(-1, 2)
        except Exception:  # noqa: BLE001
            continue
        if shape == "POLYGON":
            if name == "roi":
                color, tag = (255, 170, 0), "roi(全局)"
            else:
                color = (80, 255, 80)
                tag = name
            cv2.polylines(frame, [points], True, color, thickness)
        elif shape == "LINE":
            if name == "y_threshold":
                color, tag = (0, 140, 255), "y_threshold"
            elif name.startswith("line_head"):
                color, tag = (255, 240, 0), name
            else:
                color, tag = (0, 255, 255), name
            cv2.line(frame, tuple(points[0]), tuple(points[-1]), color, thickness)
        else:
            continue
        anchor = tuple(points[0])
        text_scale = 0.7 * scale_text * max(1.0, width / 2560)
        cv2.putText(frame, tag, (int(anchor[0]) + 6, int(anchor[1]) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, text_scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, tag, (int(anchor[0]) + 6, int(anchor[1]) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, text_scale, color, 1, cv2.LINE_AA)
    return frame


def _blank_canvas(config: dict[str, Any]):
    import numpy as np

    us, vs = [], []
    for item in _roi_items(config):
        location = item.get("location") or []
        for index in range(0, len(location) - 1, 2):
            us.append(float(location[index]))
            vs.append(float(location[index + 1]))
    width = int(max(us) + 80) if us else 1280
    height = int(max(vs) + 80) if vs else 720
    return np.zeros((max(240, height), max(320, width), 3), dtype=np.uint8)


def roi_preview_jpeg(brand: str, config_name: str, video_id: str | None) -> bytes:
    import cv2

    config_path = brand_config_dir(brand) / (config_name + ".json")
    if not config_path.is_file():
        raise FileNotFoundError("配置不存在: {}".format(config_path.name))
    config = _config_root(json.loads(config_path.read_text(encoding="utf-8-sig")))

    frame = None
    if video_id:
        entry = resolve_video(video_id)
        if entry:
            capture = cv2.VideoCapture(entry["path"])
            ok, frame = capture.read()
            capture.release()
            if not ok:
                frame = None
    if frame is None:
        frame = _blank_canvas(config)

    frame = _draw_roi_overlay(config, frame)
    height, width = frame.shape[:2]
    if width > 1600:
        frame = cv2.resize(frame, (1600, int(height * 1600 / width)), interpolation=cv2.INTER_AREA)
    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise RuntimeError("预览图编码失败")
    return buffer.tobytes()


# --------------------------------------------------------------------------- #
# 作业
# --------------------------------------------------------------------------- #
class Job:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.id = datetime.now().strftime("%Y%m%d_%H%M%S_") + hashlib.sha1(
            "{}{}".format(time.time(), payload).encode("utf-8")).hexdigest()[:4]
        self.brand = payload["brand"]
        self.config = payload["config"]
        self.model = payload["model"]
        self.video_id = payload["video"]
        self.video_name = payload.get("video_name") or ""
        self.video_path = payload["video_path"]
        self.write_video = bool(payload.get("writeVideo", True))
        self.make_preview = bool(payload.get("makePreview", True))
        self.output_dir = OUTPUT_DIR / self.id
        self.log_path = self.output_dir / "render.log"
        self.status = "queued"
        self.stage = "排队中"
        self.done = 0
        self.total = 0
        self.preview_done = 0
        self.preview_total = 0
        self.created = time.time()
        self.started = 0.0
        self.ended = 0.0
        self.error = ""
        self.cancel = False
        self.summary: dict[str, Any] = {}
        self.events: list[dict[str, Any]] = []
        self.proc: subprocess.Popen | None = None

    def pct(self) -> float:
        if self.status in ("done", "failed"):
            return 100.0
        if self.stage == "生成网页预览" and self.preview_total:
            base = 92.0 if self.write_video else 90.0
            return min(99.0, base + 7.0 * self.preview_done / self.preview_total)
        if not self.total:
            return 0.0
        return min(92.0, 92.0 * self.done / self.total)

    def as_dict(self, with_log: bool = False) -> dict[str, Any]:
        artifacts = {}
        if self.status == "done":
            mapping = {
                "video": "annotated.mp4",
                "preview": "preview.webm",
                "events": "events.json",
                "frames": "frames.jsonl",
                "summary": "summary.json",
                "log": "render.log",
            }
            for key, filename in mapping.items():
                if (self.output_dir / filename).is_file():
                    artifacts[key] = "/outputs/{}/{}".format(self.id, filename)
        data = {
            "id": self.id,
            "brand": self.brand,
            "brandLabel": BRANDS[self.brand]["label"],
            "config": self.config,
            "model": self.model,
            "videoName": self.video_name,
            "videoId": self.video_id,
            "writeVideo": self.write_video,
            "makePreview": self.make_preview,
            "status": self.status,
            "stage": self.stage,
            "pct": round(self.pct(), 2),
            "done": self.done,
            "total": self.total,
            "previewDone": self.preview_done,
            "previewTotal": self.preview_total,
            "created": self.created,
            "started": self.started,
            "ended": self.ended,
            "elapsed": round((self.ended or time.time()) - self.started, 1) if self.started else 0,
            "error": self.error,
            "artifacts": artifacts,
            "summary": {
                "frame_count": self.summary.get("frame_count"),
                "fps": self.summary.get("fps"),
                "elapsed_seconds": self.summary.get("elapsed_seconds"),
                "overlap_geometry": self.summary.get("overlap_geometry"),
            },
            "events": self.events[:400],
            "eventTotal": len(self.events),
            "hasOutputDir": self.output_dir.is_dir(),
        }
        if with_log:
            data["log"] = _tail(self.log_path, 260)
        return data


JOBS: dict[str, Job] = {}
JOB_ORDER: list[str] = []
JOB_QUEUE: "queue.Queue[str]" = queue.Queue()


def _norm_events(brand: str, raw_events: Any) -> list[dict[str, Any]]:
    arrive_events = BRANDS[brand]["arrive_events"]
    result = []
    for item in raw_events if isinstance(raw_events, list) else []:
        if not isinstance(item, dict):
            continue
        try:
            seconds = round(float(item.get("timestamp_ms", 0)) / 1000.0, 3)
        except (TypeError, ValueError):
            seconds = 0.0
        result.append({
            "frame": item.get("frame_index"),
            "t": seconds,
            "fluid": item.get("fluid"),
            "event": item.get("event"),
            "arrive": item.get("event") in arrive_events,
        })
    return result


def load_history() -> None:
    """重启后把 outputs/ 里已完成的作业重新挂进列表，历史仍可播放与下载。"""
    if not OUTPUT_DIR.is_dir():
        return
    for child in sorted(OUTPUT_DIR.iterdir(), key=lambda p: p.name):
        summary_path = child / "summary.json"
        if not child.is_dir() or not summary_path.is_file():
            continue
        try:
            cfg = json.loads((child / "job.json").read_text(encoding="utf-8")) \
                if (child / "job.json").is_file() else {}
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        brand = cfg.get("brand")
        if brand not in BRANDS:
            continue
        job = Job({
            "brand": brand,
            "config": cfg.get("config", "-"),
            "model": cfg.get("model", "-"),
            "video": "",
            "video_path": cfg.get("video", ""),
            "video_name": Path(cfg.get("video", "")).name,
            "writeVideo": cfg.get("writeVideo", True),
            "makePreview": cfg.get("makePreview", True),
        })
        job.id = child.name
        job.output_dir = child
        job.log_path = child / "render.log"
        job.status = "done"
        job.stage = "完成（历史）"
        job.created = float(cfg.get("created") or child.stat().st_mtime)
        job.started = job.created
        job.ended = child.stat().st_mtime
        job.summary = summary if isinstance(summary, dict) else {}
        job.total = job.done = int(job.summary.get("frame_count") or 0)
        events_path = child / "events.json"
        if events_path.is_file():
            try:
                job.events = _norm_events(brand, json.loads(events_path.read_text(encoding="utf-8")))
            except Exception:  # noqa: BLE001
                job.events = []
        JOBS[job.id] = job
        JOB_ORDER.append(job.id)


def _tail(path: Path, lines: int) -> str:
    if not path.is_file():
        return ""
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - 64 * 1024))
            text = handle.read().decode("utf-8", "replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


class _LineCounter:
    """增量统计 frames.jsonl 行数作为渲染进度。"""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.offset = 0
        self.lines = 0

    def poll(self) -> int:
        try:
            with self.path.open("rb") as handle:
                handle.seek(self.offset)
                chunk = handle.read()
                if chunk:
                    self.lines += chunk.count(b"\n")
                    self.offset += len(chunk)
        except OSError:
            pass
        return self.lines


def _make_preview(job: Job) -> None:
    """把 mp4v 的标注视频转成浏览器可播放的 VP8 WebM（缩放 + 抽帧，时长不变）。"""
    import cv2

    source = job.output_dir / "annotated.mp4"
    if not source.is_file():
        return
    capture = cv2.VideoCapture(str(source))
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 25.0)
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if not width or not height:
        capture.release()
        return

    step = max(1, int(round(fps / PREVIEW_MAX_FPS)))
    out_width = min(PREVIEW_MAX_WIDTH, width)
    out_height = int(round(height * out_width / width / 2) * 2)
    target = job.output_dir / "preview.webm"
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"VP80"),
                             max(1.0, fps / step), (out_width, out_height))
    if not writer.isOpened():
        capture.release()
        return

    job.preview_total = max(1, total // step)
    job.preview_done = 0
    index = 0
    while True:
        if job.cancel:
            break
        ok, frame = capture.read()
        if not ok:
            break
        if index % step == 0:
            writer.write(cv2.resize(frame, (out_width, out_height), interpolation=cv2.INTER_AREA))
            job.preview_done += 1
        index += 1
    writer.release()
    capture.release()


def _worker() -> None:
    while True:
        job_id = JOB_QUEUE.get()
        job = JOBS.get(job_id)
        if job is None:
            JOB_QUEUE.task_done()
            continue
        try:
            _execute(job)
        except Exception as exc:  # noqa: BLE001 - 任何异常都要回给网页
            job.status = "failed"
            job.error = "内部错误: {}".format(exc)
            job.ended = time.time()
        finally:
            JOB_QUEUE.task_done()


def _execute(job: Job) -> None:
    job.output_dir.mkdir(parents=True, exist_ok=True)
    job.started = time.time()
    job.status = "running"
    job.stage = "启动推理"
    info = probe_video(Path(job.video_path))
    job.total = info["frames"]
    config_path = brand_config_dir(job.brand) / (job.config + ".json")
    model_path = None
    for item in list_models(job.brand):
        if item["name"] == job.model:
            model_path = Path(item["path"])
            break
    if model_path is None:
        job.status = "failed"
        job.error = "模型不存在: {}".format(job.model)
        job.ended = time.time()
        return

    (job.output_dir / "job.json").write_text(json.dumps({
        "brand": job.brand, "config": job.config, "model": job.model,
        "video": job.video_path, "writeVideo": job.write_video,
        "makePreview": job.make_preview, "created": job.created,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    command = [
        sys.executable, "-u", str(BASE / "runner.py"),
        "--brand", job.brand,
        "--video", job.video_path,
        "--onnx", str(model_path),
        "--roi", str(config_path),
        "--output", str(job.output_dir),
    ]
    if not job.write_video:
        command.append("--no-video")

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    creationflags = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW

    counter = _LineCounter(job.output_dir / "frames.jsonl")
    with job.log_path.open("wb") as log:
        log.write(("$ {}\n".format(" ".join(command))).encode("utf-8"))
        log.flush()
        job.proc = subprocess.Popen(
            command, cwd=str(BRANDS[job.brand]["dir"]), stdout=log,
            stderr=subprocess.STDOUT, env=env, creationflags=creationflags)
        job.stage = "逐帧推理"
        while job.proc.poll() is None:
            if job.cancel:
                job.proc.terminate()
                break
            job.done = counter.poll()
            time.sleep(0.5)
        code = job.proc.returncode
    job.done = counter.poll()
    job.proc = None

    if job.cancel:
        job.status = "failed"
        job.error = "已取消"
        job.ended = time.time()
        return
    if code != 0:
        job.status = "failed"
        job.error = "渲染进程退出码 {}，详见日志".format(code)
        job.ended = time.time()
        return

    summary_path = job.output_dir / "summary.json"
    events_path = job.output_dir / "events.json"
    if summary_path.is_file():
        try:
            job.summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            job.summary = {}
    if events_path.is_file():
        try:
            raw_events = json.loads(events_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            raw_events = []
        job.events = _norm_events(job.brand, raw_events)

    if job.make_preview and job.write_video and (job.output_dir / "annotated.mp4").is_file():
        job.stage = "生成网页预览"
        _make_preview(job)
        if job.cancel:
            job.status = "failed"
            job.error = "已取消"
            job.ended = time.time()
            return

    job.status = "done"
    job.stage = "完成"
    job.ended = time.time()


# --------------------------------------------------------------------------- #
# HTTP
# --------------------------------------------------------------------------- #
class Handler(BaseHTTPRequestHandler):
    server_version = "RoiRenderDesk/1.0"
    protocol_version = "HTTP/1.1"

    # ----- 基础 -----
    def log_message(self, fmt: str, *args: Any) -> None:  # 静默访问日志
        return

    def _send(self, status: int, body: bytes, content_type: str, extra: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        # 允许「打开渲染台.html」以 file:// 方式探测本机引擎
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        # Chrome/Edge 的 Private Network Access：file:// 页面访问 127.0.0.1 需要这一条
        self.send_header("Access-Control-Allow-Private-Network", "true")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, data: Any, status: int = 200) -> None:
        self._send(status, json.dumps(data, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _error(self, message: str, status: int = 400) -> None:
        self._json({"ok": False, "error": message}, status)

    def _query(self) -> dict[str, str]:
        parsed = urllib.parse.urlparse(self.path)
        return {key: values[-1] for key, values in urllib.parse.parse_qs(parsed.query).items()}

    def _body(self) -> bytes:
        length = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(length) if length else b""

    def _route(self) -> str:
        return urllib.parse.urlparse(self.path).path

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._send(204, b"", "text/plain; charset=utf-8")

    # ----- 静态 -----
    def do_GET(self) -> None:  # noqa: N802
        route = self._route()
        try:
            if route in ("/", "/index.html"):
                body = (BASE / "index.html").read_bytes()
                self._send(200, body, "text/html; charset=utf-8")
                return
            if route.startswith("/outputs/"):
                self._serve_output(route)
                return
            if route == "/api/state":
                self._json(state_payload())
                return
            if route == "/api/config":
                query = self._query()
                self._config_detail(query.get("brand", ""), query.get("name", ""))
                return
            if route == "/api/preview.jpg":
                query = self._query()
                jpeg = roi_preview_jpeg(query.get("brand", ""), query.get("name", ""),
                                        query.get("video") or None)
                self._send(200, jpeg, "image/jpeg")
                return
            if route == "/api/job":
                job = JOBS.get(self._query().get("id", ""))
                if job is None:
                    self._error("作业不存在", 404)
                    return
                self._json({"ok": True, "job": job.as_dict(with_log=True)})
                return
            if route == "/api/probe":
                entry = resolve_video(self._query().get("video", ""))
                if entry is None:
                    self._error("视频不存在", 404)
                    return
                self._json({"ok": True, "info": probe_video(Path(entry["path"]))})
                return
            self._error("未知路径 {}".format(route), 404)
        except FileNotFoundError as exc:
            self._error(str(exc), 404)
        except Exception as exc:  # noqa: BLE001
            self._error("服务端异常: {}".format(exc), 500)

    def do_POST(self) -> None:  # noqa: N802
        route = self._route()
        query = self._query()
        try:
            if route == "/api/configs/upload":
                self._upload_config(query)
                return
            if route == "/api/configs/delete":
                self._delete_config(query)
                return
            if route == "/api/videos/upload":
                self._upload_video(query)
                return
            if route == "/api/models/upload":
                self._upload_model(query)
                return
            if route == "/api/render":
                self._start_render()
                return
            if route == "/api/job/cancel":
                job = JOBS.get(query.get("id", ""))
                if job is None:
                    self._error("作业不存在", 404)
                    return
                job.cancel = True
                self._json({"ok": True})
                return
            self._error("未知路径 {}".format(route), 404)
        except Exception as exc:  # noqa: BLE001
            self._error("服务端异常: {}".format(exc), 500)

    def do_DELETE(self) -> None:  # noqa: N802
        try:
            if self._route() == "/api/configs/delete":
                self._delete_config(self._query())
                return
            self._error("未知路径", 404)
        except Exception as exc:  # noqa: BLE001
            self._error("服务端异常: {}".format(exc), 500)

    # ----- 处理函数 -----
    def _serve_output(self, route: str) -> None:
        parts = route.split("/")
        if len(parts) != 4:
            self._error("路径非法", 404)
            return
        job_id, filename = parts[2], parts[3]
        if not re.fullmatch(r"[\w\-]+", job_id) or not re.fullmatch(r"[\w.\-]+", filename):
            self._error("路径非法", 404)
            return
        path = OUTPUT_DIR / job_id / filename
        if not path.is_file():
            self._error("文件不存在", 404)
            return
        size = path.stat().st_size
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if filename.endswith(".webm"):
            content_type = "video/webm"
        elif filename.endswith(".mp4"):
            content_type = "video/mp4"
        elif filename.endswith(".jsonl"):
            content_type = "text/plain; charset=utf-8"

        range_header = self.headers.get("Range")
        if range_header:
            match = re.match(r"bytes=(\d*)-(\d*)", range_header)
            if match:
                start = int(match.group(1) or 0)
                end = int(match.group(2)) if match.group(2) else size - 1
                end = min(end, size - 1)
                if start > end:
                    self._error("Range 非法", 416)
                    return
                length = end - start + 1
                self.send_response(206)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Range", "bytes {}-{}/{}".format(start, end, size))
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(length))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    with path.open("rb") as handle:
                        handle.seek(start)
                        remaining = length
                        while remaining > 0:
                            chunk = handle.read(min(256 * 1024, remaining))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            remaining -= len(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return

        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(size))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            with path.open("rb") as handle:
                shutil.copyfileobj(handle, self.wfile, 256 * 1024)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _config_detail(self, brand: str, name: str) -> None:
        if brand not in BRANDS:
            self._error("品牌非法")
            return
        path = brand_config_dir(brand) / (_safe_name(name) + ".json")
        if not path.is_file():
            self._error("配置不存在", 404)
            return
        text = path.read_text(encoding="utf-8-sig")
        try:
            parsed = json.loads(text)
        except Exception as exc:  # noqa: BLE001
            self._error("JSON 解析失败: {}".format(exc))
            return
        meta = config_meta(path)
        config = _config_root(parsed)
        items = [{
            "name": item.get("name"),
            "shapeType": item.get("shapeType"),
            "points": len(item.get("location") or []) // 2,
        } for item in _roi_items(config)]
        self._json({
            "ok": True,
            "meta": meta,
            "params": _param_map(config),
            "items": items,
            "pretty": json.dumps(parsed, ensure_ascii=False, indent=2),
            "text": text,
        })

    def _upload_config(self, query: dict[str, str]) -> None:
        brand = query.get("brand", "")
        if brand not in BRANDS:
            self._error("品牌非法")
            return
        name = _safe_name(query.get("name") or "config")
        raw = self._body()
        if not raw:
            self._error("请求体为空")
            return
        if len(raw) > 32 * 1024 * 1024:
            self._error("JSON 过大")
            return
        try:
            parsed = json.loads(raw.decode("utf-8-sig"))
        except Exception as exc:  # noqa: BLE001
            self._error("JSON 解析失败: {}".format(exc))
            return
        config = _config_root(parsed)
        if not _roi_items(config):
            self._error("该 JSON 没有 roiInfoSetExt / roiInfoVOList，不能作为 ROI 配置")
            return
        if not _param_map(config):
            self._error("该 JSON 没有 algorithmParamList 参数表")
            return
        rois = [it for it in _roi_items(config)
                if str(it.get("shapeType", "")).upper() == "POLYGON"
                and str(it.get("name", "")).startswith("roi_")]
        if not rois:
            self._error("该 JSON 没有 roi_N 多边形")
            return

        target_dir = brand_config_dir(brand)
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / (name + ".json")
        if target.is_file():
            backup_dir = HISTORY_DIR / brand
            backup_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            shutil.copy2(target, backup_dir / "{}.{}.json".format(name, stamp))
        target.write_text(json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf-8")
        self._json({
            "ok": True,
            "config": config_meta(target),
            "configs": list_configs(brand),
            "defaultModel": default_model(brand, name),
        })

    def _delete_config(self, query: dict[str, str]) -> None:
        args = dict(query)
        if not args.get("brand"):
            # 允许用 JSON body 传参（前端与脚本都通）
            try:
                raw = self._body()
                if raw:
                    payload = json.loads(raw.decode("utf-8"))
                    if isinstance(payload, dict):
                        args.update({k: str(v) for k, v in payload.items() if v is not None})
            except Exception:  # noqa: BLE001
                pass
        brand = args.get("brand", "")
        if brand not in BRANDS:
            self._error("品牌非法")
            return
        name = _safe_name(args.get("name", ""))
        target = brand_config_dir(brand) / (name + ".json")
        if not target.is_file():
            self._error("配置不存在", 404)
            return
        backup_dir = HISTORY_DIR / brand
        backup_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        shutil.move(str(target), str(backup_dir / "{}.deleted.{}.json".format(name, stamp)))
        self._json({"ok": True, "configs": list_configs(brand)})

    def _upload_video(self, query: dict[str, str]) -> None:
        original = urllib.parse.unquote(query.get("name") or "video.mp4")
        suffix = Path(original).suffix.lower() or ".mp4"
        if suffix not in VIDEO_SUFFIXES:
            self._error("仅支持 {}".format("、".join(sorted(VIDEO_SUFFIXES))))
            return
        stem = _safe_name(Path(original).stem)
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        target = UPLOAD_DIR / "{}_{}{}".format(stamp, stem, suffix)
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            self._error("请求体为空")
            return
        temp = target.with_suffix(target.suffix + ".part")
        written = 0
        with temp.open("wb") as handle:
            remaining = length
            while remaining > 0:
                chunk = self.rfile.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                handle.write(chunk)
                written += len(chunk)
                remaining -= len(chunk)
        if written != length:
            temp.unlink(missing_ok=True)
            self._error("上传不完整")
            return
        temp.replace(target)
        entry = None
        for item in video_registry():
            if Path(item["path"]) == target.resolve():
                entry = item
                break
        self._json({"ok": True, "video": entry, "info": probe_video(target)})

    def _upload_model(self, query: dict[str, str]) -> None:
        brand = query.get("brand", "")
        if brand not in BRANDS:
            self._error("品牌非法")
            return
        name = Path(urllib.parse.unquote(query.get("name") or "model.onnx")).name
        if not name.lower().endswith(".onnx"):
            self._error("仅支持 .onnx")
            return
        name = re.sub(r"[^\w.\-]+", "_", name)
        target_dir = MODEL_DIR / brand
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / name
        raw = self._body()
        if not raw:
            self._error("请求体为空")
            return
        target.write_bytes(raw)
        self._json({"ok": True, "models": list_models(brand), "name": name})

    def _start_render(self) -> None:
        try:
            payload = json.loads(self._body().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            self._error("请求体不是 JSON: {}".format(exc))
            return
        brand = payload.get("brand", "")
        if brand not in BRANDS:
            self._error("品牌非法")
            return
        config_name = _safe_name(payload.get("config", ""))
        config_path = brand_config_dir(brand) / (config_name + ".json")
        if not config_path.is_file():
            self._error("ROI 配置不存在")
            return
        video = resolve_video(payload.get("video", ""))
        if video is None:
            self._error("视频不存在，请先上传")
            return
        model_name = payload.get("model") or default_model(brand, config_name)
        if not any(item["name"] == model_name for item in list_models(brand)):
            self._error("模型不存在: {}".format(model_name))
            return

        job = Job({
            "brand": brand,
            "config": config_name,
            "model": model_name,
            "video": video["id"],
            "video_path": video["path"],
            "video_name": video["name"],
            "writeVideo": payload.get("writeVideo", True),
            "makePreview": payload.get("makePreview", True),
        })
        JOBS[job.id] = job
        JOB_ORDER.append(job.id)
        JOB_QUEUE.put(job.id)
        self._json({"ok": True, "job": job.as_dict(), "queue": len(JOB_ORDER)})


def _providers() -> list[str]:
    try:
        import onnxruntime as ort
        return list(ort.get_available_providers())
    except Exception:  # noqa: BLE001
        return []


def state_payload() -> dict[str, Any]:
    brands = []
    for brand in BRAND_ORDER:
        configs = list_configs(brand)
        brands.append({
            "id": brand,
            "label": BRANDS[brand]["label"],
            "hint": BRANDS[brand]["hint"],
            "dir": str(MODEL_DIR / brand),
            "root": str(BASE),
            "configs": configs,
            "models": list_models(brand),
            "defaultModel": default_model(brand, configs[0]["name"] if configs else ""),
        })
    jobs = [JOBS[job_id].as_dict() for job_id in reversed(JOB_ORDER[-20:]) if job_id in JOBS]
    return {
        "ok": True,
        "brands": brands,
        "videos": video_registry(),
        "jobs": jobs,
        "providers": _providers(),
        "serverTime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "root": str(BASE),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="本地 ROI 视频渲染台")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    for directory in (CONFIG_DIR, UPLOAD_DIR, OUTPUT_DIR, MODEL_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    seed_configs()
    load_history()

    threading.Thread(target=_worker, daemon=True).start()

    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    httpd.daemon_threads = True
    url = "http://{}:{}/".format(args.host, args.port)
    print("ROI 渲染台已启动: {}".format(url), flush=True)
    print("配置库: {}".format(CONFIG_DIR), flush=True)
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
