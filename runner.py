#!/usr/bin/env python3
"""统一 ROI 渲染执行器。

两种品牌各自复用现场排查脚本，不改动原文件：
  * 建邦  -> pipelines/jianbang/batch_render.py  (process_video, 事件 PUSH_STEEL/PUSH_CLEARED)
  * 镔鑫  -> pipelines/binxin/pushsteel_mvp.py   (main,        事件 ARRIVED/LEFT)

调用方式（由 server.py 以子进程方式启动，输出即为网页里的实时日志）：

    python runner.py --brand jianbang --video V.mp4 --onnx M.onnx --roi C.json --output OUT [--no-video]

stdout 会打印进度行，便于网页轮询；进度真值仍以 OUT/frames.jsonl 行数为准。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent

BRAND_DIRS = {
    "jianbang": BASE / "pipelines" / "jianbang",
    "binxin": BASE / "pipelines" / "binxin",
}


def _log(message: str) -> None:
    print(message, flush=True)


def _load_params(module, roi_path: Path) -> dict[str, str]:
    config = module._config_root(module._load_json(roi_path))
    return module._param_map(config)


def run_jianbang(video: Path, onnx: Path, roi: Path, output: Path, write_video: bool) -> int:
    brand_dir = BRAND_DIRS["jianbang"]
    sys.path.insert(0, str(brand_dir))
    import batch_render as br  # type: ignore

    br.ROI_JSON_PATH = roi
    br.ONNX_PATH = onnx
    br.OUTPUT_BASE = output.parent
    br.WRITE_ANNOTATED_VIDEO = write_video

    params = _load_params(br, roi)
    conf = br._number(params, "confidence_threshold", 0.3)
    _log("[建邦] 视频 : {}".format(video))
    _log("[建邦] 模型 : {} @{}".format(onnx.name, br.IMAGE_SIZE))
    _log("[建邦] ROI  : {} (camera={})".format(roi.name, params.get("camera_name", "-")))
    _log("[建邦] 参数 : fluid={} conf={} overlap_ratio_th={} place_count_th={} decay={}".format(
        params.get("fluid_str", "-"), conf,
        params.get("overlap_ratio_threshold", "-"),
        params.get("place_count_threshold", "-"),
        params.get("alarm_decay_step", "-")))

    engine = br.YoloSegOnnx(onnx, (br.IMAGE_SIZE, br.IMAGE_SIZE), conf)
    summary = br.process_video(video, engine, output)

    events = summary.get("events", [])
    _log("完成 {} 帧 / {}s / 事件 {} 条 -> {}".format(
        summary.get("frame_count"), summary.get("elapsed_seconds"), len(events), output))
    for event in events:
        _log("  事件 {} F{} @{:.2f}s".format(
            event.get("event"), event.get("fluid"), float(event.get("timestamp_ms", 0)) / 1000.0))
    return 0


def run_binxin(video: Path, onnx: Path, roi: Path, output: Path, write_video: bool) -> int:
    brand_dir = BRAND_DIRS["binxin"]
    sys.path.insert(0, str(brand_dir))
    import pushsteel_mvp as mvp  # type: ignore

    mvp.VIDEO_PATH = video
    mvp.ONNX_PATH = onnx
    mvp.ROI_JSON_PATH = roi
    mvp.OUTPUT_DIR = output
    mvp.WRITE_ANNOTATED_VIDEO = write_video
    mvp.USE_SEGMENTATION_MASKS = False
    sys.argv = ["pushsteel_mvp.py"]
    _log("[镔鑫] 视频 : {}".format(video))
    _log("[镔鑫] 模型 : {} @{}".format(onnx.name, mvp.IMAGE_SIZE))
    _log("[镔鑫] ROI  : {}".format(roi.name))

    mvp.main()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Unified ROI render runner (建邦 / 镔鑫)")
    parser.add_argument("--brand", required=True, choices=sorted(BRAND_DIRS))
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--onnx", required=True, type=Path)
    parser.add_argument("--roi", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--no-video", action="store_true", help="只出证据 JSON，不写标注视频")
    args = parser.parse_args()

    for label, path in (("视频", args.video), ("模型", args.onnx), ("ROI", args.roi)):
        if not path.is_file():
            _log("ERROR: {}文件不存在: {}".format(label, path))
            return 2

    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    write_video = not args.no_video

    if args.brand == "jianbang":
        code = run_jianbang(args.video, args.onnx, args.roi, args.output, write_video)
    else:
        code = run_binxin(args.video, args.onnx, args.roi, args.output, write_video)

    _log("总耗时 {:.1f}s".format(time.perf_counter() - started))
    return code


if __name__ == "__main__":
    sys.exit(main())
