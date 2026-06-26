from pathlib import Path

import cv2
import yaml


def load_config(config_path="config.yaml"):
    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def ensure_parent_dir(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def ensure_project_dirs(config):
    outputs = config["outputs"]
    ensure_parent_dir(outputs["output_video"])
    ensure_parent_dir(outputs["events_csv"])
    ensure_parent_dir(outputs["summary_json"])
    Path("data/raw").mkdir(parents=True, exist_ok=True)


def open_video(source):
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise FileNotFoundError(f"Could not open video source: {source}")
    return capture


def get_video_info(capture, resize_width, resize_height):
    fps = capture.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    return {
        "fps": fps,
        "total_frames": total_frames,
        "width": resize_width,
        "height": resize_height,
    }


def create_video_writer(path, fps, width, height):
    ensure_parent_dir(path)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(path, fourcc, fps, (width, height))


def resize_frame(frame, width, height):
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
