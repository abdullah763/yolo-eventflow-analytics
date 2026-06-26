import cv2
import supervision as sv

from src.analytics import AnalyticsWriter
from src.counter import LineCounter
from src.detector import PersonDetector
from src.tracker import PersonTracker
from src.utils import (
    create_video_writer,
    ensure_project_dirs,
    get_video_info,
    load_config,
    open_video,
    resize_frame,
)


def main():
    config = load_config()
    ensure_project_dirs(config)

    video_config = config["video"]
    output_config = config["outputs"]

    capture = open_video(video_config["source"])
    video_info = get_video_info(
        capture,
        video_config["resize_width"],
        video_config["resize_height"],
    )

    detector = PersonDetector(
        model_name=config["model"]["name"],
        confidence=config["model"]["confidence"],
        classes=config["model"]["classes"],
    )
    tracker = PersonTracker()
    counter = LineCounter(
        lines=config["counting"]["lines"],
    )
    analytics = AnalyticsWriter(
        events_csv=output_config["events_csv"],
        summary_json=output_config["summary_json"],
    )

    writer = None
    if output_config["save_video"]:
        writer = create_video_writer(
            output_config["output_video"],
            video_info["fps"],
            video_info["width"],
            video_info["height"],
        )

    box_annotator = sv.BoxAnnotator(thickness=2)
    label_annotator = sv.LabelAnnotator(text_thickness=1, text_scale=0.5)
    last_detections = sv.Detections.empty()
    frame_number = 0
    process_every = max(1, int(video_config["process_every_n_frames"]))

    while True:
        ok, frame = capture.read()
        if not ok:
            break

        frame_number += 1
        frame = resize_frame(frame, video_info["width"], video_info["height"])
        timestamp = frame_number / video_info["fps"]

        if frame_number % process_every == 0:
            detections = detector.detect(frame)
            last_detections = tracker.update(detections)
            events = counter.update(last_detections, frame_number, timestamp)
            analytics.add_events(events)

        labels = []
        if last_detections.tracker_id is not None:
            labels = [f"person #{track_id}" for track_id in last_detections.tracker_id]

        annotated = box_annotator.annotate(frame.copy(), last_detections)
        annotated = label_annotator.annotate(annotated, last_detections, labels)
        annotated = counter.draw(annotated)

        if writer is not None:
            writer.write(annotated)

        cv2.imshow("YOLO EventFlow Analytics", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    capture.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()

    analytics.save_events()
    analytics.save_summary(counter.summary(), video_info, config)

    print(f"Saved events to {output_config['events_csv']}")
    print(f"Saved summary to {output_config['summary_json']}")
    if output_config["save_video"]:
        print(f"Saved annotated video to {output_config['output_video']}")


if __name__ == "__main__":
    main()
