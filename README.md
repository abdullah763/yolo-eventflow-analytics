# YOLO EventFlow Analytics

**Shuttle/Bus Passenger Arrival Analytics for Events**

A lightweight computer vision analytics prototype for shuttle passenger arrival counting at events, seminars, conferences, expos, and venues.

This project uses [**Ultralytics YOLO**](https://docs.ultralytics.com/) for person detection, **YOLOv8 Nano** (`yolov8n.pt`) as the default lightweight model, [**ByteTrack**](https://arxiv.org/abs/2110.06864) with [**Supervision**](https://supervision.roboflow.com/) for multi-object tracking, [**OpenCV**](https://opencv.org/) for video processing, and CSV/JSON outputs for simple analytics reporting.

## Demo

![YOLO EventFlow Analytics Demo](assets/demo_eventflow.gif)

The demo shows a shuttle/bus arrival scenario where passengers exit the bus and walk toward the building side. The system detects and tracks people, then uses two configurable vertical counting lines to estimate bus exits, building entries, and walk-away count.

## Sample Output

![YOLO EventFlow Analytics Sample Output](assets/sample_screenshot.jpg)

The output overlay displays live event logistics metrics:

- **Bus Exits**
- **Building Entries**
- **Walk Away**

## Demo Scenario

The current demo is a real-world shuttle/bus drop-off scenario. People exit a bus and walk toward an event or venue area. The system detects people, assigns tracking IDs, and counts passenger movement across two virtual vertical lines: one near the bus exit and one closer to the building or event entrance.

This turns a simple video clip into useful event arrival analytics:

- **Bus Exits**: people crossing the bus exit line
- **Building Entries**: people crossing the building entry line
- **Walk Away**: estimated as `Bus Exits - Building Entries`, clamped to `0`
- **total_line_crossing_events**: total crossings recorded across both counting lines, not total unique people

The default configured arrival direction is `OUT` for both lines. If your line placement or camera angle makes passengers register as `IN`, change the line's `arrival_direction` in `config.yaml`.

## Use Case

This project can be useful for:

- Event shuttle arrival monitoring
- Seminar and conference guest flow analysis
- Venue entrance flow estimation
- Post-event crowd movement reporting

## Features

- Person-only detection using COCO class `0`
- YOLOv8 Nano model by default: `yolov8n.pt`
- ByteTrack/Supervision tracking with unique person IDs
- Two vertical line-crossing counters for shuttle passenger movement
- Event-focused labels such as `Bus Exits`, `Building Entries`, and `Walk Away`
- Frame resizing before inference for better performance on lightweight machines
- Configurable frame skipping with `process_every_n_frames`
- Annotated output video with bounding boxes, track IDs, counting lines, and live counts
- CSV event logging and JSON summary export
- Simple YAML-based configuration

## How It Works

1. Load settings from `config.yaml`.
2. Open the shuttle/bus arrival video with OpenCV.
3. Resize each frame before inference.
4. Run YOLO person detection every N frames.
5. Pass detections into ByteTrack/Supervision to assign tracking IDs.
6. Track each person's center point relative to the virtual counting lines.
7. Record a crossing event when a tracked person moves across either line.
8. Save an annotated video, `events.csv`, and `summary.json`.

## System Workflow

![YOLO EventFlow Analytics System Workflow](assets/systemworkflow.png)

The pipeline reads an input video frame by frame, resizes frames for efficient processing, detects people using YOLOv8, tracks them using ByteTrack/Supervision, applies two configured vertical counting lines, and generates annotated video, CSV event logs, and JSON summary output.

This workflow shows that the project is more than a simple detector: it demonstrates a complete analytics pipeline with detection, tracking, counting, visualization, and reporting for an event shuttle arrival use case.

## Technical Highlights

- **Event shuttle use case:** The project is positioned around a bus/shuttle drop-off scene where passengers exit and walk toward an event or venue entrance.
- **Person-only detection:** The system filters YOLO detections to COCO class `0`, keeping the pipeline focused on passengers and pedestrians.
- **Multi-object tracking:** Each detected person is assigned a tracking ID using ByteTrack/Supervision, allowing the system to follow the same person across frames.
- **Line-crossing analytics:** Two virtual vertical lines and center-point movement logic are used to estimate bus exits, building entries, and walk-away count. Crossings are only counted when the person's center point is within the configured vertical line segment.
- **Event-level reporting:** Each crossing event is stored with frame number, timestamp, track ID, line name, raw direction, event label, and crossing coordinates.
- **Lightweight performance:** The pipeline uses `yolov8n.pt`, frame resizing, and configurable frame skipping to make the project practical on lightweight machines.
- **Clean modular design:** Detection, tracking, counting, analytics writing, and utility functions are separated into different files under `src/`.

## Project Structure

```text
.
├── app.py
├── config.yaml
├── requirements.txt
├── README.md
├── assets
│   ├── demo_eventflow.gif
│   ├── sample_screenshot.jpg
│   └── systemworkflow.png
├── data
│   └── raw
│       └── bus_arrival.mp4
├── outputs
│   ├── reports
│   │   ├── events.csv
│   │   └── summary.json
│   └── videos
│       └── annotated_video.mp4
└── src
    ├── analytics.py
    ├── counter.py
    ├── detector.py
    ├── tracker.py
    └── utils.py
```

## Installation

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Place your shuttle or bus arrival video in `data/raw/` and update the video path in `config.yaml` if needed:

```yaml
video:
  source: "data/raw/bus_arrival.mp4"
```

Run the project:

```bash
python app.py
```

Press `q` to stop the preview window early.

## Output Files

The project saves three main outputs:

```text
outputs/videos/annotated_video.mp4
outputs/reports/events.csv
outputs/reports/summary.json
```

`annotated_video.mp4` contains the processed video with person boxes, track IDs, the two virtual counting lines, and live bus exit, building entry, and walk-away counts.

`events.csv` stores each line-crossing event with frame number, timestamp, track ID, line name, raw direction, event label, and crossing coordinates.

`summary.json` stores a compact run summary, including:

- `scenario`: `shuttle_passenger_arrival`
- `source_video`
- `model`
- `analytics.total_bus_exits`
- `analytics.total_building_entries`
- `analytics.estimated_walk_away`
- `analytics.total_line_crossing_events`
- `counting_lines`
- video metadata and processing settings

Example summary:

```json
{
  "scenario": "shuttle_passenger_arrival",
  "source_video": "data/raw/bus_arrival.mp4",
  "model": "yolov8n.pt",
  "processed_every_n_frames": 1,
  "analytics": {
    "total_bus_exits": 16,
    "total_building_entries": 12,
    "estimated_walk_away": 4,
    "total_line_crossing_events": 28
  },
  "counting_lines": [
    {
      "name": "bus_exit_line",
      "label": "Bus Exit Line",
      "metric": "Bus Exits",
      "count": 16,
      "unique_tracks_counted": 16
    },
    {
      "name": "building_entry_line",
      "label": "Building Entry Line",
      "metric": "Building Entries",
      "count": 12,
      "unique_tracks_counted": 12
    }
  ]
}
```

## Configuration

Key settings live in `config.yaml`:

```yaml
model:
  name: "yolov8n.pt"
  confidence: 0.35
  classes: [0]

video:
  source: "data/raw/bus_arrival.mp4"
  resize_width: 960
  resize_height: 540
  process_every_n_frames: 1

counting:
  lines:
    - name: "bus_exit_line"
      label: "Bus Exit Line"
      line_start: [430, 230]
      line_end: [430, 500]
      count_label: "Bus Exits"
      event_label: "Bus Exit"
      arrival_direction: "OUT"
    - name: "building_entry_line"
      label: "Building Entry Line"
      line_start: [640, 230]
      line_end: [640, 500]
      count_label: "Building Entries"
      event_label: "Building Entry"
      arrival_direction: "OUT"
```

For a new bus or shuttle camera angle, adjust each line's `line_start` and `line_end` so the first vertical line sits near the bus exit and the second sits closer to the building or event entrance. If passengers are being counted as reverse crossings, switch that line's `arrival_direction` between `OUT` and `IN`.

## Limitations

- Counting accuracy depends strongly on virtual line placement.
- The current version uses fixed line coordinates for the demo video.
- Walk Away is an MVP estimate based on `Bus Exits - Building Entries`.
- Occlusion, missed detections, and tracking ID switches can affect counts.
- This is a lightweight offline video analytics prototype, not a production deployment system.
- Real deployment would require camera calibration, privacy and consent planning, reliable stream handling, monitoring, and stronger validation.
- Fast motion, heavy blur, poor lighting, or unusual camera angles may reduce detection and tracking quality.
- The current implementation uses a simple center-point line crossing rule.
- Future versions can add [CLI-based line adjustment](https://docs.python.org/3/library/argparse.html), [polygon zones](https://docs.opencv.org/4.x/dc/d48/tutorial_point_polygon_test.html), [RTSP camera support](https://en.wikipedia.org/wiki/Real-Time_Streaming_Protocol), a [dashboard](https://streamlit.io/), or stronger trackers such as [BoT-SORT](https://arxiv.org/abs/2206.14651).

## Future Improvements

- Add a [polygon-based arrival zone](https://docs.opencv.org/4.x/dc/d48/tutorial_point_polygon_test.html).
- Add support for multiple shuttle doors or multiple counting lines.
- Export per-minute arrival statistics.
- Add a no-display batch mode for server environments.
- Add evaluation scripts for manually labeled test clips.
- Improve handling for ID switches and repeated crossings.
- Add [CLI-based line adjustment](https://docs.python.org/3/library/argparse.html).
- Add [RTSP camera support](https://en.wikipedia.org/wiki/Real-Time_Streaming_Protocol).
- Add a [dashboard](https://streamlit.io/) for reviewing results.
- Evaluate stronger trackers such as [BoT-SORT](https://arxiv.org/abs/2206.14651).

## Privacy Note

This project processes video locally and writes outputs to local files. For real-world event or venue use, avoid storing personally identifiable video unless you have permission, consent, and a clear retention policy. Consider blurring faces or sharing only anonymized analytics outputs when publishing demos.

## Repository Notes

Large raw videos and model weights are ignored to keep the repository lightweight. The demo GIF, sample screenshot, and workflow image are included under `assets/`.

This project is an offline video analytics prototype designed for portfolio demonstration and experimentation.

## Author

**Abdullah Baloch**

GitHub: [abdullah763](https://github.com/abdullah763)  
LinkedIn: [Abdullah Baloch](https://www.linkedin.com/in/abdullahbaloch/)
