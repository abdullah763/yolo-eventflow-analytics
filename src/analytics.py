import csv
import json
from pathlib import Path


class AnalyticsWriter:
    def __init__(self, events_csv, summary_json):
        self.events_csv = Path(events_csv)
        self.summary_json = Path(summary_json)
        self.events = []

    def add_events(self, events):
        self.events.extend(events)

    def save_events(self):
        self.events_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "frame",
            "timestamp",
            "track_id",
            "line",
            "direction",
            "event_label",
            "x",
            "y",
        ]

        with self.events_csv.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.events)

    def save_summary(self, counter_summary, video_info, config):
        self.summary_json.parent.mkdir(parents=True, exist_ok=True)
        analytics = {
            "total_bus_exits": counter_summary["total_bus_exits"],
            "total_building_entries": counter_summary["total_building_entries"],
            "estimated_walk_away": counter_summary["estimated_walk_away"],
            "total_line_crossing_events": counter_summary["total_crossing_events"],
        }
        counting_lines = [
            {
                "name": line["name"],
                "label": line["label"],
                "metric": line["count_label"],
                "count": line["count"],
                "unique_tracks_counted": line["count"],
            }
            for line in counter_summary["lines"]
        ]
        summary = {
            "scenario": "shuttle_passenger_arrival",
            "source_video": config["video"]["source"],
            "model": config["model"]["name"],
            "processed_every_n_frames": config["video"]["process_every_n_frames"],
            "video": video_info,
            "analytics": analytics,
            "counting_lines": counting_lines,
            "events_saved": len(self.events),
        }

        with self.summary_json.open("w", encoding="utf-8") as file:
            json.dump(summary, file, indent=2)
