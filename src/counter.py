import cv2


class LineCounter:
    def __init__(self, lines):
        self.lines = [self._build_line(line) for line in lines]

    def update(self, detections, frame_number, timestamp):
        events = []

        if detections.tracker_id is None:
            return events

        for xyxy, tracker_id in zip(detections.xyxy, detections.tracker_id):
            if tracker_id is None:
                continue

            track_id = int(tracker_id)
            center = self._box_center(xyxy)

            for line in self.lines:
                side = self._point_side(center, line)
                previous_side = line["track_sides"].get(track_id)
                line["track_sides"][track_id] = side

                if previous_side is None or previous_side == side:
                    continue

                direction = "IN" if previous_side < side else "OUT"
                if not self._within_line_segment_y(center, line):
                    continue

                if track_id in line["counted_tracks"]:
                    continue

                if direction == line["arrival_direction"]:
                    line["arrival_tracks"].add(track_id)
                    if direction == "IN":
                        line["in_count"] += 1
                    else:
                        line["out_count"] += 1
                elif direction == "IN":
                    line["in_count"] += 1
                else:
                    line["out_count"] += 1

                line["counted_tracks"].add(track_id)
                events.append(
                    {
                        "frame": frame_number,
                        "timestamp": round(timestamp, 3),
                        "track_id": track_id,
                        "line": line["name"],
                        "direction": direction,
                        "event_label": self._event_label(line, direction),
                        "x": int(center[0]),
                        "y": int(center[1]),
                    }
                )

        return events

    def draw(self, frame):
        for line in self.lines:
            cv2.line(frame, line["start"], line["end"], (0, 255, 255), 2)
            cv2.putText(
                frame,
                line["label"],
                (line["start"][0] + 8, max(25, line["start"][1] - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

        bus_exits = self._line_arrival_count("bus_exit_line")
        building_entries = self._line_arrival_count("building_entry_line")
        walk_away = self._estimated_walk_away()
        bus_label = self._line_count_label("bus_exit_line", "Bus Exits")
        building_label = self._line_count_label(
            "building_entry_line", "Building Entries"
        )

        cv2.putText(
            frame,
            f"{bus_label}: {bus_exits}  {building_label}: {building_entries}  Walk Away: {walk_away}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return frame

    def summary(self):
        bus_exits = self._line_arrival_count("bus_exit_line")
        building_entries = self._line_arrival_count("building_entry_line")
        return {
            "lines": [self._line_summary(line) for line in self.lines],
            "total_bus_exits": bus_exits,
            "total_building_entries": building_entries,
            "estimated_walk_away": self._estimated_walk_away(),
            "total_crossing_events": sum(
                line["in_count"] + line["out_count"] for line in self.lines
            ),
        }

    def _build_line(self, line):
        arrival_direction = line.get("arrival_direction", "OUT").upper()
        if arrival_direction not in {"IN", "OUT"}:
            raise ValueError("arrival_direction must be 'IN' or 'OUT'")

        return {
            "name": line["name"],
            "label": line.get("label", line["name"]),
            "start": tuple(line["line_start"]),
            "end": tuple(line["line_end"]),
            "count_label": line.get("count_label", line.get("label", line["name"])),
            "event_label": line.get("event_label", line.get("label", line["name"])),
            "arrival_direction": arrival_direction,
            "track_sides": {},
            "counted_tracks": set(),
            "arrival_tracks": set(),
            "in_count": 0,
            "out_count": 0,
        }

    def _event_label(self, line, direction):
        if direction == line["arrival_direction"]:
            return line["event_label"]
        return "Reverse Crossing"

    def _line_arrival_count(self, line_name):
        line = self._find_line(line_name)
        if line is None:
            return 0
        return len(line["arrival_tracks"])

    def _line_count_label(self, line_name, default):
        line = self._find_line(line_name)
        if line is None:
            return default
        return line["count_label"]

    def _line_summary(self, line):
        return {
            "name": line["name"],
            "label": line["label"],
            "count_label": line["count_label"],
            "event_label": line["event_label"],
            "arrival_direction": line["arrival_direction"],
            "in": line["in_count"],
            "out": line["out_count"],
            "count": len(line["arrival_tracks"]),
            "track_ids": sorted(line["arrival_tracks"]),
            "total_crossings": line["in_count"] + line["out_count"],
        }

    def _estimated_walk_away(self):
        bus_exits = self._line_arrival_count("bus_exit_line")
        building_entries = self._line_arrival_count("building_entry_line")
        return max(0, bus_exits - building_entries)

    def _find_line(self, line_name):
        for line in self.lines:
            if line["name"] == line_name:
                return line
        return None

    def _box_center(self, xyxy):
        x1, y1, x2, y2 = xyxy
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    def _point_side(self, point, line):
        x, y = point
        x1, y1 = line["start"]
        x2, y2 = line["end"]
        value = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
        return 1 if value >= 0 else -1

    def _within_line_segment_y(self, point, line):
        _, y = point
        y1 = line["start"][1]
        y2 = line["end"][1]
        return min(y1, y2) <= y <= max(y1, y2)
