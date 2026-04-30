# Semantic Occupancy Grid 2D

This script builds a 2D semantic occupancy grid from object detections stored in a JSON file.

It reads spatial object detections, updates a global map over time, tracks the robot trajectory, saves per-timestep JSON packets, and generates visualization images of the semantic map.

## Purpose

The goal of this script is to convert frame-by-frame object detections into a persistent 2D semantic map.

Each grid cell stores:

1. A confidence score
2. A semantic class ID

The script is useful for robotics, mapping, VLM scene summaries, and downstream planning systems that need a compact representation of detected objects in world coordinates.

---

## Main Features

- Builds a 2D semantic occupancy grid from global object detections
- Dynamically expands the map if detections fall outside the current grid bounds
- Accumulates confidence over repeated detections
- Stores semantic class labels per grid cell
- Tracks robot positions over time
- Computes object distance to the robot
- Optionally merges nearby objects of selected classes
- Saves per-timestep JSON files
- Saves annotated and clean map visualizations
- Creates a final sequence manifest

---

## Input JSON Format

The script expects a JSON file containing object detections and optionally robot capture poses.

Expected top-level fields:

```json
{
  "captures": [],
  "objects": [],
  "objects_deduped": []
}
```

The script uses `objects_deduped` if it exists. Otherwise, it falls back to `objects`.

### Capture Format

Each capture should contain:

```json
{
  "capture_id": 0,
  "position": {
    "x": 0.0,
    "y": 0.0
  },
  "rotation": {
    "z": 0.0
  },
  "image_path": "capture_0000.png"
}
```

Where:

- `capture_id` is the frame or capture index
- `position.x` and `position.y` are the robot position in world coordinates
- `rotation.z` is the robot yaw angle in degrees
- `image_path` is optional

### Object Detection Format

Each object should contain:

```json
{
  "capture_id": 0,
  "label": "tree",
  "score": 0.85,
  "world_position": {
    "x": 3.2,
    "y": -1.5
  }
}
```

Where:

- `capture_id` connects the object to a capture frame
- `label` is the semantic class name
- `score` is the detection confidence
- `world_position.x` and `world_position.y` are global object coordinates

---

## Output Files

The script creates an output directory, such as:

```text
UGV_test1/
```

For each timestep, it saves:

```text
step_0001_capture_0000.json
step_0001_capture_0000_annotated.png
step_0001_capture_0000_clean.png
```

At the end, it also saves:

```text
sequence_manifest.json
```

---

## Per-Timestep JSON Output

Each timestep JSON packet contains:

```json
{
  "schema_version": "1.0",
  "map_type": "semantic_occupancy_grid_2d_timestep",
  "step_index": 1,
  "capture_id": 0,
  "map_metadata": {},
  "robot": {},
  "scene_statistics": {},
  "objects": [],
  "active_cells": [],
  "summary_text": ""
}
```

Important fields:

- `map_metadata`: map bounds, resolution, active cell count, object count
- `robot`: trajectory so far and current robot pose
- `scene_statistics`: class histogram
- `objects`: discovered semantic objects sorted by confidence and distance
- `active_cells`: all active occupied grid cells
- `summary_text`: compact natural-language description for LLM or VLM use

---

## Configuration

Edit these values in the `__main__` section before running the script.

### Input JSON Path

```python
json_path = "/path/to/combined_spatial_map.json"
```

This should point to the spatial map JSON file.

### Output Directory

```python
output_dir = "UGV_test1"
```

All generated JSON and PNG files are saved here.

### Grid Resolution

```python
semantic_map = SemanticOccupancyGrid2D(resolution=0.5, initial_size=20)
```

- `resolution`: meters per grid cell
- `initial_size`: starting grid width and height in cells

For example, `resolution=0.5` means each grid cell represents 0.5 meters.

### Semantic Classes

```python
CLASS_MAP = {
    "unknown": 0,
    "church": 1,
    "tree": 2,
    "person": 3,
    "structure": 4,
}
```

Add or change labels here to match your detector output.

### Class Colors

```python
CLASS_COLORS = {
    "unknown": "gray",
    "church": "red",
    "tree": "green",
    "person": "blue",
    "structure": "orange",
}
```

These colors are used in the generated map plots.

### Object Merging

```python
CLASSES_TO_MERGE = ["church"]
MERGE_RADIUS = 4.0
```

Objects whose labels appear in `CLASSES_TO_MERGE` are merged if they are within `MERGE_RADIUS` meters of each other.

This is useful when a large object produces many nearby detections.

---

## How Confidence Updates Work

Each grid cell stores a confidence value.

When a new detection lands in a cell, confidence is updated using:

```python
new_conf = current_conf + conf - (current_conf * conf)
```

This behaves like probabilistic accumulation.

Examples:

- If a cell has confidence `0.0` and receives `0.8`, it becomes `0.8`
- If a cell has confidence `0.8` and receives `0.5`, it becomes `0.9`
- Repeated detections increase confidence but keep it bounded near `1.0`

The semantic class ID is updated when:

```python
conf > 0.5 or current_conf == 0
```

This means:

- Empty cells receive the new class label
- High-confidence detections can overwrite the current class label
- Low-confidence detections increase confidence but usually do not overwrite the class

---

## How to Run

Install dependencies:

```bash
pip install numpy matplotlib
```

Then run:

```bash
python semantic_occupancy_grid.py
```

Make sure the `json_path` variable points to a valid input JSON file.

---

## Main Code Structure

### `SemanticOccupancyGrid2D`

Main class that stores and updates the semantic map.

Important methods:

- `update_map_global(...)`
  - Adds detections to the global occupancy grid

- `get_discovered_objects(...)`
  - Returns active semantic objects above a confidence threshold

- `export_active_cells(...)`
  - Returns all active grid cells as JSON-friendly dictionaries

- `save_plots_for_timestep(...)`
  - Saves annotated and clean PNG visualizations

- `get_map_bounds(...)`
  - Returns current map bounds and resolution

### `load_capture_frames_from_json(...)`

Loads robot poses and object detections from the input JSON.

Returns:

```python
frame_data, robot_positions
```

### `build_timestep_packet(...)`

Builds the JSON packet for one timestep.

Includes:

- map metadata
- robot trajectory
- object list
- active grid cells
- scene statistics
- natural-language summary

### `save_timestep_artifacts(...)`

Saves all outputs for one timestep:

- JSON packet
- annotated plot
- clean plot

### `save_final_manifest(...)`

Saves a final manifest listing all timestep outputs.

---

## Notes for LLMs

This script creates a persistent semantic map from object detections.

The most important output for language or reasoning systems is the per-timestep JSON packet. In particular:

- Use `summary_text` for a compact natural-language scene description.
- Use `objects` for high-level detected semantic objects.
- Use `active_cells` for lower-level grid-cell details.
- Use `robot.current_pose` and `robot.trajectory_so_far` for robot state.
- Use `scene_statistics.class_histogram` for object counts by class.

The map is cumulative: later timesteps contain information from earlier detections.

---

## Limitations

- The script only maps 2D position using `x` and `y`.
- Height or full 3D geometry is not represented.
- Object classes must be manually defined in `CLASS_MAP`.
- Input detections are assumed to already be in global/world coordinates.
- Object merging is simple distance-based clustering, not full tracking.
- Confidence accumulation assumes repeated detections increase belief in a cell.

---

## Suggested File Name

```text
semantic_occupancy_grid.py
```

Suggested README name:

```text
README.md
```
