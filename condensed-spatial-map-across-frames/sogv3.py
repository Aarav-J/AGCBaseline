import os
import numpy as np
import math
import json
import matplotlib.pyplot as plt


class SemanticOccupancyGrid2D:
    def __init__(self, resolution=0.5, initial_size=100):
        self.resolution = resolution
        # Channel 0: Confidence score, Channel 1: Semantic Class ID
        self.grid = np.zeros((initial_size, initial_size, 2), dtype=np.float32)

        self.origin_world_x = -(initial_size * self.resolution) / 2.0
        self.origin_world_y = -(initial_size * self.resolution) / 2.0

    def _world_to_grid(self, world_x, world_y):
        idx_x = int(np.floor((world_x - self.origin_world_x) / self.resolution))
        idx_y = int(np.floor((world_y - self.origin_world_y) / self.resolution))
        return idx_x, idx_y

    def _grid_to_world(self, idx_x, idx_y):
        world_x = self.origin_world_x + (idx_x * self.resolution) + (self.resolution / 2.0)
        world_y = self.origin_world_y + (idx_y * self.resolution) + (self.resolution / 2.0)
        return world_x, world_y

    def _ensure_bounds(self, idx_x, idx_y):
        pad_x_min = abs(idx_x) if idx_x < 0 else 0
        pad_y_min = abs(idx_y) if idx_y < 0 else 0

        pad_x_max = (idx_x - self.grid.shape[0] + 1) if idx_x >= self.grid.shape[0] else 0
        pad_y_max = (idx_y - self.grid.shape[1] + 1) if idx_y >= self.grid.shape[1] else 0

        if any([pad_x_min, pad_y_min, pad_x_max, pad_y_max]):
            self.grid = np.pad(
                self.grid,
                ((pad_x_min, pad_x_max), (pad_y_min, pad_y_max), (0, 0)),
                mode='constant',
                constant_values=0
            )
            self.origin_world_x -= pad_x_min * self.resolution
            self.origin_world_y -= pad_y_min * self.resolution

            return self._world_to_grid(
                self.origin_world_x + (idx_x + pad_x_min) * self.resolution,
                self.origin_world_y + (idx_y + pad_y_min) * self.resolution
            )
        return idx_x, idx_y

    def update_map_global(self, detections, class_map):
        """
        detections: list of tuples
            (global_x, global_y, class_name, conf)
        """
        for global_x, global_y, class_name, conf in detections:
            if class_name not in class_map:
                continue
            class_id = class_map[class_name]

            idx_x, idx_y = self._world_to_grid(global_x, global_y)
            idx_x, idx_y = self._ensure_bounds(idx_x, idx_y)

            current_conf = self.grid[idx_x, idx_y, 0]
            new_conf = current_conf + conf - (current_conf * conf)

            self.grid[idx_x, idx_y, 0] = new_conf

            if conf > 0.5 or current_conf == 0:
                self.grid[idx_x, idx_y, 1] = class_id

    def get_discovered_objects(self, id_to_name_map, conf_threshold=0.05, classes_to_merge=None, merge_radius=4.0):
        if classes_to_merge is None:
            classes_to_merge = []
            
        objects = []
        active_indices = np.argwhere(self.grid[:, :, 0] > conf_threshold)

        for idx_x, idx_y in active_indices:
            conf = float(self.grid[idx_x, idx_y, 0])
            class_id = int(self.grid[idx_x, idx_y, 1])
            world_x, world_y = self._grid_to_world(idx_x, idx_y)
            class_name = id_to_name_map.get(class_id, "Unknown")

            objects.append({
                "label": class_name,
                "x": float(world_x),
                "y": float(world_y),
                "confidence": float(conf),
                "grid_idx_x": int(idx_x),
                "grid_idx_y": int(idx_y),
            })

        # Return early if no merging is required
        if not classes_to_merge:
            return objects

        # MERGE LOGIC
        final_objects = []
        objects_by_label = {}
        
        # Group objects by label
        for obj in objects:
            objects_by_label.setdefault(obj["label"], []).append(obj)
            
        merge_classes_lower = [c.lower() for c in classes_to_merge]

        for label, obj_list in objects_by_label.items():
            if label.lower() not in merge_classes_lower:
                # Add non-mergeable objects directly
                final_objects.extend(obj_list)
            else:
                # Sort by confidence descending to anchor on the strongest detection
                obj_list.sort(key=lambda o: o["confidence"], reverse=True)
                merged_for_class = []
                
                for obj in obj_list:
                    is_merged = False
                    for m_obj in merged_for_class:
                        dist = math.hypot(obj["x"] - m_obj["x"], obj["y"] - m_obj["y"])
                        if dist <= merge_radius:
                            # Update confidence to the max between the two (or you could accumulate)
                            m_obj["confidence"] = max(m_obj["confidence"], obj["confidence"])
                            is_merged = True
                            break
                    if not is_merged:
                        merged_for_class.append(obj)
                        
                final_objects.extend(merged_for_class)

        return final_objects

    def print_discovered_objects(self, id_to_name_map, conf_threshold=0.05, classes_to_merge=None, merge_radius=4.0):
        print(f"{'Object':<12} | {'Global X':>10} | {'Global Y':>10} | {'Total Confidence'}")
        print("-" * 60)

        objects = self.get_discovered_objects(
            id_to_name_map, 
            conf_threshold=conf_threshold, 
            classes_to_merge=classes_to_merge, 
            merge_radius=merge_radius
        )
        
        for obj in objects:
            print(
                f"{obj['label']:<12} | "
                f"{obj['x']:>10.2f} | "
                f"{obj['y']:>10.2f} | "
                f"{obj['confidence']:.2f}"
            )

    def get_map_bounds(self):
        width = self.grid.shape[0]
        height = self.grid.shape[1]

        min_x = self.origin_world_x
        min_y = self.origin_world_y
        max_x = self.origin_world_x + width * self.resolution
        max_y = self.origin_world_y + height * self.resolution

        return {
            "min_x": float(min_x),
            "min_y": float(min_y),
            "max_x": float(max_x),
            "max_y": float(max_y),
            "width_cells": int(width),
            "height_cells": int(height),
            "resolution_m_per_cell": float(self.resolution),
        }

    def export_active_cells(self, id_to_name_map, conf_threshold=0.05):
        cells = []
        active_indices = np.argwhere(self.grid[:, :, 0] > conf_threshold)

        for idx_x, idx_y in active_indices:
            conf = float(self.grid[idx_x, idx_y, 0])
            class_id = int(self.grid[idx_x, idx_y, 1])
            world_x, world_y = self._grid_to_world(idx_x, idx_y)

            cells.append({
                "grid_idx_x": int(idx_x),
                "grid_idx_y": int(idx_y),
                "world_x": float(world_x),
                "world_y": float(world_y),
                "confidence": float(conf),
                "class_id": int(class_id),
                "label": id_to_name_map.get(class_id, "Unknown"),
            })

        return cells

    def _plot_base(
        self,
        id_to_name_map,
        robot_positions,
        title="",
        annotate_objects=True,
        annotate_robot=True,
        conf_threshold=0.05,
        color_map=None,
        classes_to_merge=None,
        merge_radius=4.0
    ):
        if color_map is None:
            color_map = {}

        objects = self.get_discovered_objects(
            id_to_name_map, 
            conf_threshold=conf_threshold,
            classes_to_merge=classes_to_merge,
            merge_radius=merge_radius
        )

        plt.figure(figsize=(12, 10))

        if objects:
            # Group objects by their label to ensure legend works nicely and colors map correctly
            grouped_objs = {}
            for obj in objects:
                label = obj["label"]
                if label not in grouped_objs:
                    grouped_objs[label] = []
                grouped_objs[label].append(obj)

            for label, objs_in_class in grouped_objs.items():
                xs = [obj["x"] for obj in objs_in_class]
                ys = [obj["y"] for obj in objs_in_class]
                sizes = [50 + 180 * obj["confidence"] for obj in objs_in_class]
                
                # Fetch color from map, default to 'gray' if not specified
                c = color_map.get(label.lower(), 'gray')

                plt.scatter(xs, ys, s=sizes, c=c, label=label.capitalize())

            if annotate_objects:
                for obj in objects:
                    label_text = f"{obj['label']} ({obj['confidence']:.2f})"
                    plt.annotate(
                        label_text,
                        (obj["x"], obj["y"]),
                        xytext=(5, 5),
                        textcoords="offset points",
                        fontsize=8
                    )

        if robot_positions:
            rx = [p["x"] for p in robot_positions]
            ry = [p["y"] for p in robot_positions]
            plt.plot(rx, ry, marker='o', color='blue', linewidth=2, label="Robot Path")

            last_pose = robot_positions[-1]
            arrow_len = max(0.8, 2.0 * self.resolution)
            dx = arrow_len * math.cos(last_pose["yaw_rad"])
            dy = arrow_len * math.sin(last_pose["yaw_rad"])
            plt.arrow(
                last_pose["x"], last_pose["y"],
                dx, dy,
                head_width=0.35,
                head_length=0.45,
                fc='blue', ec='blue',
                length_includes_head=True
            )

            if annotate_robot:
                for p in robot_positions:
                    frame_text = f"R{p['capture_id']}"
                    plt.annotate(
                        frame_text,
                        (p["x"], p["y"]),
                        xytext=(5, -10),
                        textcoords="offset points",
                        fontsize=9
                    )

        bounds = self.get_map_bounds()
        plt.xlim(bounds["min_x"], bounds["max_x"])
        plt.ylim(bounds["min_y"], bounds["max_y"])

        plt.xlabel("World X")
        plt.ylabel("World Y")
        plt.title(title)
        plt.grid(True)
        plt.axis("equal")
        
        # Move legend outside or keep it neat
        plt.legend(loc="upper right", bbox_to_anchor=(1.15, 1.0))
        plt.tight_layout()

    def save_plots_for_timestep(
        self,
        id_to_name_map,
        robot_positions_so_far,
        output_dir,
        step_idx,
        capture_id,
        conf_threshold=0.05,
        color_map=None,
        classes_to_merge=None,
        merge_radius=4.0
    ):
        os.makedirs(output_dir, exist_ok=True)

        prefix = f"step_{step_idx:04d}_capture_{capture_id:04d}"

        self._plot_base(
            id_to_name_map=id_to_name_map,
            robot_positions=robot_positions_so_far,
            title=f"Semantic Occupancy Grid - Step {step_idx} (Capture {capture_id})",
            annotate_objects=True,
            annotate_robot=True,
            conf_threshold=conf_threshold,
            color_map=color_map,
            classes_to_merge=classes_to_merge,
            merge_radius=merge_radius
        )
        annotated_path = os.path.join(output_dir, f"{prefix}_annotated.png")
        plt.savefig(annotated_path, dpi=300, bbox_inches="tight")
        plt.close()

        self._plot_base(
            id_to_name_map=id_to_name_map,
            robot_positions=robot_positions_so_far,
            title=f"Semantic Occupancy Grid - Step {step_idx}",
            annotate_objects=False,
            annotate_robot=False,
            conf_threshold=conf_threshold,
            color_map=color_map,
            classes_to_merge=classes_to_merge,
            merge_radius=merge_radius
        )
        clean_path = os.path.join(output_dir, f"{prefix}_clean.png")
        plt.savefig(clean_path, dpi=300, bbox_inches="tight")
        plt.close()

        return {
            "annotated_plot": annotated_path,
            "clean_plot": clean_path,
        }


def load_capture_frames_from_json(json_path):
    with open(json_path, "r") as f:
        data = json.load(f)

    target_objects = data.get("objects_deduped", data.get("objects", []))
    
    capture_lookup = {}
    robot_positions = []

    captures = data.get("captures", [])
    if captures:
        for cap in captures:
            capture_id = cap["capture_id"]
            x = cap["position"]["x"]
            y = cap["position"]["y"]
            yaw_deg = cap["rotation"]["z"]
            yaw_rad = math.radians(yaw_deg)

            capture_lookup[capture_id] = {
                "pose": (x, y, yaw_rad),
                "image_path": cap.get("image_path", f"capture_{capture_id:04d}.png")
            }

            robot_positions.append({
                "capture_id": int(capture_id),
                "x": float(x),
                "y": float(y),
                "yaw_rad": float(yaw_rad),
                "yaw_deg": float(yaw_deg),
            })
    else:
        unique_captures = sorted(list(set(obj["capture_id"] for obj in target_objects)))
        for cap_id in unique_captures:
            capture_lookup[cap_id] = {
                "pose": (0.0, 0.0, 0.0), 
                "image_path": f"capture_{cap_id:04d}_aerial_cam.png"
            }
            robot_positions.append({
                "capture_id": int(cap_id),
                "x": 0.0,
                "y": 0.0,
                "yaw_rad": 0.0,
                "yaw_deg": 0.0,
            })

    objects_by_capture = {}
    for obj in target_objects:
        capture_id = obj["capture_id"]
        wx = obj["world_position"]["x"]
        wy = obj["world_position"]["y"]
        label = obj["label"]
        score = float(obj["score"])

        objects_by_capture.setdefault(capture_id, []).append((wx, wy, label, score))

    frame_data = {}
    for capture_id in sorted(capture_lookup.keys()):
        frame_name = f"capture_{capture_id:04d}_map"
        frame_data[frame_name] = {
            "capture_id": int(capture_id),
            "pose": capture_lookup[capture_id]["pose"],
            "detections": objects_by_capture.get(capture_id, [])
        }

    robot_positions = sorted(robot_positions, key=lambda p: p["capture_id"])
    return frame_data, robot_positions


def euclidean_distance(x1, y1, x2, y2):
    return float(math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2))


def build_vlm_summary_text(objects, latest_robot_pose, class_histogram):
    if not latest_robot_pose:
        robot_str = "Robot pose unavailable."
    else:
        robot_str = (
            f"Robot is currently at x={latest_robot_pose['x']:.2f}, "
            f"y={latest_robot_pose['y']:.2f}, "
            f"yaw={latest_robot_pose['yaw_rad']:.2f} rad."
        )

    class_parts = []
    for label, count in sorted(class_histogram.items(), key=lambda kv: (-kv[1], kv[0])):
        class_parts.append(f"{count} {label}")

    class_str = ", ".join(class_parts) if class_parts else "no objects detected"

    top_objects = objects[:8]
    obj_parts = []
    for obj in top_objects:
        dist_str = "unknown" if obj["distance_to_robot"] is None else f"{obj['distance_to_robot']:.2f}m"
        obj_parts.append(
            f"{obj['label']} at ({obj['x']:.2f}, {obj['y']:.2f}) "
            f"conf={obj['confidence']:.2f} dist={dist_str}"
        )

    obj_str = "; ".join(obj_parts) if obj_parts else "No active semantic objects."

    return (
        f"{robot_str} "
        f"Map contains {len(objects)} active semantic cells/objects. "
        f"Class distribution: {class_str}. "
        f"Most relevant nearby/high-confidence objects: {obj_str}."
    )


def build_timestep_packet(
    semantic_map,
    id_to_name_map,
    robot_positions_so_far,
    current_capture_id,
    step_idx,
    conf_threshold=0.05,
    classes_to_merge=None,
    merge_radius=4.0
):
    # Pass merging parameters down to get_discovered_objects
    objects = semantic_map.get_discovered_objects(
        id_to_name_map, 
        conf_threshold=conf_threshold,
        classes_to_merge=classes_to_merge,
        merge_radius=merge_radius
    )
    active_cells = semantic_map.export_active_cells(id_to_name_map, conf_threshold=conf_threshold)
    bounds = semantic_map.get_map_bounds()
    latest_robot_pose = robot_positions_so_far[-1] if robot_positions_so_far else None

    class_histogram = {}
    for obj in objects:
        class_histogram[obj["label"]] = class_histogram.get(obj["label"], 0) + 1

    if latest_robot_pose is not None:
        for obj in objects:
            obj["distance_to_robot"] = euclidean_distance(
                obj["x"], obj["y"],
                latest_robot_pose["x"], latest_robot_pose["y"]
            )
    else:
        for obj in objects:
            obj["distance_to_robot"] = None

    objects = sorted(
        objects,
        key=lambda o: (
            -(o["confidence"]),
            float("inf") if o["distance_to_robot"] is None else o["distance_to_robot"]
        )
    )

    summary_text = build_vlm_summary_text(objects, latest_robot_pose, class_histogram)

    return {
        "schema_version": "1.0",
        "map_type": "semantic_occupancy_grid_2d_timestep",
        "step_index": int(step_idx),
        "capture_id": int(current_capture_id),
        "map_metadata": {
            "resolution_m_per_cell": semantic_map.resolution,
            "bounds": bounds,
            "num_active_cells": len(active_cells),
            "num_objects": len(objects),
            "confidence_threshold_used": conf_threshold,
        },
        "robot": {
            "trajectory_so_far": robot_positions_so_far,
            "current_pose": latest_robot_pose,
        },
        "scene_statistics": {
            "class_histogram": class_histogram,
        },
        "objects": objects,
        "active_cells": active_cells,
        "summary_text": summary_text,
    }


def save_timestep_artifacts(
    semantic_map,
    id_to_name_map,
    robot_positions_so_far,
    current_capture_id,
    step_idx,
    output_dir,
    conf_threshold=0.05,
    color_map=None,
    classes_to_merge=None,
    merge_radius=4.0
):
    os.makedirs(output_dir, exist_ok=True)

    packet = build_timestep_packet(
        semantic_map=semantic_map,
        id_to_name_map=id_to_name_map,
        robot_positions_so_far=robot_positions_so_far,
        current_capture_id=current_capture_id,
        step_idx=step_idx,
        conf_threshold=conf_threshold,
        classes_to_merge=classes_to_merge,
        merge_radius=merge_radius
    )

    prefix = f"step_{step_idx:04d}_capture_{current_capture_id:04d}"
    json_path = os.path.join(output_dir, f"{prefix}.json")
    with open(json_path, "w") as f:
        json.dump(packet, f, indent=2)

    plot_paths = semantic_map.save_plots_for_timestep(
        id_to_name_map=id_to_name_map,
        robot_positions_so_far=robot_positions_so_far,
        output_dir=output_dir,
        step_idx=step_idx,
        capture_id=current_capture_id,
        conf_threshold=conf_threshold,
        color_map=color_map,
        classes_to_merge=classes_to_merge,
        merge_radius=merge_radius
    )

    return {
        "json_path": json_path,
        "annotated_plot": plot_paths["annotated_plot"],
        "clean_plot": plot_paths["clean_plot"],
        "summary_text": packet["summary_text"],
    }


def save_final_manifest(output_dir, manifest):
    manifest_path = os.path.join(output_dir, "sequence_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest_path


if __name__ == "__main__":
    json_path = "/Users/addisonzucek/Desktop/New Folder With Items/Purdue/Year 3/Spring/SOG/hcra/rover_map/combined_spatial_map.json"
    output_dir = "UGV_test1"

    semantic_map = SemanticOccupancyGrid2D(resolution=0.5, initial_size=20)

    CLASS_MAP = {
        "unknown": 0,
        "church": 1,
        "tree": 2,
        "person": 3,
        "structure": 4,
    }
    ID_TO_NAME = {v: k for k, v in CLASS_MAP.items()}

    CLASS_COLORS = {
        "unknown": "gray",
        "church": "red",
        "tree": "green",
        "person": "blue",
        "structure": "orange",
    }
    
    # DEFINE MERGING PARAMETERS HERE
    CLASSES_TO_MERGE = ["church"]
    MERGE_RADIUS = 4.0

    frames, robot_positions = load_capture_frames_from_json(json_path)

    manifest = {
        "schema_version": "1.0",
        "sequence_type": "semantic_occupancy_grid_timesteps",
        "source_json": json_path,
        "output_dir": output_dir,
        "steps": []
    }

    robot_positions_so_far = []

    for step_idx, (frame_name, frame_info) in enumerate(frames.items(), start=1):
        capture_id = frame_info["capture_id"]
        pose = frame_info["pose"]
        detections = frame_info["detections"]

        print(f"\n--- FRAME {capture_id + 1}: {frame_name} ---")
        print(f"Robot pose (x, y, yaw_rad): {pose}")
        print(f"Num detections: {len(detections)}")

        semantic_map.update_map_global(detections, CLASS_MAP)

        current_robot_pose = next(p for p in robot_positions if p["capture_id"] == capture_id)
        robot_positions_so_far.append(current_robot_pose)

        outputs = save_timestep_artifacts(
            semantic_map=semantic_map,
            id_to_name_map=ID_TO_NAME,
            robot_positions_so_far=robot_positions_so_far,
            current_capture_id=capture_id,
            step_idx=step_idx,
            output_dir=output_dir,
            conf_threshold=0.05,
            color_map=CLASS_COLORS,
            classes_to_merge=CLASSES_TO_MERGE,
            merge_radius=MERGE_RADIUS
        )

        manifest["steps"].append({
            "step_index": step_idx,
            "capture_id": capture_id,
            "frame_name": frame_name,
            "json_path": outputs["json_path"],
            "annotated_plot": outputs["annotated_plot"],
            "clean_plot": outputs["clean_plot"],
            "summary_text": outputs["summary_text"],
        })

        print(f"Saved JSON: {outputs['json_path']}")
        print(f"Saved annotated PNG: {outputs['annotated_plot']}")
        print(f"Saved clean PNG: {outputs['clean_plot']}")

    print("\n--- FINAL DISCOVERED OBJECTS ---")
    semantic_map.print_discovered_objects(
        ID_TO_NAME, 
        classes_to_merge=CLASSES_TO_MERGE, 
        merge_radius=MERGE_RADIUS
    )

    manifest_path = save_final_manifest(output_dir, manifest)
    print(f"\nSaved sequence manifest: {manifest_path}")