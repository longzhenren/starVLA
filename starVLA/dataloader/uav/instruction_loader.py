# Copyright 2026 UAV-VLA Embodied AI Laboratory
# InstructionLoader: Load and manage instructions for UAV trajectories

"""
InstructionLoader: Handles instruction loading from JSON files.

Supports two instruction types:
1. instruction: Raw natural language instruction
2. instruction_unified: Unified template-based instruction

The instruction source is determined by the instr_type configuration.
"""

import json
import os
from pathlib import Path
from typing import Dict, Optional, Literal
from functools import lru_cache


# Default instruction templates for UAV tasks
DEFAULT_TEMPLATES = {
    "navigation": "Navigate the UAV from the current position to the target waypoint.",
    "tracking": "Track the moving target while maintaining safe altitude.",
    "surveillance": "Perform aerial surveillance of the designated area.",
    "landing": "Execute precision landing at the designated landing zone.",
    "takeoff": "Perform vertical takeoff and reach the specified altitude.",
    "hover": "Maintain stable hover at the current position.",
    "waypoint_follow": "Follow the predefined waypoint sequence.",
}


class InstructionLoader:
    """
    Loads and manages instructions for UAV trajectories.

    Instructions are loaded from JSON files that share the same name as the trajectory.
    Falls back to generated instructions if JSON file is not found or lacks the required field.
    """

    def __init__(
        self,
        data_root: str,
        instr_type: Literal["raw", "unified"] = "unified",
        default_instruction: Optional[str] = None,
        enable_augmentation: bool = False
    ):
        """
        Initialize InstructionLoader.

        Args:
            data_root: Root directory containing trajectory data
            instr_type: Type of instruction to use ('raw' or 'unified')
            default_instruction: Default instruction if loading fails
            enable_augmentation: Whether to enable instruction augmentation
        """
        self.data_root = Path(data_root)
        self.instr_type = instr_type
        self.enable_augmentation = enable_augmentation

        # Default instruction for fallback
        self.default_instruction = default_instruction or self._get_default_instruction()

        # Cache for loaded instructions
        self._instruction_cache: Dict[str, Dict] = {}

    def _get_default_instruction(self) -> str:
        """Get default instruction based on common UAV tasks."""
        return "Navigate the UAV along the planned trajectory while avoiding obstacles."

    @lru_cache(maxsize=1000)
    def _load_json(self, json_path: str) -> Optional[Dict]:
        """
        Load JSON file with caching.

        Args:
            json_path: Path to JSON file

        Returns:
            Parsed JSON dictionary or None if loading fails
        """
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            return None

    def get_instruction(self, traj_id: str) -> str:
        """
        Get instruction for a trajectory.

        Looks for instruction in the trajectory's JSON file.
        Falls back to default instruction if not found.

        Args:
            traj_id: Trajectory identifier (e.g., "2025-03-14_14-46-22_log")

        Returns:
            Instruction string
        """
        # Try to load from JSON file
        json_data = self._load_trajectory_json(traj_id)

        if json_data is not None:
            # Select instruction field based on instr_type
            if self.instr_type == "unified":
                instruction = json_data.get("instruction_unified")
                if instruction is None:
                    # Fall back to raw instruction
                    instruction = json_data.get("instruction")
            else:  # raw
                instruction = json_data.get("instruction")

            if instruction is not None:
                return instruction

        # Generate instruction from metadata if JSON instruction not found
        return self._generate_instruction(traj_id)

    def _load_trajectory_json(self, traj_id: str) -> Optional[Dict]:
        """
        Load trajectory JSON file.

        Searches for JSON file in the trajectory directory.

        Args:
            traj_id: Trajectory identifier

        Returns:
            Parsed JSON dictionary or None
        """
        # Check cache first
        if traj_id in self._instruction_cache:
            return self._instruction_cache[traj_id]

        # Try different JSON file locations
        possible_paths = [
            self.data_root / traj_id / f"{traj_id}.json",
            self.data_root / traj_id / "instruction.json",
            self.data_root / traj_id / "metadata.json",
        ]

        for json_path in possible_paths:
            json_data = self._load_json(str(json_path))
            if json_data is not None:
                self._instruction_cache[traj_id] = json_data
                return json_data

        return None

    def _generate_instruction(self, traj_id: str) -> str:
        """
        Generate instruction from trajectory metadata.

        Args:
            traj_id: Trajectory identifier

        Returns:
            Generated instruction string
        """
        # Try to load metadata
        metadata_path = self.data_root / traj_id / "metadata.json"
        metadata = self._load_json(str(metadata_path))

        if metadata is not None:
            # Generate instruction based on metadata
            traj_name = metadata.get("traj_name", traj_id)
            duration = metadata.get("trajectory_duration", 0)

            if self.instr_type == "unified":
                # Template-based unified instruction
                instruction = (
                    f"Execute the planned UAV trajectory '{traj_name}' "
                    f"with duration {duration:.1f} seconds. "
                    f"Maintain stable flight and follow the waypoint sequence."
                )
            else:
                # More natural raw instruction
                instruction = (
                    f"Fly the UAV along trajectory {traj_name}. "
                    f"The flight should take about {duration:.1f} seconds."
                )

            return instruction

        # Ultimate fallback
        return self.default_instruction

    def get_instruction_with_metadata(self, traj_id: str) -> Dict:
        """
        Get instruction along with metadata.

        Args:
            traj_id: Trajectory identifier

        Returns:
            Dictionary with instruction and metadata
        """
        instruction = self.get_instruction(traj_id)
        json_data = self._load_trajectory_json(traj_id)

        return {
            "instruction": instruction,
            "instr_type": self.instr_type,
            "source": "json" if json_data and "instruction" in json_data else "generated",
            "traj_id": traj_id,
        }

    def add_instruction_to_json(
        self,
        traj_id: str,
        instruction: str,
        instruction_unified: Optional[str] = None
    ):
        """
        Add instruction to trajectory JSON file.

        Args:
            traj_id: Trajectory identifier
            instruction: Raw instruction text
            instruction_unified: Unified template instruction (optional)
        """
        json_path = self.data_root / traj_id / f"{traj_id}.json"

        # Load existing data or create new
        if json_path.exists():
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        else:
            data = {"id": traj_id}

        # Add instructions
        data["instruction"] = instruction
        if instruction_unified:
            data["instruction_unified"] = instruction_unified

        # Save
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        # Clear cache
        self._load_json.cache_clear()
        if traj_id in self._instruction_cache:
            del self._instruction_cache[traj_id]

    def batch_generate_instructions(
        self,
        traj_ids: Optional[list] = None,
        overwrite: bool = False
    ) -> Dict[str, str]:
        """
        Generate instructions for multiple trajectories.

        Args:
            traj_ids: List of trajectory IDs (if None, process all in data_root)
            overwrite: Whether to overwrite existing instructions

        Returns:
            Dictionary mapping traj_id to generated instruction
        """
        if traj_ids is None:
            # Find all trajectory directories
            traj_ids = [
                d.name for d in self.data_root.iterdir()
                if d.is_dir() and (d / "data.csv").exists()
            ]

        results = {}
        for traj_id in traj_ids:
            # Check if instruction already exists
            json_data = self._load_trajectory_json(traj_id)
            if json_data and "instruction" in json_data and not overwrite:
                results[traj_id] = json_data["instruction"]
                continue

            # Generate and save instruction
            instruction = self._generate_instruction(traj_id)
            unified = self._generate_unified_instruction(traj_id)

            self.add_instruction_to_json(traj_id, instruction, unified)
            results[traj_id] = instruction

        return results

    def _generate_unified_instruction(self, traj_id: str) -> str:
        """
        Generate unified template instruction.

        Args:
            traj_id: Trajectory identifier

        Returns:
            Unified instruction string
        """
        metadata_path = self.data_root / traj_id / "metadata.json"
        metadata = self._load_json(str(metadata_path))

        if metadata:
            duration = metadata.get("trajectory_duration", 10.0)
            start_pos = metadata.get("isaac_start_pos", [0, 0, 0])

            return (
                f"[TASK: trajectory_following] "
                f"[DURATION: {duration:.1f}s] "
                f"[START: ({start_pos[0]:.2f}, {start_pos[1]:.2f}, {start_pos[2]:.2f})] "
                f"Execute planned waypoint sequence maintaining stable flight."
            )

        return f"[TASK: trajectory_following] Execute planned trajectory {traj_id}."

    def __repr__(self) -> str:
        return (f"InstructionLoader(data_root={self.data_root}, "
                f"instr_type={self.instr_type})")
