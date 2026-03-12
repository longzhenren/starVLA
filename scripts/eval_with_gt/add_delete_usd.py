#!/usr/bin/env python
"""
| File: add_delete_usd.py
| Description: Simplified script to open environment, spawn objects, and delete objects.
"""

from isaacsim import SimulationApp

# Initialize the simulation app
simulation_app = SimulationApp({"headless": False})

import carb
import omni.timeline
from omni.isaac.core import World
from omni.isaac.core.utils.prims import define_prim, delete_prim, get_current_stage
from pxr import UsdGeom, Gf
import glob
import os

class SimpleEnv:
    def __init__(self):
        # Timeline interface
        self.timeline = omni.timeline.get_timeline_interface()

        # Initialize World
        self.world = World()
        self.world.scene.add_default_ground_plane()

        # Assets configuration
        asset_root = "/home/colab/IsaacLab/examples/new_asset"
        categories = ["car", "dog", "man"]
        
        self.loaded_assets = []
        x_offset = 0.0

        for category in categories:
            # Find matching files
            search_pattern = os.path.join(asset_root, f"{category}*.usd")
            available_files = sorted(glob.glob(search_pattern))

            if not available_files:
                carb.log_warn(f"No assets found for category: {category} in {asset_root}")
                continue

            # Load up to 10 assets per category
            num_to_load = min(10, len(available_files))
            for i in range(num_to_load):
                usd_path = available_files[i]
                prim_path = f"/World/{category}_{i+1}"
                position = (x_offset, 0.0, 0.0)

                print(f"Loading asset: {usd_path} at position {position}")
                self.add_usd_stage(usd_path, prim_path, position)
                self.loaded_assets.append(prim_path)

                x_offset += 1.0

        # Register timeline callback to handle stop
        self.world.add_timeline_callback("timeline_callback", self.timeline_callback)
        
        self.world.reset()
        self.stop_sim = False

    def add_usd_stage(self, usd_url: str, prim_path: str, position: tuple):
        """Add a USD stage at a specific position."""
        if not os.path.isfile(usd_url) and not usd_url.startswith(("http", "omniverse")):
            carb.log_error(f"USD file not found: {usd_url}")
            return

        define_prim(prim_path, "Xform")
        stage = get_current_stage()
        prim = stage.GetPrimAtPath(prim_path)
        prim.GetReferences().AddReference(usd_url)

        xform = UsdGeom.Xformable(prim)
        xform.ClearXformOpOrder()
        xform.AddTranslateOp().Set(Gf.Vec3f(*position))
        xform.AddScaleOp().Set(Gf.Vec3f(1.0, 1.0, 1.0))

    def delete_usd_stage(self, prim_path: str):
        """Delete a USD asset by its prim path."""
        delete_prim(prim_path)
        print(f"Deleted asset: {prim_path}")

    def timeline_callback(self, timeline_event):
        """Callback to stop the simulation loop when the timeline stops."""
        if self.world.is_stopped():
            self.stop_sim = True

    def run(self):
        """Run the simulation loop."""
        self.timeline.play()
        while simulation_app.is_running() and not self.stop_sim:
            self.world.step(render=True)
            
        self.timeline.stop()
        simulation_app.close()

def main():
    app = SimpleEnv()
    app.run()

if __name__ == "__main__":
    main()
