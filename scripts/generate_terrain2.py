#!/usr/bin/env python

import random
import os

grid_length_pos = 100
grid_length_neg = 4
grid_width = 8
box_half_size = 0.1
min_box_height = 0.01
max_box_height = 0.04

grid_elements = ""
offset_y = (grid_width - 1) * box_half_size

for i in range(-grid_length_neg, grid_length_pos):
    for j in range(grid_width):
        is_light = (i + j) % 2 == 0
        material = "mat_light" if is_light else "mat_dark"
        
        hz = round(random.uniform(min_box_height, max_box_height), 3)
        
        pos_x = round(i * (box_half_size * 2) + box_half_size, 3)
        pos_y = round(j * (box_half_size * 2) - offset_y, 3)
        
        grid_elements += f'      <geom type="box" size="{box_half_size} {box_half_size} {hz}" pos="{pos_x} {pos_y} {hz}" material="{material}" contype="1" conaffinity="1" friction="0.001"/>\n'

xml_content = f"""<mujoco model="generated_scene">
  <compiler texturedir="assets/textures"/>

  <include file="hexapod.xml"/>
  
  <asset>
    <material name="mat_light" rgba=".9 .9 .9 1" reflectance=".2"/>
    <material name="mat_dark" rgba=".7 .7 .7 1" reflectance=".2"/>
  </asset>
  
  <worldbody>
    <!-- Directional light with disabled shadows to prevent acne artifacts -->
    <light pos="5 5 5" dir="-1 -1 -1" directional="true" diffuse="0.8 0.8 0.8" specular="0.2 0.2 0.2" castshadow="false"/>
{grid_elements}
  </worldbody>
</mujoco>
"""

output_path = "mujoco/scene-outrun_rough2.xml"

os.makedirs(os.path.dirname(output_path), exist_ok=True)

with open(output_path, "w") as f:
    f.write(xml_content)