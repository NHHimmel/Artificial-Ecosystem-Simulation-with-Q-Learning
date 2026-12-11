# Artificial Ecosystem Simulation (3D OpenGL Procedural Meshes + Q-Learning)

An interactive 3D Computer Graphics simulation of a self-sustaining predator-prey ecosystem built strictly on top of the `3D_OpenGL_Intro.py` PyOpenGL template — combining **pure-Python procedural 3D triangle meshes**, software directional + specular lighting, Painter's depth sorting, articulated animations, and **Reinforcement Learning (Q-Learning)**.

## Features

- **100% Template-Compliant OpenGL Rendering** (strictly uses functions from `3D_OpenGL_Intro.py` + `GL_TRIANGLES` for procedural meshes; zero external `.obj` downloads or disallowed GL extensions):
  - **Procedural 3D Triangle Meshes** (`mesh_geometry.py`): articulated **Predators (Wolves)** and **Prey (Deer)** (body, head, ears/antlers, 4 legs, tail), plus **Pine Trees**, **Oak Trees**, **Mossy Boulders**, **Berry Bushes**, and **Swaying Grass Tufts**.
  - **Software Lighting & Painter's Algorithm** (`renderer.py`): real-time Lambertian sun + sky-hemisphere fill + specular shading, backface culling, depth-sorted rendering, sky gradient backdrop, animated rippling pond, and ground contact shadows.
- **Articulated & Environmental Animations** (`physics.py`, `renderer.py`):
  - Diagonal trot vs. bounding gallop gait when sprinting, turn banking, head target-tracking, deer grazing dip, wolf capture lunge, tail motion, wind sway, particles, and optional day/sunset/night cycle (`[L]`).
- **Reinforcement Learning (Q-Learning) with Live Monitor** (`rl_brain.py`, `perception_and_ui.py`):
  - Shared species Q-tables for Predators and Prey with decaying exploration (`epsilon`) and shaped feedback.
  - Live **RL Q-Learning Monitor**, **RL Reward Trend**, **Population History Graph**, and **Selected Agent Inspector**.

## How to Run

From `e:\Artificial Ecosystem Simulation`:

```powershell
.\.venv\Scripts\python.exe main.py
```

*(Or `uv run python main.py`.)*

## Controls

| Input | Action |
|---|---|
| `Space` | Pause / Resume simulation (debounced against key-repeat) |
| `+` / `-` | Increase / decrease simulation speed (`0.5x` – `6.0x`) |
| `Left-Click` | Select & inspect any Wolf or Deer |
| `W` / `A` / `S` / `D` | Pan camera across the meadow |
| `Left` / `Right` or `Q` / `E` | Orbit camera horizontally |
| `Up` / `Down` | Tilt camera pitch (low ground-level to top-down) |
| `Scroll` or `[` / `]` | Zoom in / out |
| `F` | Toggle **Follow Camera** on selected animal |
| `1` / `2` / `3` + `Right-Click` | Spawn Food / Prey / Predator on the ground |
| `V` | Toggle Vision Cone Wedges |
| `T` | Toggle Movement Trails |
| `H` | Toggle 3D Energy Bars |
| `L` | Toggle Day/Sunset/Night Lighting Cycle |
| `R` | Reset world (keeps learned RL Q-tables) |
| `K` | Reset RL brains + world (start untrained from scratch) |
| `Esc` | Quit |
