# Artificial Ecosystem Simulation (3D OpenGL + Wavefront `.obj` Meshes + Q-Learning)

An interactive 3D Computer Graphics simulation of a self-sustaining predator-prey ecosystem powered by **PyOpenGL**, custom **Wavefront `.obj`/`.mtl` 3D meshes**, hierarchical articulated animations, and **Reinforcement Learning (Q-Learning)**.

## Features

- **Realistic Wavefront `.obj` + `.mtl` Mesh Rendering** (`assets/models/`, `obj_loader.py`):
  - Multi-part articulated **Predators (Wolves)** (`predator_body.obj`, `predator_head.obj`, `predator_leg.obj`, `predator_tail.obj`)
  - Multi-part articulated **Prey (Deer)** with antlers & fawn spots (`prey_body.obj`, `prey_head.obj`, `prey_leg.obj`, `prey_tail.obj`)
  - Natural environment meshes: **Pine Trees**, **Oak Trees**, **Mossy Boulders**, **Berry Bushes**, **Swaying Grass Tufts**, and **Wooden Fence Posts**
  - OpenGL Display List compilation for smooth 60 FPS rendering
- **Procedural Skeletal & Environmental Animations**:
  - Diagonal trot vs. bounding gallop gait when sprinting
  - Turn banking, head target-tracking, deer grazing dip, wolf capture lunge, and expressive tail motion
  - Breeze sway on trees, grass, and bushes; animated pond ripples; footstep dust, grazing sparkles, birth & capture particles; and optional day/sunset/night lighting cycle
- **Reinforcement Learning (Q-Learning) with Live Observability**:
  - Shared species Q-tables for Predators and Prey with decaying exploration (`epsilon`) and shaped feedback
  - Live **RL Q-Learning Monitor**, **Avg Reward Trend**, **Population History Graph**, and **Agent Inspector**

## How to Run

From the project folder (`e:\Artificial Ecosystem Simulation`):

```powershell
.\.venv\Scripts\python.exe main.py
```

*(Or, if using `uv`: `uv run python main.py`)*

If you ever want to regenerate the `.obj`/`.mtl` meshes in `assets/models/`:

```powershell
.\.venv\Scripts\python.exe generate_meshes.py
```

## Controls

| Input | Action |
|---|---|
| `Space` | Pause / Resume simulation |
| `+` / `-` | Increase / decrease simulation speed (`0.5x` – `6.0x`) |
| `Left-Click` | Select & inspect any Wolf or Deer |
| `Left-Drag` | Pan camera |
| `Q` / `E` or `Left` / `Right` | Orbit camera horizontally |
| `W` / `S` or `Up` / `Down` | Tilt camera pitch (low ground-level to top-down) |
| `Scroll` or `[` / `]` | Zoom in / out |
| `F` | Toggle **Follow Camera** on selected animal |
| `1` / `2` / `3` + `Right-Click` | Spawn Food / Prey / Predator on the ground |
| `V` | Toggle Vision Cones |
| `T` | Toggle Movement Trails |
| `H` | Toggle 3D Energy Bars |
| `L` | Toggle Day/Sunset/Night Lighting Cycle |
| `R` | Reset world (keeps learned RL Q-tables) |
| `K` | Reset RL brains + world (start untrained from scratch) |
| `Esc` | Quit |
