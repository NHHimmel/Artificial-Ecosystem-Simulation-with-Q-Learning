# Artificial Ecosystem Simulation

An interactive 3D simulation where wolves hunt deer and deer search for food while avoiding wolves. Each species shares a Q-learning table, so every animal learns from the outcomes of its group's actions.

## Run the simulation

The repository includes PyOpenGL and the Windows FreeGLUT libraries. With Python and NumPy installed, run this command from the repository root.

```powershell
python main.py
```

If you use `uv`, run `uv run --locked python main.py` to use the project's pinned dependencies.

## Explore the ecosystem

Left-click an animal to inspect its health, energy, speed, vision range, and current behavior. Press `F` to follow it. The dashboard tracks population changes, hunting success, and learning progress.

- **Movement** — Animals turn gradually near fences and steer around the pond.
- **Energy and health** — Walking and sprinting both cost 0.42 energy per unit traveled. Once energy runs out, each additional unit costs 10 health. Eating restores both. Reproduction costs 42 energy.
- **Hunting success** — The dashboard divides captures by completed hunts. A chase ends in a miss if the wolf loses sight of all deer for one simulation second or starves. The display shows `--` until the first hunt ends.

You can adjust population limits, movement speeds, vision ranges, and learning settings in [config.py](config.py).

## Controls

| Input | Action |
| --- | --- |
| `Space` | Pause or resume |
| `+` / `-` | Adjust simulation speed from 0.5× to 6× |
| Left-click | Inspect an animal or click empty ground to clear the selection |
| `F` | Toggle camera tracking |
| `W` `A` `S` `D` | Pan the camera |
| `Q` / `E` or left / right arrows | Orbit the camera |
| Up / down arrows | Tilt the camera |
| Mouse wheel or `[` / `]` | Zoom in or out |
| `1` food, `2` deer, `3` wolf | Choose what to add, then right-click on open ground |
| `V` | Toggle vision cones |
| `T` | Toggle movement trails |
| `H` | Toggle energy bars |
| `L` | Toggle the day and night cycle |
| `R` | Reset the world and keep what both species learned |
| `K` | Reset the world and clear both species' learning tables |
| `Esc` | Quit |

## Graphics

The simulation builds its 3D models in Python and uses NumPy for lighting and depth sorting. Vision cones use RGB colors and quadrilaterals. The renderer also uses `GL_TRIANGLES` for models, water, and shadows, and the dashboard uses `GLUT_BITMAP_HELVETICA_12` for small text. These two constants are absent from the course template.
