# 3D Sphere Simulator

A pure-Python interactive 3D sphere demo built with **tkinter + numpy** (no OpenGL needed).

## Run

```bash
python sphere_sim.py
```

Requirements: Python 3 with `tkinter` (standard) and `numpy`.

## Controls

| Input            | Action                                      |
|------------------|---------------------------------------------|
| Gravity slider   | Adjust gravity live (0.1 – 30.0 m/s²)       |
| Left-drag sphere | Grab and drag it; release while moving to **throw** it |
| Right-drag       | Rotate the camera around the scene          |
| Mouse wheel (or `+` / `-`) | Zoom in / out                       |
| `R`              | Reset the scene                             |
| `Space`          | Pause / resume physics                      |
| `Esc`            | Quit                                        |

## Physics

- Gravity: **adjustable via the slider (0.1 – 30.0 m/s²)**, default 7.0 m/s², downward (`GRAVITY` constant sets the initial value)
- Floor collision with bounce damping (0.65), floor friction, and rolling friction
- Mild air drag; thrown velocity is estimated from recent mouse motion (~0.2 s window)
- The sphere visually spins proportionally to its ground speed

## How it works

- The sphere is a lat/long triangle mesh (numpy), rotated by an accumulated
  rotation matrix, projected with a simple perspective camera, and drawn with
  the painter's algorithm (z-sorted polygons) plus directional shading on the
  tkinter Canvas.
- Camera control is a turntable (yaw/pitch/distance) with full basis vectors.
- Dragging maps screen pixels back onto a plane through the sphere parallel to
  the screen, giving exact 1:1 dragging at any zoom level.
