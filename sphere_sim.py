"""
3D Sphere Simulator (pure Python + tkinter + numpy — no OpenGL required).

Features
--------
- A shaded 3D sphere rendered with z-sorted polygons.
- DRAG the sphere with the left mouse button (fling it to throw it).
- ROTATE with the right mouse button (free-spin turntable control).
- ZOOM with the mouse wheel (or +/- keys).
- GRAVITY adjustable via a slider (0.1 - 30.0 m/s^2), bouncing floor with
  damping and rolling friction.
- Press R to reset the scene, SPACE to pause, ESC to quit.

Controls
--------
  Left-drag  : grab & drag the sphere (release while moving to throw it)
  Right-drag : rotate the scene
  Wheel / +,-: zoom in / out
  R          : reset      SPACE: pause      ESC: quit
"""

import math
import time
import tkinter as tk

import numpy as np

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
GRAVITY = 7.0                 # default meters / second^2 (downward = -Y)
GRAVITY_MIN, GRAVITY_MAX = 0.1, 30.0   # slider range for gravity
SPHERE_RADIUS = 0.5           # meters
FLOOR_Y = -3.0                # floor height in meters
CAM_DIST = 9.0                # camera distance (meters, adjusted by zoom)
MIN_CAM, MAX_CAM = 2.5, 30.0

BOUNCE_DAMPING = 0.65         # vertical energy kept on bounce
FLOOR_FRICTION = 0.85         # horizontal speed kept per bounce
ROLL_FRICTION = 0.6           # horizontal decel factor per second while rolling
SLEEP_SPEED = 0.02            # below this the sphere is considered at rest
AIR_DRAG = 0.02               # mild air resistance per second

BG_COLOR = "#101418"
FLOOR_COLOR = (38, 48, 62)
SPHERE_COLOR = (70, 140, 230)

# ----------------------------------------------------------------------------
# Small math helpers
# ----------------------------------------------------------------------------
def normalize(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v

def hex_color(rgb):
    """tkinter Canvas needs color strings, not tuples."""
    return "#%02x%02x%02x" % tuple(max(0, min(255, int(c))) for c in rgb)

def rotation_matrix(axis, angle):
    """Rotation matrix around unit vector `axis` by `angle` radians (Rodrigues)."""
    axis = normalize(axis)
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    C = 1 - c
    return np.array([
        [c + x * x * C,     x * y * C - z * s, x * z * C + y * s],
        [x * y * C + z * s, c + y * y * C,     y * z * C - x * s],
        [x * z * C - y * s, y * z * C + x * s, c + z * z * C],
    ])

# ----------------------------------------------------------------------------
# Sphere mesh (latitude/longitude grid), generated once in object space
# ----------------------------------------------------------------------------
def make_sphere_mesh(lat_segments=18, lon_segments=28):
    verts, faces = [], []
    for i in range(lat_segments + 1):
        theta = math.pi * i / lat_segments          # 0..pi polar
        for j in range(lon_segments):
            phi = 2 * math.pi * j / lon_segments
            verts.append((math.sin(theta) * math.cos(phi),
                          math.cos(theta),
                          math.sin(theta) * math.sin(phi)))
    for i in range(lat_segments):
        for j in range(lon_segments):
            a = i * lon_segments + j
            b = i * lon_segments + (j + 1) % lon_segments
            c = (i + 1) * lon_segments + (j + 1) % lon_segments
            d = (i + 1) * lon_segments + j
            faces.append((a, b, c, d))
    # triangulate grid quads for cleaner shading
    tris = []
    for f in faces:
        a, b, c, d = f
        tris.append((a, b, c))
        tris.append((a, c, d))
    return np.array(verts), tris

VERTS, TRIS = make_sphere_mesh()
LIGHT_DIR = normalize(np.array([0.5, 0.8, 0.7]))

# ----------------------------------------------------------------------------
# Main application
# ----------------------------------------------------------------------------
class SphereSim:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.gravity = GRAVITY                # meters / second^2 (live-adjustable)
        root.title(f"3D Sphere — drag / throw / rotate / zoom  (g = {GRAVITY:.1f} m/s²)")
        root.configure(bg=BG_COLOR)

        self.canvas = tk.Canvas(root, width=1000, height=650,
                                bg=BG_COLOR, highlightthickness=0)
        self.canvas.pack()

        # Gravity adjustment slider (0.1 - 30.0 m/s^2)
        slider_frame = tk.Frame(root, bg=BG_COLOR)
        slider_frame.pack(fill="x", padx=10, pady=4)
        self.gravity_label = tk.Label(slider_frame, bg=BG_COLOR,
                                      text=self._gravity_label_text(),
                                      fg="#9fb3cc", font=("Consolas", 11))
        self.gravity_label.pack(side="left", padx=(0, 8))
        self.gravity_slider = tk.Scale(slider_frame,
                                       from_=GRAVITY_MIN, to=GRAVITY_MAX,
                                       resolution=0.1,
                                       orient="horizontal",
                                       showvalue=False,
                                       length=400,
                                       sliderrelief="groove",
                                       bg=BG_COLOR, fg="#9fb3cc",
                                       troughcolor="#1c2530",
                                       highlightthickness=0,
                                       command=self._on_gravity_slider)
        self.gravity_slider.set(self.gravity)
        self.gravity_slider.pack(side="left")
        reset_btn = tk.Button(slider_frame, text="Reset", command=self._reset,
                              bg="#1c2530", fg="#9fb3cc", relief="groove",
                              highlightthickness=0, padx=10)
        reset_btn.pack(side="left", padx=(12, 0))

        # Sphere physics state
        self.pos = np.array([0.0, 1.5, 0.0])   # meters
        self.vel = np.zeros(3)
        self.spin_axis = np.array([0.0, 1.0, 0.0])
        self.spin_rate = 0.0                    # rad/s
        self.paused = False

        # Camera state
        self.cam_yaw = 0.3
        self.cam_pitch = 0.25
        self.cam_dist = CAM_DIST

        # Interaction state
        self.dragging = False
        self.dragging_sphere = False
        self.drag_history = []                  # (time, world pos) for throw velocity

        self._bind_events()
        self.last_t = time.perf_counter()
        self.root.after(8, self._tick)

    # ---------------------------------------------------------------- events
    def _bind_events(self):
        c = self.canvas
        c.bind("<ButtonPress-1>", self._on_left_press)
        c.bind("<B1-Motion>", self._on_left_drag)
        c.bind("<ButtonRelease-1>", self._on_left_release)
        c.bind("<ButtonPress-3>", self._on_right_press)
        c.bind("<B3-Motion>", self._on_right_drag)
        c.bind("<MouseWheel>", self._on_wheel)          # Windows
        c.bind("<Button-4>", lambda e: self._zoom(0.9)) # Linux scroll up
        c.bind("<Button-5>", lambda e: self._zoom(1.1)) # Linux scroll down
        c.bind("+", lambda e: self._zoom(0.9))
        c.bind("-", lambda e: self._zoom(1.1))
        # bind to root so R works regardless of widget focus (e.g. slider)
        self.root.bind("r", lambda e: self._reset())
        c.bind("<space>", self._toggle_pause)
        c.bind("Escape", lambda e: self.root.destroy())

    def _on_left_press(self, e):
        if self._pick_sphere(e.x, e.y) is not None:
            self.dragging_sphere = True
            self.drag_history = [(time.perf_counter(), self.pos.copy())]
            self.vel[:] = 0.0

    def _on_left_drag(self, e):
        if self.dragging_sphere:
            world = self._screen_to_drag_plane(e.x, e.y)
            if world is not None:
                self.pos = world
                now = time.perf_counter()
                self.drag_history.append((now, self.pos.copy()))
                # keep ~0.2 s of history
                while len(self.drag_history) > 2 and now - self.drag_history[0][0] > 0.2:
                    self.drag_history.pop(0)
                # spin the sphere with the motion
                dx = e.x - getattr(self, "_lx", e.x)
                dy = e.y - getattr(self, "_ly", e.y)
                self.spin_axis = normalize(np.array([dy, dx, 0.0]))
                self.spin_rate = (dx * dx + dy * dy) ** 0.5 * 0.05
            self._lx, self._ly = e.x, e.y

    def _on_left_release(self, e):
        if not self.dragging_sphere:
            return
        self.dragging_sphere = False
        # throw: velocity from recent drag motion
        if len(self.drag_history) >= 2:
            t0, p0 = self.drag_history[0]
            t1, p1 = self.drag_history[-1]
            dt = max(t1 - t0, 1e-3)
            self.vel = (p1 - p0) / dt
            speed = np.linalg.norm(self.vel)
            if speed > 20.0:  # clamp wild throws
                self.vel *= 20.0 / speed

    def _on_right_press(self, e):
        self.dragging = True
        self._rx, self._ry = e.x, e.y

    def _on_right_drag(self, e):
        if not self.dragging:
            return
        dx = e.x - self._rx
        dy = e.y - self._ry
        self._rx, self._ry = e.x, e.y
        self.cam_yaw += dx * 0.008
        self.cam_pitch = max(-1.4, min(1.4, self.cam_pitch + dy * 0.008))

    def _on_wheel(self, e):
        self._zoom(1.1 if e.delta < 0 else 0.9)

    def _zoom(self, factor):
        self.cam_dist = max(MIN_CAM, min(MAX_CAM, self.cam_dist * factor))

    def _reset(self):
        """Return the sphere to its start state: position, velocity, spin,
        orientation, and any in-progress drag/throw."""
        self.pos = np.array([0.0, 1.5, 0.0])
        self.vel = np.zeros(3)
        self.spin_axis = np.array([0.0, 1.0, 0.0])
        self.spin_rate = 0.0
        self.mesh_rot = np.eye(3)          # back to original orientation
        self.dragging_sphere = False       # cancel an in-progress grab
        self.dragging = False
        self.drag_history = []

    def _toggle_pause(self):
        self.paused = not self.paused

    # ------------------------------------------------------------ gravity UI
    def _gravity_label_text(self):
        return f"Gravity: {self.gravity:.1f} m/s²"

    def _on_gravity_slider(self, value):
        self.gravity = max(GRAVITY_MIN, min(GRAVITY_MAX, float(value)))
        self.gravity_label.config(text=self._gravity_label_text())
        self.root.title(f"3D Sphere — drag / throw / rotate / zoom  "
                        f"(g = {self.gravity:.1f} m/s²)")

    # --------------------------------------------------------------- physics
    def _step(self, dt):
        if self.paused or self.dragging_sphere:
            return
        # gravity
        self.vel[1] -= self.gravity * dt
        # mild air drag
        self.vel *= math.exp(-AIR_DRAG * dt)
        self.pos += self.vel * dt

        r = SPHERE_RADIUS
        if self.pos[1] - r < FLOOR_Y:
            self.pos[1] = FLOOR_Y + r
            if self.vel[1] < 0:
                self.vel[1] = -self.vel[1] * BOUNCE_DAMPING
                self.vel[0] *= FLOOR_FRICTION
                self.vel[2] *= FLOOR_FRICTION
                if abs(self.vel[1]) < 0.15:
                    self.vel[1] = 0.0
            # rolling friction on the ground
            if self.vel[1] == 0.0:
                self.vel[0] *= math.exp(-ROLL_FRICTION * dt)
                self.vel[2] *= math.exp(-ROLL_FRICTION * dt)
                if np.linalg.norm(self.vel) < SLEEP_SPEED:
                    self.vel[:] = 0.0

        # spin: rotation proportional to horizontal motion when grounded
        speed = np.linalg.norm(self.vel)
        if self.vel[1] == 0.0 and speed > 1e-4:
            axis = np.array([-self.vel[2], 0.0, self.vel[0]])
            if np.linalg.norm(axis) > 1e-8:
                self.spin_axis = normalize(axis)
                self.spin_rate = speed / r
        else:
            self.spin_rate *= math.exp(-0.1 * dt)

        # apply spin as a world rotation of the mesh orientation
        if abs(self.spin_rate) > 1e-5:
            angle = self.spin_rate * dt
            self.mesh_rot = rotation_matrix(self.spin_axis, angle) @ getattr(self, "mesh_rot", np.eye(3))

    # --------------------------------------------------------- projection
    def _camera_basis(self):
        cy, cp = self.cam_yaw, self.cam_pitch
        eye_dir = np.array([
            math.cos(cp) * math.sin(cy),
            math.sin(cp),
            math.cos(cp) * math.cos(cy),
        ])
        eye = eye_dir * self.cam_dist
        forward = normalize(-eye)                      # eye -> target(0,0,0)
        right = normalize(np.cross(forward, [0, 1, 0]))
        up = np.cross(right, forward)
        return eye, right, up, forward

    def _project(self, pts_world):
        eye, right, up, forward = self._camera_basis()
        rel = pts_world - eye
        z = rel @ forward
        z = np.maximum(z, 0.05)  # clamp to avoid division blowups
        x = rel @ right
        y = rel @ up
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        f = 0.9 * min(w, h)  # focal length in pixels
        sx = w / 2 + f * x / z
        sy = h / 2 - f * y / z
        return np.stack([sx, sy], axis=1), z

    def _screen_to_drag_plane(self, px, py):
        """Map a screen point onto the plane through the sphere parallel to screen."""
        eye, right, up, forward = self._camera_basis()
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        f = 0.9 * min(w, h)
        # invert the projection: pixel offset (dx, dy) maps to camera-space
        # ray direction  forward + right*(dx/f) + up*(-dy/f)  (offsets are x/z, y/z)
        rel = self.pos - eye
        zc = float(rel @ forward)
        if zc <= 0.05:
            zc = 0.05
        ray_dir = normalize(forward
                            + right * ((px - w / 2) / f)
                            + up * (-(py - h / 2) / f))
        denom = float(ray_dir @ forward)
        if abs(denom) < 1e-9:
            return None
        t = zc / denom
        return eye + ray_dir * t

    def _pick_sphere(self, px, py):
        """Hit-test: project sphere center, see if click lands inside its silhouette."""
        proj, _ = self._project(np.array([self.pos]))
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        f = 0.9 * min(w, h)
        eye, _, _, forward = self._camera_basis()
        zc = float((self.pos - eye) @ forward)  # projected depth, same as _project
        rpx = f * SPHERE_RADIUS / max(zc, 0.05)
        dx, dy = px - proj[0][0], py - proj[0][1]
        return (dx * dx + dy * dy) <= rpx * rpx

    # -------------------------------------------------------------- render
    def _draw_floor(self):
        n = 6
        extent = 6.0
        step = extent * 2 / n
        for i in range(n):
            for j in range(n):
                x0 = -extent + i * step
                x1 = x0 + step
                z0 = -extent + j * step
                z1 = z0 + step
                pts = np.array([[x0, FLOOR_Y, z0], [x1, FLOOR_Y, z0],
                                [x1, FLOOR_Y, z1], [x0, FLOOR_Y, z1]])
                sp, _ = self._project(pts)
                shade = 0.9 if (i + j) % 2 == 0 else 0.75
                color = hex_color(tuple(c * shade for c in FLOOR_COLOR))
                self.canvas.create_polygon(*sp.ravel(), fill=color, outline="#0b0e12")

    def _draw_sphere(self):
        rot = getattr(self, "mesh_rot", np.eye(3))
        world = VERTS @ rot.T * SPHERE_RADIUS + self.pos
        proj, z = self._project(world)

        # painter's algorithm: draw farthest faces first
        depths = np.array([(z[a] + z[b] + z[c]) / 3.0 for a, b, c in TRIS])
        order = np.argsort(depths)[::-1]

        for idx in order:
            a, b, c = TRIS[idx]
            # face normal from rotated mesh (unit-sphere vertices -> normals)
            n = VERTS[a] + VERTS[b] + VERTS[c]
            nn = normalize(n) @ rot.T
            lam = max(0.0, float(nn @ LIGHT_DIR))
            shade = 0.22 + 0.78 * lam
            r, g, bl = (int(SPHERE_COLOR[0] * shade),
                        int(SPHERE_COLOR[1] * shade),
                        int(SPHERE_COLOR[2] * shade))
            x1, y1, x2, y2, x3, y3 = proj[a, 0], proj[a, 1], proj[b, 0], proj[b, 1], proj[c, 0], proj[c, 1]
            color = hex_color((r, g, bl))
            self.canvas.create_polygon(x1, y1, x2, y2, x3, y3, fill=color, outline=color)

        # simple specular highlight: a small circle offset toward the light
        cproj, _ = self._project(np.array([self.pos]))
        cx, cy = cproj[0]
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        f = 0.9 * min(w, h)
        zc = float(np.linalg.norm(self.pos - self._camera_basis()[0]))
        rpx = f * SPHERE_RADIUS / max(zc, 0.05)
        self.canvas.create_oval(cx - rpx * 0.55, cy - rpx * 0.65,
                                cx - rpx * 0.15, cy - rpx * 0.25,
                                fill="#dfeaff", outline="")

    def _draw_hud(self):
        info = (f"g = {self.gravity:.1f} m/s²   speed = {np.linalg.norm(self.vel):.2f} m/s   "
                f"height = {self.pos[1] - FLOOR_Y - SPHERE_RADIUS:.2f} m   "
                f"zoom cam = {self.cam_dist:.1f} m   "
                f"[{'PAUSED' if self.paused else 'running'}]\n"
                "Left-drag: grab & throw   Right-drag: rotate   Wheel: zoom   R reset   SPACE pause")
        self.canvas.create_text(12, 12, anchor="nw", fill="#9fb3cc",
                                font=("Consolas", 11), justify="left", text=info)

    def _tick(self):
        now = time.perf_counter()
        dt = min(now - self.last_t, 0.05)   # clamp for stability
        self.last_t = now
        self._step(dt)

        self.canvas.delete("all")
        self._draw_floor()
        self._draw_sphere()
        self._draw_hud()
        self.root.after(8, self._tick)


def main():
    root = tk.Tk()
    SphereSim(root)
    root.mainloop()


if __name__ == "__main__":
    main()