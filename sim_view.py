"""Virtual SO-101 window for follow.py --sim (no motors move).

Left = the arm seen from behind (red ball = where the rig wants the gripper tip), right = side view following the
gripper (floor = desk), with the height of the lowest point of the jaws.
"""
import math

import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw

import paths
from guard import JOINTS, Guard
from track import FONT


class SimBack:
    """MuJoCo render of the official model on a 5 cm checker desk."""

    def __init__(self, size=600):
        spec = mujoco.MjSpec.from_file(paths.MODEL_XML)
        spec.visual.global_.offwidth, spec.visual.global_.offheight = size, size
        spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                         width=256, height=256, rgb1=[0.86, 0.86, 0.84], rgb2=[0.78, 0.78, 0.76])
        mat = spec.add_material(name="desk", texrepeat=[30, 30])
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1.5, 1.5, 0.01], pos=[0.2, 0, 0],
                                material="desk", contype=0, conaffinity=0)
        spec.worldbody.add_light(pos=[-0.3, -0.3, 1.0], dir=[0.4, 0.3, -1.0], diffuse=[0.7, 0.7, 0.7])
        b = spec.worldbody.add_body(name="goal", mocap=True, pos=[0.2, 0, 0.06])
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.008, 0, 0], rgba=[1, 0.2, 0.2, 0.6], contype=0, conaffinity=0)
        self.M = spec.compile()
        self.D = mujoco.MjData(self.M)
        self.r = mujoco.Renderer(self.M, size, size)
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = (0.20, 0.0, 0.06)
        self.cam.azimuth, self.cam.elevation, self.cam.distance = -25, -42, 1.0

    def draw(self, q, g, goal=None):
        self.D.qpos[:5] = [math.radians(q[j]) for j in JOINTS]
        self.D.qpos[5] = -0.17 + 1.6 * g
        if goal is not None:
            self.D.mocap_pos[0] = goal
        mujoco.mj_forward(self.M, self.D)
        self.r.update_scene(self.D, camera=self.cam)
        return cv2.cvtColor(self.r.render(), cv2.COLOR_RGB2BGR)


class JawPads:
    """Lowest point of the two jaws (distal collision mesh vertices), to show how close the gripper is to the desk."""

    def __init__(self, guard):
        self.guard = guard
        guard.set(dict.fromkeys(JOINTS, 0), 0)
        model, data = guard.M, guard.D
        self.site = model.site("gripperframe").id
        frame = data.site_xmat[self.site].reshape(3, 3)
        self.ends = []
        for name in ("wrist_roll_follower_so101_v1", "moving_jaw_so101_v1"):
            mesh = model.mesh(name).id
            geom = next(i for i in range(model.ngeom) if model.geom_group[i] == 3 and model.geom_dataid[i] == mesh)
            start = model.mesh_vertadr[mesh]
            verts = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
            world = verts @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
            local = (world - data.site_xpos[self.site]) @ frame
            self.ends.append((geom, verts[local[:, 0] >= local[:, 0].max() - 0.012]))

    def measure(self, q, grip):
        self.guard.set(q, grip)
        data = self.guard.D
        lowest = []
        for geom, vertices in self.ends:
            rot = data.geom_xmat[geom].reshape(3, 3)
            lowest.append(data.geom_xpos[geom] + rot @ vertices[np.argmin(vertices @ rot[2])])
        return min(lowest, key=lambda pt: pt[2]), data.site_xpos[self.site].copy()


class SimView:
    def __init__(self, angles_of, grip_of):
        self.angles_of, self.grip_of = angles_of, grip_of
        self.back, self.n = SimBack(600), 0
        self.jaws = JawPads(Guard())
        self.side = mujoco.MjvCamera()
        self.side.azimuth, self.side.elevation, self.side.distance = 90, -4, 0.48

    def show(self, ticks, info):
        """-> False when the user pressed q"""
        self.n += 1
        if self.n % 2:
            return True
        q, g = self.angles_of(ticks), self.grip_of(ticks)
        lowest, site = self.jaws.measure(q, g)
        left = self.back.draw(q, g, None if info is None else info["target"])
        self.side.lookat[:] = (float(site[0]) - 0.03, float(site[1]), 0.07)
        self.back.r.update_scene(self.back.D, camera=self.side)
        right = cv2.cvtColor(self.back.r.render(), cv2.COLOR_RGB2BGR)
        im = Image.fromarray(cv2.cvtColor(np.hstack([left, right]), cv2.COLOR_BGR2RGB))
        dr = ImageDraw.Draw(im)
        tx = lambda xy, t, c=(255, 255, 255): dr.text(xy, t, font=FONT, fill=c, stroke_width=2, stroke_fill=(0, 0, 0))
        low_mm = float(lowest[2]) * 1000
        tx((8, 6), "가상 팔 (모터 안 움직임)   뒤에서 본 모습   q = 끝", (255, 255, 120))
        tx((608, 6), "옆에서 본 모습 (바닥 = 책상)", (255, 255, 120))
        tx((608, 30), f"집게 가장 낮은 곳: 책상 위 {low_mm:4.1f} mm" + ("  -> 닿음" if low_mm < 4 else ""),
           (120, 255, 120) if low_mm < 4 else (255, 255, 255))
        if info is None:
            tx((8, 30), "손 기다리는 중 (손끝을 0.7초 멈추면 연결)", (255, 200, 120))
        else:
            tx((8, 30), f"집게 끝 목표 높이 {info['target'][2] * 100:4.1f} cm   숙임 {info['pitch_got']:3.0f}도")
        cv2.imshow("SO-101 hand follow - virtual arm (q = quit)", cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR))
        return (cv2.waitKey(1) & 0xFF) != ord("q")
