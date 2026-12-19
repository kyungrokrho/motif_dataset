"""Read MOTIF BVH files. numpy + scipy only.

  import bvh
  m = bvh.load("data/MOTIF/bvh/00001.bvh")
  m["quat"]       (F, 73, 4) local rotations, scipy order x y z w (End Sites: identity)
  m["root_pos"]   (F, 3) Hips position, metres, Z up
  m["offsets"]    (73, 3) bone offsets in the parent frame, metres
  m["names"], m["parents"], m["fps"], m["end_site"] (73,) bool
  P = bvh.positions(m)   # (F, 73, 3) world joint positions, metres

Conventions: all rotations zero = T-pose with joint axes X right, Y forward, Z up;
channel order X Y Z, R = Rx @ Ry @ Rz. End Sites are named after their parent (…Thumb4, HeadEnd, …ToeBaseEnd).
"""
import numpy as np
from scipy.spatial.transform import Rotation

CM = 0.01


def read(path):
    """Raw contents: names, parents, offsets (m), channels per node, frame time, channel values (F, n)."""
    with open(path) as fh:
        head, motion = fh.read().split("MOTION", 1)
    tok = head.split()
    names, parents, offsets, channels, stack, i = [], [], [], [], [], 0
    while i < len(tok):
        t = tok[i]
        if t in ("ROOT", "JOINT"):
            names.append(tok[i + 1])
            parents.append(stack[-1] if stack else -1)
            i += 2
        elif t == "End":                                   # End Site: <parent><n+1> or <parent>End
            p = names[stack[-1]]
            names.append(p[:-1] + str(int(p[-1]) + 1) if p[-1].isdigit() else p + "End")
            parents.append(stack[-1])
            channels.append([])
            i += 2
        elif t == "{":
            stack.append(len(names) - 1)
            i += 1
        elif t == "}":
            stack.pop()
            i += 1
        elif t == "OFFSET":
            offsets.append([float(v) for v in tok[i + 1:i + 4]])
            i += 4
        elif t == "CHANNELS":
            n = int(tok[i + 1])
            channels.append(tok[i + 2:i + 2 + n])
            i += 2 + n
        else:
            i += 1
    lines = motion.strip().split("\n")
    frame_time = float(lines[1].split(":")[1])
    values = np.loadtxt(lines[2:], dtype=np.float64, ndmin=2)
    return names, np.array(parents), np.array(offsets) * CM, channels, frame_time, values


def load(path):
    """Local rotations as quaternions, root positions and the skeleton of one BVH file."""
    names, parents, offsets, channels, ft, V = read(path)
    F, J = len(V), len(names)
    quat = np.tile([0.0, 0.0, 0.0, 1.0], (F, J, 1))
    root = np.zeros((F, 3))
    col = 0
    for j, ch in enumerate(channels):
        if not ch:
            continue
        idx = {c: col + k for k, c in enumerate(ch)}
        rot = [c for c in ch if c.endswith("rotation")]
        if rot:
            quat[:, j] = Rotation.from_euler("".join(c[0] for c in rot), np.stack([V[:, idx[c]] for c in rot], 1),
                                             degrees=True).as_quat()
        if "Xposition" in idx:
            root = np.stack([V[:, idx[a + "position"]] for a in "XYZ"], 1) * CM
        col += len(ch)
    return {"names": names, "parents": parents, "offsets": offsets, "fps": round(1.0 / ft, 3),
            "quat": quat, "root_pos": root, "end_site": np.array([not c for c in channels])}


def positions(m):
    """World joint positions in metres, optionally with per-joint local translations."""
    if isinstance(m, str):
        m = load(m)
    q = m["quat"]
    F, J = q.shape[:2]
    L = Rotation.from_quat(q.reshape(-1, 4)).as_matrix().reshape(F, J, 3, 3)
    G = np.empty_like(L)
    P = np.empty((F, J, 3))
    translations = m.get("local_positions")
    for j, p in enumerate(m["parents"]):
        offset = translations[j] if translations is not None else m["offsets"][j]
        if p < 0:
            G[:, j] = L[:, j]
            P[:, j] = offset if translations is not None else m["root_pos"] + offset
        else:
            G[:, j] = G[:, p] @ L[:, j]
            P[:, j] = P[:, p] + (G[:, p] @ np.asarray(offset)[..., None])[..., 0]
    return P
