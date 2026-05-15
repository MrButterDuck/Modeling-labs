import re
import numpy as np
from skimage.measure import marching_cubes
from numba import njit, prange


def parse_x(path):
    with open(path, encoding="utf-8", errors="ignore") as f:
        text = f.read()

    transform = np.eye(4)

    m = re.search(r"FrameTransformMatrix\s*\{([^}]*)\}", text, re.S)
    if m:
        nums = list(map(float, re.findall(r"[-+]?\d*\.?\d+", m.group(1))))
        transform = np.array(nums[:16]).reshape(4, 4).T

    mesh = re.search(r"Mesh\s+\w+\s*\{(.*?)\}", text, re.S).group(1)

    nums = re.findall(r"[-+]?\d*\.?\d+", mesh)
    nums = list(map(float, nums))

    i = 0

    n_verts = int(nums[i])
    i += 1

    verts = np.array(nums[i:i + n_verts * 3]).reshape(-1, 3)
    i += n_verts * 3

    n_faces = int(nums[i])
    i += 1

    faces = []

    for _ in range(n_faces):
        count = int(nums[i])
        i += 1

        idx = list(map(int, nums[i:i + count]))
        i += count

        if count == 3:
            faces.append(idx)

        elif count == 4:
            faces += [
                [idx[0], idx[1], idx[2]],
                [idx[0], idx[2], idx[3]]
            ]

    return verts, np.array(faces), transform


def apply_transform(vertices, matrix):
    v = np.c_[vertices, np.ones(len(vertices))]
    v = (matrix @ v.T).T
    return v[:, :3] / v[:, 3:4]


@njit(cache=True)
def _norm3(v):
    return np.sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2])


@njit(cache=True)
def _dot3(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]


@njit(cache=True)
def _cross3(a, b):
    return np.array([
        a[1]*b[2] - a[2]*b[1],
        a[2]*b[0] - a[0]*b[2],
        a[0]*b[1] - a[1]*b[0]
    ], dtype=np.float32)


@njit(cache=True)
def _point_triangle_distance(p, a, b, c):
    ab = b - a
    ac = c - a
    ap = p - a

    d1 = _dot3(ab, ap)
    d2 = _dot3(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return _norm3(ap)

    bp = p - b
    d3 = _dot3(ab, bp)
    d4 = _dot3(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return _norm3(bp)

    cp = p - c
    d5 = _dot3(ab, cp)
    d6 = _dot3(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return _norm3(cp)

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        return _norm3(ap - ab * v)

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        return _norm3(ap - ac * w)

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return _norm3(p - b - (c - b) * w)

    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    proj = a + ab * v + ac * w
    return _norm3(p - proj)


@njit(cache=True, parallel=True)
def _compute_tsdf_kernel(tris, bb_min, voxel_size, truncation, grid):
    tsdf = np.ones((grid, grid, grid), dtype=np.float32)
    weights = np.zeros((grid, grid, grid), dtype=np.float32)

    for tri_id in prange(len(tris)):
        a = tris[tri_id, 0]
        b = tris[tri_id, 1]
        c = tris[tri_id, 2]

        ab = b - a
        ac = c - a
        normal = _cross3(ab, ac)
        nlen = _norm3(normal)
        if nlen < 1e-8:
            continue
        normal = normal / nlen

        tri_min = np.array([
            min(a[0], b[0], c[0]) - truncation,
            min(a[1], b[1], c[1]) - truncation,
            min(a[2], b[2], c[2]) - truncation,
        ], dtype=np.float32)
        tri_max = np.array([
            max(a[0], b[0], c[0]) + truncation,
            max(a[1], b[1], c[1]) + truncation,
            max(a[2], b[2], c[2]) + truncation,
        ], dtype=np.float32)

        vi_min = max(0, int((tri_min[0] - bb_min[0]) / voxel_size))
        vj_min = max(0, int((tri_min[1] - bb_min[1]) / voxel_size))
        vk_min = max(0, int((tri_min[2] - bb_min[2]) / voxel_size))
        vi_max = min(grid - 1, int((tri_max[0] - bb_min[0]) / voxel_size))
        vj_max = min(grid - 1, int((tri_max[1] - bb_min[1]) / voxel_size))
        vk_max = min(grid - 1, int((tri_max[2] - bb_min[2]) / voxel_size))

        for i in range(vi_min, vi_max + 1):
            for j in range(vj_min, vj_max + 1):
                for k in range(vk_min, vk_max + 1):
                    p = np.array([
                        bb_min[0] + i * voxel_size,
                        bb_min[1] + j * voxel_size,
                        bb_min[2] + k * voxel_size,
                    ], dtype=np.float32)

                    d = _point_triangle_distance(p, a, b, c)
                    if d > truncation:
                        continue

                    center = (a + b + c) / 3.0
                    view_dir = p - center
                    vlen = _norm3(view_dir)
                    if vlen < 1e-8:
                        continue
                    view_dir = view_dir / vlen

                    cos_angle = _dot3(normal, view_dir)
                    sign = 1.0 if cos_angle > 0.0 else -1.0
                    weight = abs(cos_angle)

                    tsdf_value = d * sign / truncation

                    old_tsdf = tsdf[i, j, k]
                    old_weight = weights[i, j, k]
                    new_weight = old_weight + weight
                    tsdf[i, j, k] = (old_weight * old_tsdf + weight * tsdf_value) / (new_weight + 1e-8)
                    weights[i, j, k] = new_weight

    return tsdf, weights


def compute_tsdf(vertices, faces, grid=256, truncation=5.0):
    bb_min = vertices.min(axis=0).astype(np.float32)
    bb_max = vertices.max(axis=0).astype(np.float32)
    voxel_size = np.float32((bb_max - bb_min).max() / (grid - 1))
    trunc = np.float32(truncation * voxel_size)
    tris = vertices[faces].astype(np.float32)
    tsdf, weights = _compute_tsdf_kernel(tris, bb_min, voxel_size, trunc, grid)
    # воксели с нулевым весом (не покрытые ни одним треугольником) оставляем +1
    return tsdf, bb_min, voxel_size


def save_x(path, vertices, faces):
    with open(path, "w") as f:
        f.write("xof 0302txt 0032\n")
        f.write("Header {\n1;\n0;\n1;\n}\n")
        f.write("Mesh Scene {\n")

        f.write(f"{len(vertices)};\n")

        for v in vertices:
            f.write(f"{v[0]};{v[1]};{v[2]};,\n")

        f.write("\n")

        f.write(f"{len(faces)};\n")

        for tri in faces:
            f.write(f"3;{tri[0]},{tri[1]},{tri[2]};,\n")

        f.write("}\n")



def main():
    mesh1_path = "for Students-01/teapot_1.x"
    mesh2_path = "for Students-01/teapot_2.x"
    output_path = "result.x"

    v1, f1, t1 = parse_x(mesh1_path)
    v2, f2, t2 = parse_x(mesh2_path)

    v1 = apply_transform(v1, t1)
    v2 = apply_transform(v2, t2)

    vertices = np.vstack([v1, v2])

    f2 += len(v1)

    faces = np.vstack([f1, f2])

    sdf, origin, voxel = compute_tsdf(vertices, faces, grid=512, truncation=4.0)

    verts, faces_out, _, _ = marching_cubes(
        sdf,
        level=0,
        spacing=(voxel, voxel, voxel)
    )

    verts += origin

    save_x(output_path, verts, faces_out)


if __name__ == "__main__":
    main()