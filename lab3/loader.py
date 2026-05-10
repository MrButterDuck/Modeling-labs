import trimesh
import numpy as np
import re


def load_x_for_view(path):
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        data = f.read()

    mesh_match = re.search(r'Mesh\s+[^\{]*\{', data)
    mesh_start = mesh_match.end()

    content = data[mesh_start:]

    vertex_count = int(re.search(r'(\d+)\s*;', content).group(1))

    vertex_block_start = content.find(';') + 1
    vertex_block = content[vertex_block_start:]

    values = re.findall(r'[-+]?\d*\.\d+|[-+]?\d+', vertex_block)

    vertices = []
    idx = 0

    for _ in range(vertex_count):
        x = float(values[idx])
        y = float(values[idx + 1])
        z = float(values[idx + 2])

        vertices.append([x, y, z])

        idx += 3

    triangle_count = int(values[idx])
    idx += 1

    faces = []

    for _ in range(triangle_count):
        idx += 1

        a = int(values[idx])
        b = int(values[idx + 1])
        c = int(values[idx + 2])

        faces.append([a, b, c])

        idx += 3

    return np.array(vertices), np.array(faces)


# v1, f1 = load_x_for_view("for Students-01/teapot_1.x")
# v2, f2 = load_x_for_view("for Students-01/teapot_2.x")
v3, f3 = load_x_for_view("merged_mesh.x")

# m1 = trimesh.Trimesh(vertices=v1, faces=f1)
# m2 = trimesh.Trimesh(vertices=v2, faces=f2)
m3 = trimesh.Trimesh(vertices=v3, faces=f3)

# scene = trimesh.Scene([m1, m2])
scene = trimesh.Scene(m3)
scene.show()