import re
import trimesh
import numpy as np
from skimage import measure
from scipy.spatial import cKDTree

VOXEL_RESOLUTION = 256


class Vertex:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z


class Triangle:
    def __init__(self, a, b, c):
        self.i = [a, b, c]


class Mesh:
    def __init__(self):
        self.Vertices = []
        self.Triangles = []
        self.TextureCoordinates = []


def load_x_mesh(path):
    print(f"Loading {path}")

    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        data = f.read()

    print("Parsing FrameTransformMatrix")
    matrix_match = re.search(r'FrameTransformMatrix\s*\{\s*([^\}]*)\}\s*', data, re.S)
    matrix_numbers = re.findall(r'[-+]?\d*\.\d+|[-+]?\d+', matrix_match.group(1))
    matrix = np.array(list(map(float, matrix_numbers[:16]))).reshape((4, 4)).T
    print("Parsing mesh")
    mesh_match = re.search(r'Mesh\s+[^\{]*\{', data)
    mesh_start = mesh_match.end()
    content = data[mesh_start:]
    vertex_count = int(re.search(r'(\d+)\s*;', content).group(1))
    print(f"Vertices count: {vertex_count}")
    vertex_block_start = content.find(';') + 1
    vertex_block = content[vertex_block_start:]
    vertex_values = re.findall(r'[-+]?\d*\.\d+|[-+]?\d+', vertex_block)
    vertices = []
    idx = 0

    for i in range(vertex_count):
        x = float(vertex_values[idx])
        y = float(vertex_values[idx + 1])
        z = float(vertex_values[idx + 2])
        v = np.array([x, y, z, 1.0])
        vt = matrix @ v
        vertices.append(vt[:3])
        idx += 3
        if i % 50000 == 0 and i != 0:
            print(f"Processed vertices: {i}/{vertex_count}")

    face_offset = idx
    triangle_count = int(vertex_values[face_offset])
    print(f"Triangles count: {triangle_count}")
    triangles = []
    ptr = face_offset + 1

    for i in range(triangle_count):
        ptr += 1
        a = int(vertex_values[ptr])
        b = int(vertex_values[ptr + 1])
        c = int(vertex_values[ptr + 2])
        triangles.append([a, b, c])
        ptr += 3
        if i % 100000 == 0 and i != 0:
            print(f"Processed triangles: {i}/{triangle_count}")
    print(f"Finished loading {path}")
    return np.array(vertices), np.array(triangles)


def create_voxel_grid(vertices, resolution):
    print("Creating voxel grid")
    vmin = vertices.min(axis=0)
    vmax = vertices.max(axis=0)
    size = vmax - vmin
    scale = (resolution - 1) / np.max(size)
    normalized = (vertices - vmin) * scale
    print(f"Voxel grid resolution: {resolution}^3")
    return normalized, vmin, scale


def voxelize(vertices, resolution):
    print("Voxelization started")
    grid = np.zeros((resolution, resolution, resolution), dtype=np.float32)
    points = np.round(vertices).astype(np.int32)
    points = np.clip(points, 0, resolution - 1)
    total = len(points)

    for i, p in enumerate(points):
        grid[p[0], p[1], p[2]] = 1.0

        if i % 50000 == 0 and i != 0:
            print(f"Voxelized points: {i}/{total}")
    print("Voxelization finished")
    return grid


def build_distance_field(grid):
    print("Building distance field")
    occupied = np.argwhere(grid > 0)
    print(f"Occupied voxels: {len(occupied)}")
    tree = cKDTree(occupied)
    coords = np.indices(grid.shape).reshape(3, -1).T
    print(f"Total voxels to process: {len(coords)}")
    distances, _ = tree.query(coords)
    field = distances.reshape(grid.shape)
    print("Distance field completed")
    return field


def reconstruct_mesh(field, level=1.5):
    print("Running marching cubes")
    verts, faces, normals, values = measure.marching_cubes(field, level=level)
    print(f"Generated vertices: {len(verts)}")
    print(f"Generated faces: {len(faces)}")
    return verts, faces


def save_mesh(path, verts, faces):
    print(f"Saving mesh to {path}")
    mesh = Mesh()
    for v in verts:
        mesh.Vertices.append(Vertex(v[0], v[1], v[2]))
    for f in faces:
        mesh.Triangles.append(Triangle(f[0], f[1], f[2]))
    with open(path, 'w') as f:
        f.write("xof 0302txt 0032\n")
        f.write("Header {\n1;\n0;\n1;\n}\n")
        f.write("Mesh Scene {\n")
        f.write(f"{len(mesh.Vertices)};\n")
        for i, v in enumerate(mesh.Vertices):
            f.write(f"{v.x};{v.y};{v.z};,\n")
            if i % 100000 == 0 and i != 0:
                print(f"Saved vertices: {i}/{len(mesh.Vertices)}")
        f.write(f"{len(mesh.Triangles)};\n")
        for i, t in enumerate(mesh.Triangles):
            f.write(f"3;{t.i[0]},{t.i[1]},{t.i[2]};,\n")
            if i % 100000 == 0 and i != 0:
                print(f"Saved triangles: {i}/{len(mesh.Triangles)}")
        f.write("}\n")
    print("Mesh saved successfully")


print("=== START ===")
mesh1_vertices, mesh1_faces = load_x_mesh("for Students-01/teapot_1.x")
mesh2_vertices, mesh2_faces = load_x_mesh("for Students-01/teapot_2.x")
print("Combining meshes")
all_vertices = np.vstack([mesh1_vertices, mesh2_vertices])
normalized_vertices, vmin, scale = create_voxel_grid(
    all_vertices,
    VOXEL_RESOLUTION
)
voxel_grid = voxelize(normalized_vertices, VOXEL_RESOLUTION)
distance_field = build_distance_field(voxel_grid)
verts, faces = reconstruct_mesh(distance_field)
print("Transforming vertices back")
verts = verts / scale + vmin
mesh_view = trimesh.Trimesh(vertices=verts, faces=faces)
mesh_view.show()
save_mesh("merged_mesh.x", verts, faces)
print("=== DONE ===")