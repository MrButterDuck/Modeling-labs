import re
import sys
import ctypes
import numpy as np
import pyglet
from pyglet.gl import *
from pyglet.window import key, mouse


VERT_SRC = b"""
#version 120
varying vec3 v_normal_eye;
varying vec3 v_pos_eye;

void main() {
    vec4 pos_eye = gl_ModelViewMatrix * gl_Vertex;
    v_pos_eye   = pos_eye.xyz;
    v_normal_eye = normalize(gl_NormalMatrix * gl_Normal);
    gl_Position  = gl_ProjectionMatrix * pos_eye;
}
"""

FRAG_SRC = b"""
#version 120
varying vec3 v_normal_eye;
varying vec3 v_pos_eye;

uniform int  u_mode;       // 0=matcap 1=clay 2=normals 3=wireframe
uniform vec3 u_base_color;

void main() {
    vec3 n = normalize(v_normal_eye);
    vec3 v = normalize(-v_pos_eye);

    if (u_mode == 2) {
        gl_FragColor = vec4(n * 0.5 + 0.5, 1.0);
        return;
    }

    // Key light (warm, top-left)
    vec3 l0 = normalize(vec3(-0.6, 1.0, 0.8));
    float d0 = max(dot(n, l0), 0.0);
    vec3 h0  = normalize(l0 + v);
    float s0 = pow(max(dot(n, h0), 0.0), 64.0);

    // Fill light (cool, bottom-right)
    vec3 l1 = normalize(vec3(1.0, -0.5, -0.3));
    float d1 = max(dot(n, l1), 0.0);

    // Back light (rim)
    vec3 l2  = normalize(vec3(0.0, 0.3, -1.0));
    float rim = pow(1.0 - max(dot(n, v), 0.0), 3.0);
    float d2  = max(dot(n, l2), 0.0) * rim;

    vec3 ambient = vec3(0.08, 0.09, 0.12);
    vec3 key_col  = vec3(1.00, 0.95, 0.85) * d0 * 0.75;
    vec3 fill_col = vec3(0.30, 0.40, 0.60) * d1 * 0.35;
    vec3 rim_col  = vec3(0.50, 0.70, 1.00) * d2 * 0.55;
    vec3 spec_col = vec3(1.00, 0.98, 0.92) * s0 * 0.45;

    vec3 color = (ambient + key_col + fill_col + rim_col) * u_base_color + spec_col;
    gl_FragColor = vec4(color, 1.0);
}
"""

SHADING_MODES = ["Clay", "Normals"]
BASE_COLORS = {
    "Clay":    (0.78, 0.72, 0.65),
    "Normals": (1.0,  1.0,  1.0),
}


def compile_shader(src, kind):
    shader = glCreateShader(kind)
    c_src = ctypes.cast(ctypes.c_char_p(src), ctypes.POINTER(ctypes.c_char))
    glShaderSource(shader, 1, ctypes.byref(c_src), None)
    glCompileShader(shader)
    status = GLint()
    glGetShaderiv(shader, GL_COMPILE_STATUS, ctypes.byref(status))
    if not status.value:
        log = (ctypes.c_char * 4096)()
        glGetShaderInfoLog(shader, 4096, None, log)
        raise RuntimeError(f"Shader compile error:\n{log.value.decode()}")
    return shader


def link_program(vert_src, frag_src):
    vert = compile_shader(vert_src, GL_VERTEX_SHADER)
    frag = compile_shader(frag_src, GL_FRAGMENT_SHADER)
    prog = glCreateProgram()
    glAttachShader(prog, vert)
    glAttachShader(prog, frag)
    glLinkProgram(prog)
    status = GLint()
    glGetProgramiv(prog, GL_LINK_STATUS, ctypes.byref(status))
    if not status.value:
        log = (ctypes.c_char * 4096)()
        glGetProgramInfoLog(prog, 4096, None, log)
        raise RuntimeError(f"Link error:\n{log.value.decode()}")
    glDeleteShader(vert)
    glDeleteShader(frag)
    return prog


def parse_x_file(filepath):
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()

    mesh_match = re.search(r'Mesh\s+\w*\s*\{(.*?)\}', content, re.DOTALL)
    if not mesh_match:
        raise ValueError("Mesh block not found")

    full = mesh_match.group(1)

    vertex_count_match = re.search(r'^\s*(\d+)\s*;', full)
    if not vertex_count_match:
        raise ValueError("Vertex count not found")
    vertex_count = int(vertex_count_match.group(1))

    raw_vertices = re.findall(
        r'(-?\d+\.?\d*(?:e[+-]?\d+)?);(-?\d+\.?\d*(?:e[+-]?\d+)?);(-?\d+\.?\d*(?:e[+-]?\d+)?);',
        full
    )
    if len(raw_vertices) < vertex_count:
        raise ValueError(f"Expected {vertex_count} vertices, got {len(raw_vertices)}")
    vertices = [(float(x), float(y), float(z)) for x, y, z in raw_vertices[:vertex_count]]

    face_section = full[full.find(raw_vertices[vertex_count - 1][2]) + 10:]
    face_count_match = re.search(r'(\d+)\s*;', face_section)
    if not face_count_match:
        raise ValueError("Face count not found")
    face_count = int(face_count_match.group(1))

    faces_raw = re.findall(r'\d+;([\d,]+);', face_section)
    parsed_faces = [list(map(int, f.split(','))) for f in faces_raw[:face_count]]
    return vertices, parsed_faces


def build_smooth_normals(vertices, faces):
    varray = np.array(vertices, dtype=np.float64)
    vertex_normals = np.zeros_like(varray)

    all_tris = []
    for face in faces:
        if len(face) < 3:
            continue
        for i in range(1, len(face) - 1):
            all_tris.append((face[0], face[i], face[i + 1]))

    for tri in all_tris:
        pts = varray[list(tri)]
        v0 = pts[1] - pts[0]
        v1 = pts[2] - pts[0]
        n = np.cross(v0, v1)
        for idx in tri:
            vertex_normals[idx] += n

    lengths = np.linalg.norm(vertex_normals, axis=1, keepdims=True)
    lengths = np.where(lengths == 0, 1, lengths)
    vertex_normals /= lengths

    verts_out, normals_out = [], []
    for tri in all_tris:
        for idx in tri:
            verts_out.extend(varray[idx].tolist())
            normals_out.extend(vertex_normals[idx].tolist())

    return (np.array(verts_out, dtype=np.float32),
            np.array(normals_out, dtype=np.float32))


class ModelViewer(pyglet.window.Window):
    def __init__(self, vertices, faces):
        super().__init__(1280, 800, caption='X Model Viewer', resizable=True)

        self.rot_x = 20.0
        self.rot_y = 30.0
        self.zoom = -5.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.mouse_button = None
        self.wireframe = False
        self.shading_idx = 0

        gl_verts, gl_normals = build_smooth_normals(vertices, faces)
        self.vertex_count = len(gl_verts) // 3

        varray = np.array(vertices, dtype=np.float32)
        center = varray.mean(axis=0)
        extents = varray.max(axis=0) - varray.min(axis=0)
        scale = float(max(extents))
        self.model_scale = 2.0 / scale if scale > 0 else 1.0
        self.center = center

        self.vbo_v = GLuint()
        self.vbo_n = GLuint()
        glGenBuffers(1, self.vbo_v)
        glGenBuffers(1, self.vbo_n)

        glBindBuffer(GL_ARRAY_BUFFER, self.vbo_v)
        glBufferData(GL_ARRAY_BUFFER, gl_verts.nbytes, gl_verts.ctypes.data, GL_STATIC_DRAW)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo_n)
        glBufferData(GL_ARRAY_BUFFER, gl_normals.nbytes, gl_normals.ctypes.data, GL_STATIC_DRAW)
        glBindBuffer(GL_ARRAY_BUFFER, 0)

        self.prog = link_program(VERT_SRC, FRAG_SRC)
        self.u_mode  = glGetUniformLocation(self.prog, b"u_mode")
        self.u_color = glGetUniformLocation(self.prog, b"u_base_color")

        glEnable(GL_DEPTH_TEST)
        glEnable(GL_CULL_FACE)
        glCullFace(GL_BACK)
        glClearColor(0.10, 0.10, 0.13, 1.0)

        print("Shading: M = cycle modes | W = wireframe overlay | R = reset | Q = quit")

    def _set_proj(self, w, h):
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(45.0, w / max(h, 1), 0.001, 2000.0)
        glMatrixMode(GL_MODELVIEW)

    def on_resize(self, w, h):
        glViewport(0, 0, w, h)
        self._set_proj(w, h)

    def _draw_mesh(self):
        glEnableClientState(GL_VERTEX_ARRAY)
        glEnableClientState(GL_NORMAL_ARRAY)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo_v)
        glVertexPointer(3, GL_FLOAT, 0, 0)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo_n)
        glNormalPointer(GL_FLOAT, 0, 0)
        glDrawArrays(GL_TRIANGLES, 0, self.vertex_count)
        glDisableClientState(GL_VERTEX_ARRAY)
        glDisableClientState(GL_NORMAL_ARRAY)
        glBindBuffer(GL_ARRAY_BUFFER, 0)

    def _apply_transform(self):
        glLoadIdentity()
        glTranslatef(self.pan_x, self.pan_y, self.zoom)
        glRotatef(self.rot_x, 1, 0, 0)
        glRotatef(self.rot_y, 0, 1, 0)
        glScalef(self.model_scale, self.model_scale, self.model_scale)
        glTranslatef(-self.center[0], -self.center[1], -self.center[2])

    def on_draw(self):
        self.clear()
        self._apply_transform()

        mode_name = SHADING_MODES[self.shading_idx]
        gl_mode = self.shading_idx  # 0=clay, 1=normals

        glUseProgram(self.prog)
        glUniform1i(self.u_mode, gl_mode)
        bc = BASE_COLORS[mode_name]
        glUniform3f(self.u_color, bc[0], bc[1], bc[2])
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
        glDisable(GL_POLYGON_OFFSET_FILL)
        self._draw_mesh()

        if self.wireframe:
            glUseProgram(0)
            glDisable(GL_LIGHTING)
            glEnable(GL_POLYGON_OFFSET_LINE)
            glPolygonOffset(-1.0, -1.0)
            glPolygonMode(GL_FRONT_AND_BACK, GL_LINE)
            glLineWidth(0.8)
            glColor4f(0.0, 0.0, 0.0, 0.35)
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            self._draw_mesh()
            glDisable(GL_BLEND)
            glDisable(GL_POLYGON_OFFSET_LINE)
            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)

        glUseProgram(0)

        mode_label = f"Mode: {mode_name}  |  W=wire  M=mode  R=reset  Q=quit"
        label = pyglet.text.Label(
            mode_label, font_name='monospace', font_size=11,
            x=10, y=10, color=(200, 200, 200, 180)
        )
        glMatrixMode(GL_PROJECTION)
        glPushMatrix()
        glLoadIdentity()
        gluOrtho2D(0, self.width, 0, self.height)
        glMatrixMode(GL_MODELVIEW)
        glPushMatrix()
        glLoadIdentity()
        glDisable(GL_DEPTH_TEST)
        label.draw()
        glEnable(GL_DEPTH_TEST)
        glPopMatrix()
        glMatrixMode(GL_PROJECTION)
        glPopMatrix()
        glMatrixMode(GL_MODELVIEW)

    def on_mouse_press(self, x, y, button, modifiers):
        self.mouse_button = button

    def on_mouse_drag(self, x, y, dx, dy, buttons, modifiers):
        if self.mouse_button == mouse.LEFT:
            self.rot_y += dx * 0.5
            self.rot_x += dy * 0.5
        elif self.mouse_button == mouse.RIGHT:
            self.pan_x += dx * 0.005 * abs(self.zoom)
            self.pan_y += dy * 0.005 * abs(self.zoom)

    def on_mouse_scroll(self, x, y, sx, sy):
        self.zoom += sy * 0.3
        self.zoom = max(-2000.0, min(-0.1, self.zoom))

    def on_key_press(self, symbol, modifiers):
        if symbol == key.W:
            self.wireframe = not self.wireframe
        elif symbol == key.M:
            self.shading_idx = (self.shading_idx + 1) % len(SHADING_MODES)
            print(f"Shading: {SHADING_MODES[self.shading_idx]}")
        elif symbol == key.R:
            self.rot_x, self.rot_y = 20.0, 30.0
            self.zoom = -5.0
            self.pan_x = self.pan_y = 0.0
        elif symbol in (key.ESCAPE, key.Q):
            self.close()


def main():
    filepath = "result.x"
    print(f"Loading {filepath}...")
    vertices, faces = parse_x_file(filepath)
    print(f"Vertices: {len(vertices)}, Faces: {len(faces)}, Triangles: ~{sum(max(0,len(f)-2) for f in faces)}")

    viewer = ModelViewer(vertices, faces)
    pyglet.app.run()


if __name__ == '__main__':
    main()