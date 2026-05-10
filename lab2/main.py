import cv2
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go

# Параметры камеры
BASELINE = 300.0
FOCAL_PX = 10.0 / 0.015555
CX, CY = 600, 450

# Загрузка
imgL = cv2.imread("3d_rec/frame_00290_0.bmp")
imgR = cv2.imread("3d_rec/frame_00290_1.bmp")
gL = cv2.cvtColor(imgL, cv2.COLOR_BGR2GRAY)
gR = cv2.cvtColor(imgR, cv2.COLOR_BGR2GRAY)

# --- SIFT соответствия ---
sift = cv2.SIFT_create(nfeatures=2000)
kpL, desL = sift.detectAndCompute(gL, None)
kpR, desR = sift.detectAndCompute(gR, None)
matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desL, desR, k=2)
good = [m for m, n in matches if m.distance < 0.75 * n.distance]
sift_img = cv2.drawMatches(imgL, kpL, imgR, kpR, good[:100], None,
                           matchColor=(0,255,0),
                           flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
cv2.imwrite("sift_matches.png", sift_img)
print(f"SIFT: {len(good)} соответствий → sift_matches.png")

# --- Карта диспарантности ---
sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=128, blockSize=7,
                              P1=168, P2=672, disp12MaxDiff=1,
                              uniquenessRatio=10, speckleWindowSize=100,
                              speckleRange=32)
disp = sgbm.compute(gL, gR).astype(np.float32) / 16.0
disp_vis = cv2.applyColorMap(cv2.normalize(disp, None, 0, 255,
                              cv2.NORM_MINMAX, cv2.CV_8U), cv2.COLORMAP_INFERNO)
cv2.imwrite("disparity.png", disp_vis)
print("Карта диспарантности → disparity.png")

# --- Облако 3D точек ---
Q = np.float64([[1,0,0,-CX],[0,1,0,-CY],[0,0,0,FOCAL_PX],[0,0,-1/BASELINE,0]])
pts3d = cv2.reprojectImageTo3D(disp, Q)
mask = (disp > 1) & np.all(np.isfinite(pts3d), axis=2)
pts  = pts3d[mask]
cols = cv2.cvtColor(imgL, cv2.COLOR_BGR2RGB)[mask]

z = pts[:, 2]
keep = (z > np.percentile(z, 5)) & (z < np.percentile(z, 95))
pts, cols = pts[keep], cols[keep]

# Сохранение PLY
with open("pointcloud.ply", "wb") as f:
    hdr = (f"ply\nformat binary_little_endian 1.0\n"
           f"element vertex {len(pts)}\n"
           "property float x\nproperty float y\nproperty float z\n"
           "property uchar red\nproperty uchar green\nproperty uchar blue\n"
           "end_header\n").encode()
    f.write(hdr)
    data = np.hstack([pts.astype(np.float32).view(np.uint8).reshape(len(pts),12),
                      cols.astype(np.uint8)])
    f.write(data.tobytes())
print(f"Облако: {len(pts):,} точек → pointcloud.ply")

# --- Промежуточные графики (matplotlib) ---
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
ax[0].imshow(cv2.cvtColor(sift_img, cv2.COLOR_BGR2RGB))
ax[0].set_title("SIFT соответствия"); ax[0].axis("off")
ax[1].imshow(disp, cmap="inferno")
ax[1].set_title("Карта диспарантности"); ax[1].axis("off")
plt.tight_layout()
plt.savefig("result.png", dpi=120)
print("Промежуточные результаты → result.png")

# --- 3D визуализация в браузере (plotly) ---
step = max(1, len(pts) // 50000)  # не больше 50к точек
p = pts[::step]
c = cols[::step]
colors = [f"rgb({r},{g},{b})" for r, g, b in c]

fig3d = go.Figure(go.Scatter3d(
    x=p[:,0], y=p[:,2], z=-p[:,1],
    mode="markers",
    marker=dict(size=1, color=colors, opacity=0.9),
))
fig3d.update_layout(
    title="3D облако точек",
    scene=dict(
        xaxis_title="X, мм",
        yaxis_title="Z — глубина, мм",
        zaxis_title="Y, мм",
        bgcolor="black",
        xaxis=dict(backgroundcolor="black", gridcolor="gray"),
        yaxis=dict(backgroundcolor="black", gridcolor="gray"),
        zaxis=dict(backgroundcolor="black", gridcolor="gray"),
    ),
    paper_bgcolor="black",
    font_color="white",
)
fig3d.write_html("pointcloud_3d.html")
print("3D сцена → pointcloud_3d.html  (открыть в браузере)")
print("\nГотово!")