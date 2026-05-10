
import os
import cv2
import math
import zipfile
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import median_filter


LEFT_IMAGE_PATH = "3d_rec/frame_00290_0.bmp"
RIGHT_IMAGE_PATH = "3d_rec/frame_00290_1.bmp"

OUTPUT_DIR = "stereo_results"

# Параметры
BASELINE_MM = 300.0                 # Расстояние между камерами по X, мм
FOCAL_LENGTH_MM = 10.0              # Фокусное расстояние, мм
PIXEL_SIZE_MM = 0.015555            # Размер пикселя, мм
SENSOR_WIDTH_MM = 18.67
SENSOR_HEIGHT_MM = 14.0
VERTICAL_FOV_DEG = 70.0

PAIR_PREVIEW_NAME = "stereo_pair_preview.png"
SIFT_MATCHES_NAME = "sift_matches.png"
DISPARITY_NAME = "disparity_map.png"
DEPTH_NAME = "depth_map_object.png"
MASK_NAME = "object_mask.png"
POINTCLOUD_PREVIEW_NAME = "pointcloud_preview.png"
PLY_NAME = "stereo_reconstruction_pointcloud.ply"
STL_NAME = "stereo_reconstruction_surface.stl"
SUMMARY_NAME = "reconstruction_summary.txt"
ZIP_NAME = "stereo_reconstruction_results.zip"


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_image(path: str, image_rgb: np.ndarray, cmap=None):
    plt.figure(figsize=(10, 7))
    if cmap is None:
        plt.imshow(image_rgb)
    else:
        plt.imshow(image_rgb, cmap=cmap)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0)
    plt.close()


def normalize_for_view(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)

    valid = np.isfinite(arr)
    if not np.any(valid):
        return np.zeros_like(arr, dtype=np.uint8)

    vmin = np.percentile(arr[valid], 2)
    vmax = np.percentile(arr[valid], 98)

    if vmax <= vmin:
        vmax = vmin + 1.0

    out = np.zeros_like(arr, dtype=np.float32)
    out[valid] = (arr[valid] - vmin) / (vmax - vmin)

    out = np.clip(out, 0, 1)

    out[~valid] = 0.0

    return (out * 255).astype(np.uint8)


def write_ply(path: str, points: np.ndarray, colors: np.ndarray = None):
    n = len(points)
    with open(path, "w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {n}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")

        has_color = colors is not None and len(colors) == n
        if has_color:
            f.write("property uchar red\n")
            f.write("property uchar green\n")
            f.write("property uchar blue\n")

        f.write("end_header\n")

        if has_color:
            for p, c in zip(points, colors):
                f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {int(c[0])} {int(c[1])} {int(c[2])}\n")
        else:
            for p in points:
                f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")


def triangle_normal(v1, v2, v3):
    a = v2 - v1
    b = v3 - v1
    n = np.cross(a, b)
    norm = np.linalg.norm(n)
    if norm == 0:
        return np.array([0.0, 0.0, 0.0], dtype=np.float64)
    return n / norm


def write_ascii_stl(path: str, triangles: list, solid_name: str = "surface"):
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"solid {solid_name}\n")
        for tri in triangles:
            v1, v2, v3 = tri
            n = triangle_normal(v1, v2, v3)
            f.write(f"  facet normal {n[0]:.6e} {n[1]:.6e} {n[2]:.6e}\n")
            f.write("    outer loop\n")
            f.write(f"      vertex {v1[0]:.6e} {v1[1]:.6e} {v1[2]:.6e}\n")
            f.write(f"      vertex {v2[0]:.6e} {v2[1]:.6e} {v2[2]:.6e}\n")
            f.write(f"      vertex {v3[0]:.6e} {v3[1]:.6e} {v3[2]:.6e}\n")
            f.write("    endloop\n")
            f.write("  endfacet\n")
        f.write(f"endsolid {solid_name}\n")


def build_surface_triangles(xyz_grid: np.ndarray, valid_mask: np.ndarray,
                            max_depth_jump_mm: float = 300.0):
    h, w = valid_mask.shape
    triangles = []

    for y in range(h - 1):
        for x in range(w - 1):
            pts_ok = [
                valid_mask[y, x],
                valid_mask[y, x + 1],
                valid_mask[y + 1, x],
                valid_mask[y + 1, x + 1]
            ]

            if not any(pts_ok):
                continue

            p00 = xyz_grid[y, x]
            p10 = xyz_grid[y, x + 1]
            p01 = xyz_grid[y + 1, x]
            p11 = xyz_grid[y + 1, x + 1]

            if valid_mask[y, x] and valid_mask[y, x + 1] and valid_mask[y + 1, x]:
                zvals = np.array([p00[2], p10[2], p01[2]])
                if np.max(zvals) - np.min(zvals) < max_depth_jump_mm:
                    triangles.append([p00, p10, p01])

            if valid_mask[y, x + 1] and valid_mask[y + 1, x + 1] and valid_mask[y + 1, x]:
                zvals = np.array([p10[2], p11[2], p01[2]])
                if np.max(zvals) - np.min(zvals) < max_depth_jump_mm:
                    triangles.append([p10, p11, p01])

    return triangles


def create_zip(zip_path: str, files: list):
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for file_path in files:
            if os.path.isfile(file_path):
                zf.write(file_path, arcname=os.path.basename(file_path))


def make_object_mask(valid_depth_mask: np.ndarray, left_gray: np.ndarray) -> np.ndarray:
    mask = valid_depth_mask.astype(np.uint8) * 255

    kernel = np.ones((7, 7), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    h, w = mask.shape
    center_mask = np.zeros_like(mask)
    x1 = int(w * 0.15)
    x2 = int(w * 0.85)
    y1 = int(h * 0.10)
    y2 = int(h * 0.95)
    center_mask[y1:y2, x1:x2] = 255
    mask = cv2.bitwise_and(mask, center_mask)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return mask.astype(bool)

    largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    mask = (labels == largest_label).astype(np.uint8) * 255

    kernel2 = np.ones((9, 9), np.uint8)
    mask = cv2.dilate(mask, kernel2, iterations=1)

    return mask.astype(bool)

def main():
    ensure_dir(OUTPUT_DIR)

    pair_preview_path = os.path.join(OUTPUT_DIR, PAIR_PREVIEW_NAME)
    sift_matches_path = os.path.join(OUTPUT_DIR, SIFT_MATCHES_NAME)
    disparity_path = os.path.join(OUTPUT_DIR, DISPARITY_NAME)
    depth_path = os.path.join(OUTPUT_DIR, DEPTH_NAME)
    mask_path = os.path.join(OUTPUT_DIR, MASK_NAME)
    pointcloud_preview_path = os.path.join(OUTPUT_DIR, POINTCLOUD_PREVIEW_NAME)
    ply_path = os.path.join(OUTPUT_DIR, PLY_NAME)
    stl_path = os.path.join(OUTPUT_DIR, STL_NAME)
    summary_path = os.path.join(OUTPUT_DIR, SUMMARY_NAME)
    zip_path = os.path.join(OUTPUT_DIR, ZIP_NAME)

    left_bgr = cv2.imread(LEFT_IMAGE_PATH, cv2.IMREAD_COLOR)
    right_bgr = cv2.imread(RIGHT_IMAGE_PATH, cv2.IMREAD_COLOR)

    if left_bgr is None:
        raise FileNotFoundError(f"Не удалось открыть левое изображение: {LEFT_IMAGE_PATH}")
    if right_bgr is None:
        raise FileNotFoundError(f"Не удалось открыть правое изображение: {RIGHT_IMAGE_PATH}")

    left_rgb = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2RGB)
    right_rgb = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2RGB)

    left_gray = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
    right_gray = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY)

    h, w = left_gray.shape
    fig = plt.figure(figsize=(14, 6))
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.imshow(left_rgb)
    ax1.set_title("Левое изображение")
    ax1.axis("off")

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.imshow(right_rgb)
    ax2.set_title("Правое изображение")
    ax2.axis("off")

    plt.tight_layout()
    plt.savefig(pair_preview_path, dpi=200, bbox_inches="tight")
    plt.close()

    if not hasattr(cv2, "SIFT_create"):
        raise RuntimeError(
            "отсутствует SIFT_create. "
        )

    sift = cv2.SIFT_create(nfeatures=2500)
    kp1, des1 = sift.detectAndCompute(left_gray, None)
    kp2, des2 = sift.detectAndCompute(right_gray, None)

    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    knn_matches = bf.knnMatch(des1, des2, k=2)

    good_matches = []
    for pair in knn_matches:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < 0.75 * n.distance:
            good_matches.append(m)

    inlier_matches = []
    pts1 = []
    pts2 = []

    if len(good_matches) >= 8:
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

        F, mask_f = cv2.findFundamentalMat(src_pts, dst_pts, cv2.FM_RANSAC, 1.0, 0.99)
        if mask_f is not None:
            mask_f = mask_f.ravel().astype(bool)
            inlier_matches = [m for m, ok in zip(good_matches, mask_f) if ok]
            pts1 = np.float32([kp1[m.queryIdx].pt for m in inlier_matches])
            pts2 = np.float32([kp2[m.trainIdx].pt for m in inlier_matches])
        else:
            inlier_matches = good_matches
            pts1 = np.float32([kp1[m.queryIdx].pt for m in inlier_matches])
            pts2 = np.float32([kp2[m.trainIdx].pt for m in inlier_matches])
    else:
        inlier_matches = good_matches
        pts1 = np.float32([kp1[m.queryIdx].pt for m in inlier_matches]) if good_matches else np.empty((0, 2))
        pts2 = np.float32([kp2[m.trainIdx].pt for m in inlier_matches]) if good_matches else np.empty((0, 2))

    matches_vis = cv2.drawMatches(
        left_bgr, kp1, right_bgr, kp2,
        inlier_matches[:200], None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )
    matches_vis_rgb = cv2.cvtColor(matches_vis, cv2.COLOR_BGR2RGB)
    save_image(sift_matches_path, matches_vis_rgb)

    # Диспаратность методом плотного стерео
    block_size = 7
    num_disparities = 16 * 12
    min_disparity = 0

    stereo = cv2.StereoSGBM_create(
        minDisparity=min_disparity,
        numDisparities=num_disparities,
        blockSize=block_size,
        P1=8 * 3 * block_size * block_size,
        P2=32 * 3 * block_size * block_size,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=80,
        speckleRange=2,
        preFilterCap=63,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
    )

    disparity_raw = stereo.compute(left_gray, right_gray).astype(np.float32) / 16.0

    disparity = disparity_raw.copy()
    disparity[disparity <= 0.5] = np.nan

    disp_for_filter = disparity.copy()
    disp_for_filter[np.isnan(disp_for_filter)] = 0
    disp_filtered = median_filter(disp_for_filter, size=3)
    disp_filtered[disp_filtered <= 0.5] = np.nan
    disparity = disp_filtered

    disparity_vis = normalize_for_view(disparity)
    save_image(disparity_path, disparity_vis, cmap="plasma")

    # Карта глубины

    focal_length_px = FOCAL_LENGTH_MM / PIXEL_SIZE_MM
    depth_mm = (focal_length_px * BASELINE_MM) / disparity
    valid_depth = np.isfinite(depth_mm) & (depth_mm > 500) & (depth_mm < 50000)

    object_mask = make_object_mask(valid_depth, left_gray)

    object_depth = depth_mm.copy()
    object_depth[~object_mask] = np.nan

    depth_vis = normalize_for_view(object_depth)
    save_image(depth_path, depth_vis, cmap="viridis")

    mask_vis = (object_mask.astype(np.uint8) * 255)
    save_image(mask_path, mask_vis, cmap="gray")

    # Построение облака 3D-точек

    cx = w / 2.0
    cy = h / 2.0

    u_coords, v_coords = np.meshgrid(np.arange(w), np.arange(h))

    z = object_depth
    x = (u_coords - cx) * z / focal_length_px
    y = (v_coords - cy) * z / focal_length_px

    valid_points_mask = np.isfinite(z) & object_mask
    points = np.stack([x[valid_points_mask], y[valid_points_mask], z[valid_points_mask]], axis=1)

    colors = left_rgb[valid_points_mask]

    write_ply(ply_path, points, colors)

    sample_count = min(15000, len(points))
    if sample_count > 0:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(points), size=sample_count, replace=False)
        p_sample = points[idx]
        c_sample = colors[idx] / 255.0

        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(
            p_sample[:, 0], p_sample[:, 1], p_sample[:, 2],
            c=c_sample, s=1
        )
        ax.set_title("Предпросмотр облака 3D-точек")
        ax.set_xlabel("X, мм")
        ax.set_ylabel("Y, мм")
        ax.set_zlabel("Z, мм")
        ax.view_init(elev=18, azim=-70)
        plt.tight_layout()
        plt.savefig(pointcloud_preview_path, dpi=200)
        plt.close()
    else:
        plt.figure(figsize=(8, 6))
        plt.text(0.5, 0.5, "Нет точек для визуализации", ha="center", va="center")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(pointcloud_preview_path, dpi=200)
        plt.close()

    xyz_grid = np.dstack([x, y, z])
    triangles = build_surface_triangles(
        xyz_grid=xyz_grid,
        valid_mask=valid_points_mask,
        max_depth_jump_mm=500.0
    )

    write_ascii_stl(stl_path, triangles, solid_name="stereo_surface")

    good_matches_count = len(good_matches)
    inlier_matches_count = len(inlier_matches)
    point_count = len(points)
    triangle_count = len(triangles)

    median_depth = float(np.nanmedian(object_depth)) if np.any(np.isfinite(object_depth)) else float("nan")
    min_depth = float(np.nanmin(object_depth)) if np.any(np.isfinite(object_depth)) else float("nan")
    max_depth = float(np.nanmax(object_depth)) if np.any(np.isfinite(object_depth)) else float("nan")

    summary_text = f"""3D-реконструкция по стереопаре

Исходные параметры:
- Размер изображения: {w} x {h} px
- База между камерами: {BASELINE_MM} мм
- Фокусное расстояние: {FOCAL_LENGTH_MM} мм
- Размер пикселя: {PIXEL_SIZE_MM} мм
- Фокусное расстояние в пикселях: {focal_length_px:.4f} px
- Размер матрицы: {SENSOR_WIDTH_MM} x {SENSOR_HEIGHT_MM} мм
- Угол вертикального раскрыва: {VERTICAL_FOV_DEG} град

Результаты SIFT:
- Ключевых точек на левом изображении: {len(kp1)}
- Ключевых точек на правом изображении: {len(kp2)}
- Хороших соответствий после ratio test: {good_matches_count}
- Устойчивых соответствий после RANSAC: {inlier_matches_count}

Результаты плотного стерео:
- Валидных 3D-точек: {point_count}
- Треугольников в STL-модели: {triangle_count}

Оценка глубины:
- Минимальная глубина: {min_depth:.2f} мм
- Медианная глубина: {median_depth:.2f} мм
- Максимальная глубина: {max_depth:.2f} мм

Сформированные файлы:
- {PAIR_PREVIEW_NAME}
- {SIFT_MATCHES_NAME}
- {DISPARITY_NAME}
- {DEPTH_NAME}
- {MASK_NAME}
- {POINTCLOUD_PREVIEW_NAME}
- {PLY_NAME}
- {STL_NAME}
"""

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary_text)

    files_to_zip = [
        pair_preview_path,
        sift_matches_path,
        disparity_path,
        depth_path,
        mask_path,
        pointcloud_preview_path,
        ply_path,
        stl_path,
        summary_path
    ]
    create_zip(zip_path, files_to_zip)

    print()
    print("Сформированные файлы:")
    for p in files_to_zip + [zip_path]:
        print(" -", os.path.abspath(p))
    print()
    print("Краткая сводка:")
    print(summary_text)


if __name__ == "__main__":
    main()