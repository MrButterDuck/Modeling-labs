import cv2
import numpy as np
import glob
import os



CHESSBOARD_SIZE = (9, 6)      # количество внутренних углов
SQUARE_SIZE = 25.0            # размер клетки в мм 
IMAGES_PATH = "./calibration_images/*.jpg"   # путь к фото
OUTPUT_FILE = "camera_params.npz"           # файл для сохранения результатов

# Координаты углов в системе шахматной доски (Z=0, плоская доска)
# Например: (0,0,0), (25,0,0), (50,0,0) ... в мм
objp = np.zeros((CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHESSBOARD_SIZE[0],
                        0:CHESSBOARD_SIZE[1]].T.reshape(-1, 2)
objp *= SQUARE_SIZE

object_points = []   # 3D точки в реальном мире
image_points = []    # 2D точки на фотографиях

images = glob.glob(IMAGES_PATH)
if not images:
    print("Фото не найдены")
    exit(1)

print(f"Найдено фото: {len(images)}")
print(f"Размер доски: {CHESSBOARD_SIZE[0]}x{CHESSBOARD_SIZE[1]} углов")
print(f"Размер клетки: {SQUARE_SIZE} мм\n")

image_size = None
successful = 0

for fname in images:
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    if image_size is None:
        image_size = gray.shape[::-1]

    ret, corners = cv2.findChessboardCorners(gray, CHESSBOARD_SIZE, None)

    if ret:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

        object_points.append(objp)
        image_points.append(corners_refined)
        successful += 1
        print(f"{os.path.basename(fname)} — углы найдены")

        os.makedirs("./calibration_debug", exist_ok=True)
        vis = cv2.drawChessboardCorners(img.copy(), CHESSBOARD_SIZE, corners_refined, ret)
        out_path = f"./calibration_debug/{os.path.basename(fname)}"
        cv2.imwrite(out_path, vis)
    else:
        print(f"  ❌ {os.path.basename(fname)} — доска не найдена (измени ракурс/освещение)")

print(f"\nУспешно обработано: {successful}/{len(images)} фото")

if successful < 5:
    print("Нужно минимум 5 фото")
    exit(1)


ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
    object_points, image_points, image_size, None, None
)

print("РЕЗУЛЬТАТЫ КАЛИБРОВКИ")

print("Матрица камеры:")
print(np.round(camera_matrix, 2))
print(f"\n   fx = {camera_matrix[0,0]:.1f} px  (фокусное расстояние X)")
print(f"   fy = {camera_matrix[1,1]:.1f} px  (фокусное расстояние Y)")
print(f"   cx = {camera_matrix[0,2]:.1f} px  (центр изображения X)")
print(f"   cy = {camera_matrix[1,2]:.1f} px  (центр изображения Y)")

print("\nКоэффициенты дисторсии (Distortion Coefficients):")
print(np.round(dist_coeffs, 3))


total_error = 0.0
for i in range(len(object_points)):
    projected, _ = cv2.projectPoints(
        object_points[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs
    )
    error = cv2.norm(image_points[i], projected, cv2.NORM_L2) / len(projected)
    total_error += error

mean_error = total_error / len(object_points)
print(f"\nСредняя ошибка репроекции: {mean_error:.4f} пикселей")




# Пример коррекции дисторсии
sample_img = cv2.imread(images[0])
undistorted = cv2.undistort(sample_img, camera_matrix, dist_coeffs)

os.makedirs("./calibration_debug", exist_ok=True)
cv2.imwrite("./calibration_debug/original.jpg", sample_img)
cv2.imwrite("./calibration_debug/undistorted.jpg", undistorted)

