import numpy as np
import cv2
import os
import matplotlib.pyplot as plt


def load_corners(txt_path):
    data = {}
    current_image = None

    with open(txt_path, "r") as f:
        for line in f:
            line = line.strip()
            if line.startswith("Image:"):
                current_image = line.split("Image:")[1].strip()
                data[current_image] = []
            elif line and current_image:
                x, y = map(float, line.split(","))
                data[current_image].append([x, y])

    # 转成 numpy
    for k in data:
        data[k] = np.array(data[k], dtype=np.float32)

    return data


corners = load_corners("corners.txt")

left_imgs = [
    "192.168.1.201_0.jpg",
    "192.168.1.201_1.jpg",
    "192.168.1.201_2.jpg"
]

right_imgs = [
    "192.168.1.204_0.jpg",
    "192.168.1.204_1.jpg",
    "192.168.1.204_2.jpg"
]

imgpoints_left = []
imgpoints_right = []

for l, r in zip(left_imgs, right_imgs):
    imgpoints_left.append(corners[l])
    imgpoints_right.append(corners[r])

pattern_size = (9, 6)
square_size_x = 18.0  # mm
square_size_y = 36.0

# 创建单组对象点
objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)
objp[:, 0] *= square_size_x
objp[:, 1] *= square_size_y

# 创建与图像数量相同的对象点列表（3组）
num_images = len(imgpoints_left)
object_points = [objp.copy() for _ in range(num_images)]

print(f"图像数量: {num_images}")
print(f"对象点数量: {len(object_points)}")
print(f"左图像点数量: {len(imgpoints_left)}")
print(f"右图像点数量: {len(imgpoints_right)}")

image_size = (1920, 1080)

# 单目标定
retL, mtxL, distL, rvecsL, tvecsL = cv2.calibrateCamera(
    object_points, imgpoints_left, image_size, None, None)

retR, mtxR, distR, rvecsR, tvecsR = cv2.calibrateCamera(
    object_points, imgpoints_right, image_size, None, None)


def per_image_rms(objectPoints, imagePoints, rvecs, tvecs, K, dist):
    """
    计算每张图的 RMS 重投影误差
    """
    per_view_errors = []

    for i in range(len(objectPoints)):
        # 投影 3D 点到像素平面
        imgpoints_proj, _ = cv2.projectPoints(
            objectPoints[i], rvecs[i], tvecs[i], K, dist
        )

        imgpoints_proj = imgpoints_proj.reshape(-1, 2)
        imgpoints_gt = imagePoints[i].reshape(-1, 2)

        # 每个角点误差
        errors = np.linalg.norm(imgpoints_gt - imgpoints_proj, axis=1)

        # RMS
        rms = np.sqrt(np.mean(errors ** 2))
        per_view_errors.append(rms)

    return per_view_errors


# 左相机重投影误差
print("\n=== 左相机重投影误差 ===")
per_view_rms_errors_left = per_image_rms(object_points, imgpoints_left, rvecsL, tvecsL, mtxL, distL)
for idx, rms in enumerate(per_view_rms_errors_left):
    print(f"左图像 {idx + 1:02d} RMS: {rms:.4f} px")

# 右相机重投影误差
print("\n=== 右相机重投影误差 ===")
per_view_rms_errors_right = per_image_rms(object_points, imgpoints_right, rvecsR, tvecsR, mtxR, distR)
for idx, rms in enumerate(per_view_rms_errors_right):
    print(f"右图像 {idx + 1:02d} RMS: {rms:.4f} px")

# 判断异常图
threshold = 0.5  # px
bad_images_left = [i for i, rms in enumerate(per_view_rms_errors_left) if rms > threshold]
bad_images_right = [i for i, rms in enumerate(per_view_rms_errors_right) if rms > threshold]
print(f"\n左相机异常图像索引: {bad_images_left}")
print(f"右相机异常图像索引: {bad_images_right}")

print("\n左相机内参矩阵:")
print(mtxL)
print("\n右相机内参矩阵:")
print(mtxR)

# 立体标定 - 使用全部图像
print("\n=== 立体标定 ===")
ret, mtxL, distL, mtxR, distR, R, T, E, F = cv2.stereoCalibrate(
    object_points,  # 使用全部对象点
    imgpoints_left,  # 使用全部左图像点
    imgpoints_right,  # 使用全部右图像点
    mtxL, distL,
    mtxR, distR,
    image_size,
    flags=cv2.CALIB_FIX_INTRINSIC
)

print(f"立体标定重投影误差: {ret}")
print("\n旋转矩阵 R:")
print(R)
print("\n平移向量 T:")
print(T)
print(f"\n基线长度 (mm): {np.linalg.norm(T)}")


# 剩下的代码保持不变...
# 可视化棋盘格角点
def draw_corners(dir_path, img_paths, corners, window_name="Corners"):
    for img_path in img_paths:
        img = cv2.imread(os.path.join(dir_path, img_path))
        if img is None:
            print(f"无法读取图像: {img_path}")
            continue
        img_draw = img.copy()
        for pt in corners[img_path]:
            cv2.circle(img_draw, tuple(pt.astype(int)), 5, (0, 0, 255), -1)
        cv2.imshow(window_name, img_draw)
        cv2.waitKey(0)
    cv2.destroyAllWindows()


# 可视化内参矩阵
def print_camera_info(name, mtx, dist):
    print(f"\n{name}相机内参矩阵:")
    print(mtx)
    print(f"{name}相机畸变系数:")
    print(dist.ravel())


# 可视化立体标定结果
def print_stereo_info(R, T, E, F):
    print("\n旋转矩阵 R:")
    print(R)
    print("\n平移向量 T:")
    print(T)
    print("\n本质矩阵 E:")
    print(E)
    print("\n基础矩阵 F:")
    print(F)
    print(f"\n基线长度 (mm): {np.linalg.norm(T)}")


# 绘制左右相机极线示意图
def draw_epilines(imgL_path, imgR_path, ptsL, ptsR, F):
    imgL = cv2.imread(imgL_path)
    imgR = cv2.imread(imgR_path)

    if imgL is None or imgR is None:
        print(f"无法读取图像: {imgL_path} 或 {imgR_path}")
        return

    # 计算极线
    lines1 = cv2.computeCorrespondEpilines(ptsR.reshape(-1, 1, 2), 2, F)
    lines1 = lines1.reshape(-1, 3)
    lines2 = cv2.computeCorrespondEpilines(ptsL.reshape(-1, 1, 2), 1, F)
    lines2 = lines2.reshape(-1, 3)

    def draw_lines(img, lines, pts):
        img_color = img.copy()
        r, c, _ = img.shape
        draw_num = 3
        index = 0
        for rline, pt in zip(lines, pts):
            if index > draw_num:
                break
            index = index + 1
            color = tuple(np.random.randint(0, 255, 3).tolist())
            x0, y0 = map(int, [0, -rline[2] / rline[1]])
            x1, y1 = map(int, [c, -(rline[2] + rline[0] * c) / rline[1]])
            img_color = cv2.line(img_color, (x0, y0), (x1, y1), color, 1)
            img_color = cv2.circle(img_color, tuple(pt.astype(int)), 5, color, -1)
        return img_color

    imgL_lines = draw_lines(imgL, lines1, ptsL)
    imgR_lines = draw_lines(imgR, lines2, ptsR)

    cv2.imshow("左相机极线", imgL_lines)
    cv2.imshow("右相机极线", imgR_lines)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# 打印相机信息
print_camera_info("左", mtxL, distL)
print_camera_info("右", mtxR, distR)
print_stereo_info(R, T, E, F)

# 绘制极线
if len(imgpoints_left) > 0 and len(imgpoints_right) > 0:
    # 检查文件路径
    left_img_path = f"lefts/{left_imgs[0]}"
    right_img_path = f"rights/{right_imgs[0]}"

    print(f"\n尝试读取图像:")
    print(f"左图像路径: {left_img_path}")
    print(f"右图像路径: {right_img_path}")

    draw_epilines(left_img_path, right_img_path, imgpoints_left[0], imgpoints_right[0], F)