# -*- coding: UTF-8 -*-
#/***********************************************
# Copyright (c) 2019, ChangSha
# All rights reserved.
#
# @Filename: projct_points.py
# @Version：V1.0
# @Author: 
# @Description: ---
# @Create Time: 2026-04-11 05:04:49
# @Last Modified: 2026-04-11 05:04:49
#***********************************************
import numpy as np
import cv2

def project_points(points_3d, rvec, tvec, K, dist_coeffs=None):
    """
    手写版 projectPoints

    参数：
    points_3d: (N,3)
    rvec: (3,) Rodrigues
    tvec: (3,)
    K: 相机内参 (3x3)
    dist_coeffs: (k1,k2,p1,p2,k3)

    返回：
    points_2d: (N,2)
    """

    # 1. Rodrigues -> R
    R, _ = cv2.Rodrigues(rvec)

    # 2. 世界坐标 -> 相机坐标
    pts_cam = (R @ points_3d.T).T + tvec.reshape(1, 3)

    X = pts_cam[:, 0]
    Y = pts_cam[:, 1]
    Z = pts_cam[:, 2]

    # 3. 归一化
    x = X / Z
    y = Y / Z

    # 4. 畸变
    if dist_coeffs is not None:
        k1, k2, p1, p2, k3 = dist_coeffs
        r2 = x**2 + y**2
        r4 = r2**2
        r6 = r2**3

        x_dist = x * (1 + k1*r2 + k2*r4 + k3*r6) \
                 + 2*p1*x*y + p2*(r2 + 2*x**2)

        y_dist = y * (1 + k1*r2 + k2*r4 + k3*r6) \
                 + p1*(r2 + 2*y**2) + 2*p2*x*y
    else:
        x_dist = x
        y_dist = y

    # 5. 投影到像素
    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]

    u = fx * x_dist + cx
    v = fy * y_dist + cy

    return np.stack([u, v], axis=1)
# points_3d = np.array([
#     [0, 0, 5],
#     [1, 1, 5],
#     [-1, -1, 5]
# ], dtype=np.float32)
#
# rvec = np.array([0.1, 0.2, 0.3])
# tvec = np.array([0, 0, 0])
#
# K = np.array([
#     [500, 0, 320],
#     [0, 500, 240],
#     [0,   0,   1]
# ])
#
# dist = np.array([0.1, -0.05, 0.001, 0.001, 0.0])
#
# pts_2d = project_points(points_3d, rvec, tvec, K, dist)
# print(pts_2d)
import cv2
import numpy as np
import matplotlib.pyplot as plt

# 相机内参 (示例值)
# fx, fy: 焦距；cx, cy: 主点坐标
K = np.array([[800, 0, 640],
              [0, 800, 360],
              [0, 0, 1]], dtype=np.float32)

# 畸变系数 (示例值)
dist_coeffs = np.array([-0.2, 0.1, 0, 0], dtype=np.float32)

# 读取原图
original_image = cv2.imread('original_image.jpg')

# 获取图像的尺寸
height, width = original_image.shape[:2]

# 计算校正后的相机内参矩阵
new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(K, dist_coeffs, (width, height), 1, (width, height))

# 使用cv2.undistort()进行畸变校正
undistorted_image = cv2.undistort(original_image, K, dist_coeffs, None, new_camera_matrix)

# 转换为RGB格式，OpenCV默认是BGR格式
original_image_rgb = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
undistorted_image_rgb = cv2.cvtColor(undistorted_image, cv2.COLOR_BGR2RGB)

# 创建一个2x1的子图，用于显示两张图像
fig, axes = plt.subplots(1, 2, figsize=(12, 6))

# 显示原图和畸变校正后的图像
axes[0].imshow(original_image_rgb)
axes[0].set_title('Original Image')
axes[0].axis('off')  # 不显示坐标轴

axes[1].imshow(undistorted_image_rgb)
axes[1].set_title('Undistorted Image')
axes[1].axis('off')  # 不显示坐标轴

# 显示对比结果
plt.tight_layout()
plt.show()