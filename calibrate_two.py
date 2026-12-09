# -*- coding: UTF-8 -*-
#/***********************************************
# Copyright (c) 2019, ChangSha
# All rights reserved.
#
# @Filename: calibrate_two.py
# @Version：V1.0
# @Author: 
# @Description: ---
# @Create Time: 2025-12-26 16:24:15
# @Last Modified: 2025-12-26 16:24:15
#***********************************************/
# import numpy as np
# import cv2
# import re
# import numpy as np
# import cv2
# import os
# import matplotlib.pyplot as plt
# def load_corners(txt_path):
#     data = {}
#     current_image = None
#
#     with open(txt_path, "r") as f:
#         for line in f:
#             line = line.strip()
#             if line.startswith("Image:"):
#                 current_image = line.split("Image:")[1].strip()
#                 data[current_image] = []
#             elif line and current_image:
#                 x, y = map(float, line.split(","))
#                 data[current_image].append([x, y])
#
#     # 转成 numpy
#     for k in data:
#         data[k] = np.array(data[k], dtype=np.float32)
#
#     return data
# corners = load_corners("corners.txt")
# left_imgs = [
#    "192.168.1.207_0.jpg",
#    "192.168.1.207_1.jpg",
#    "192.168.1.207_2.jpg",
#    "192.168.1.207_3.jpg",
#    "192.168.1.207_4.jpg"
# ]
#
# right_imgs = [
#    "192.168.1.222_0.jpg",
#    "192.168.1.222_1.jpg",
#    "192.168.1.222_2.jpg",
#    "192.168.1.222_3.jpg",
#    "192.168.1.222_4.jpg"
# ]
# # left_imgs = [
# #     "1.192.168.1.210.jpg",
# # ]
# #
# # right_imgs = [
# #     "1.192.168.1.222.jpg",
# # ]
# imgpoints_left  = []
# imgpoints_right = []
#
# for l, r in zip(left_imgs, right_imgs):
#     imgpoints_left.append(corners[l])
#     imgpoints_right.append(corners[r])
# pattern_size = (9, 6)
# square_size_x = 20.0  # mm，自行改
# square_size_y = 30.0
# objp = np.zeros((pattern_size[0]*pattern_size[1], 3), np.float32)
# objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)
# #objp *= square_size
# objp[:, 0] *= square_size_x
# objp[:, 1] *= square_size_y
# #object_points = [objp] * 3  # 三副图像
#
# object_points = [objp] * 5  # 一副图像
# image_size = (1920, 1080)  # 必须是真实分辨率
#
# retL, mtxL, distL, _, _ = cv2.calibrateCamera(
#     object_points, imgpoints_left, image_size, None, None)
#
# retR, mtxR, distR, _, _ = cv2.calibrateCamera(
#     object_points, imgpoints_right, image_size, None, None)
#
# print("Left camera matrix:\n", mtxL)
# print("Right camera matrix:\n", mtxR)
#
# ret, mtxL, distL, mtxR, distR, R, T, E, F = cv2.stereoCalibrate(
#     object_points,
#     imgpoints_left,
#     imgpoints_right,
#     mtxL, distL,
#     mtxR, distR,
#     image_size,
#     flags=cv2.CALIB_FIX_INTRINSIC
# )



import numpy as np
import cv2
import re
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
   "192.168.1.201_0.jpg",
   "192.168.1.201_1.jpg",
   "192.168.1.201_2.jpg"
]
imgpoints_left  = []
imgpoints_right = []

for l, r in zip(left_imgs, right_imgs):
    imgpoints_left.append(corners[l])
    imgpoints_right.append(corners[r])
pattern_size = (9, 6)
square_size_x = 18.0  # mm，自行改
square_size_y = 36.0
objp = np.zeros((pattern_size[0]*pattern_size[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)
#objp *= square_size
objp[:, 0] *= square_size_x
objp[:, 1] *= square_size_y
object_points = [objp.copy() for _ in range(5)]
#print("object_points:", object_points)
image_size = (1920, 1080)  # 必须是真实分辨率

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
        imgpoints_gt   = imagePoints[i].reshape(-1, 2)

        # 每个角点误差
        errors = np.linalg.norm(imgpoints_gt - imgpoints_proj, axis=1)

        # RMS
        rms = np.sqrt(np.mean(errors**2))
        per_view_errors.append(rms)

    return per_view_errors

per_view_rms_errors = per_image_rms(object_points, imgpoints_left, rvecsL, tvecsL, mtxL, distL)

for idx, rms in enumerate(per_view_rms_errors):
    print(f"Image {idx+1:02d} RMS: {rms:.4f} px")
per_view_rms_errors = per_image_rms(object_points, imgpoints_right, rvecsR, tvecsR, mtxR, distR)
for idx, rms in enumerate(per_view_rms_errors):
    print(f"Image {idx+1:02d} RMS: {rms:.4f} px")
# 可以判断异常图
threshold = 0.5  # px
bad_images = [i for i, rms in enumerate(per_view_rms_errors) if rms > threshold]
print("Bad images:", bad_images)

print("Left camera matrix:\n", mtxL)
print("Right camera matrix:\n", mtxR)


# 获取新的相机矩阵（可选）
#new_camera_matrix = cv2.getOptimalNewCameraMatrix(camera_matrix, dist_coeffs, (width, height), 1)  # alpha=1 表示缩放图像以适应结果图像的尺寸

# 去畸变
#undistorted_img = cv2.undistort(img, camera_matrix, dist_coeffs, None, new_camera_matrix)






ret, mtxL, distL, mtxR, distR, R, T, E, F = cv2.stereoCalibrate(
    object_points[1:3],
    imgpoints_left[1:3],
    imgpoints_right[1:3],
    mtxL, distL,
    mtxR, distR,
    image_size,
    flags=cv2.CALIB_FIX_INTRINSIC
)
print("reproject err:\n",ret)
print("Rotation R:\n", R)
print("Translation T:\n", T)
print("Baseline (mm):", np.linalg.norm(T))

# 假设你的标定数据如下（你已有 mtxL, distL, mtxR, distR, R, T）
# 可视化棋盘格角点
def draw_corners(dir_path,img_paths, corners, window_name="Corners"):
    for img_path in img_paths:
        img = cv2.imread(os.path.join(dir_path,img_path))
        img_draw = img.copy()
        for pt in corners[img_path]:
            cv2.circle(img_draw, tuple(pt.astype(int)), 5, (0, 0, 255), -1)
        cv2.imshow(window_name, img_draw)
        cv2.waitKey(0)
    cv2.destroyAllWindows()

# 可视化内参矩阵
def print_camera_info(name, mtx, dist):
    print(f"{name} camera matrix:\n{mtx}")
    print(f"{name} distortion coefficients:\n{dist.ravel()}")

# 可视化立体标定结果
def print_stereo_info(R, T, E, F):
    print("Rotation between cameras R:\n", R)
    print("Translation between cameras T:\n", T)
    print("Essential matrix E:\n", E)
    print("Fundamental matrix F:\n", F)
    print("Baseline (mm):", np.linalg.norm(T))

# 绘制左右相机极线示意图
def draw_epilines(imgL_path, imgR_path, ptsL, ptsR, F):
    imgL = cv2.imread(imgL_path)
    imgR = cv2.imread(imgR_path)
    # 计算极线
    lines1 = cv2.computeCorrespondEpilines(ptsR.reshape(-1,1,2), 2, F)
    lines1 = lines1.reshape(-1,3)
    lines2 = cv2.computeCorrespondEpilines(ptsL.reshape(-1,1,2), 1, F)
    lines2 = lines2.reshape(-1,3)

    def draw_lines(img, lines, pts):
        img_color = img.copy()
        r, c, _ = img.shape
        draw_num = 3
        index = 0
        for rline, pt in zip(lines, pts):
            if index > draw_num:
                break
            index = index + 1
            color = tuple(np.random.randint(0,255,3).tolist())
            x0, y0 = map(int, [0, -rline[2]/rline[1] ])
            x1, y1 = map(int, [c, -(rline[2]+rline[0]*c)/rline[1] ])
            img_color = cv2.line(img_color, (x0,y0), (x1,y1), color,1)
            img_color = cv2.circle(img_color, tuple(pt.astype(int)),5,color,-1)
        return img_color

    imgL_lines = draw_lines(imgL, lines1, ptsL)
    imgR_lines = draw_lines(imgR, lines2, ptsR)

    cv2.imshow("Left Epilines", imgL_lines)
    cv2.imshow("Right Epilines", imgR_lines)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
# image_paths_left = ['1.192.168.1.210.jpg', '2.192.168.1.210.jpg', '3.192.168.1.210.jpg']
# # 手动设置每张图片的四个点坐标
#
# image_paths_right = ['1.192.168.1.222.jpg', '2.192.168.1.222.jpg', '3.192.168.1.222.jpg']
# 可视化
print_camera_info("Left", mtxL, distL)
print_camera_info("Right", mtxR, distR)
print_stereo_info(R, T, E, F)
#draw_corners("left",image_paths_left, corners, "Left Corners")
#draw_corners("right",image_paths_right, corners, "Right Corners")
draw_epilines(f"lefts/{left_imgs[0]}", f"rights/{right_imgs[0]}", imgpoints_left[0], imgpoints_right[0], F)







img1 = cv2.imread(f"lefts/{left_imgs[0]}",0)
img2 = cv2.imread(f"rights/{right_imgs[0]}",0)
pts1 = np.int32(imgpoints_left[0])
pts2 = np.int32(imgpoints_right[0])
# F为基本矩阵、mask是返回基本矩阵的值：没有找到矩阵，返回0，找到一个矩阵返回1，多个矩阵返回3
F1, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_LMEDS)
print(F1)
# 只选择有效数据
pts1 = pts1[mask.ravel() == 1]
pts2 = pts2[mask.ravel() == 1]

def drawlines(img1, img2, lines, pts1, pts2):
    """
    绘制图像极线
    :param img1:
    :param img2:
    :param lines:
    :param pts1:
    :param pts2:
    :return:
    """
    r, c = img1.shape
    img1 = cv2.cvtColor(img1, cv2.COLOR_GRAY2BGR)
    img2 = cv2.cvtColor(img2, cv2.COLOR_GRAY2BGR)
    index = 0
    sum_index = 3
    for r, pt1, pt2 in zip(lines, pts1, pts2):
        if index > sum_index:
            break
        index = index + 1
        color = tuple(np.random.randint(0, 255, 3).tolist())
        x0, y0 = map(int, [0, -r[2] / r[1]])
        x1, y1 = map(int, [c, -(r[2] + r[0] * c) / r[1]])

        img1 = cv2.line(img1, (x0, y0), (x1, y1), color, 1)
        img1 = cv2.circle(img1, tuple(pt1), 5, color, -1)
        img2 = cv2.circle(img2, tuple(pt2), 5, color, -1)
    return img1, img2

# 在右图（第二图）中找到与点相对应的极线，并在左图上画出它的线。
lines1 = cv2.computeCorrespondEpilines(pts2.reshape(-1, 1, 2), 2, F)
lines1 = lines1.reshape(-1, 3)
img5, img6 = drawlines(img1, img2, lines1, pts1, pts2)
# 找到与左图像（第一个图像）中的点对应的极线，以及在右图上画线
lines2 = cv2.computeCorrespondEpilines(pts1.reshape(-1, 1, 2), 1, F)
lines2 = lines2.reshape(-1, 3)
img3, img4 = drawlines(img2, img1, lines2, pts2, pts1)
plt.subplot(121), plt.imshow(img5)
plt.subplot(122), plt.imshow(img3)
#
#print("Rotation R:\n", R)
#print("Translation T:\n", T)
#print("Baseline (mm):", np.linalg.norm(T))
#
## 假设你的标定数据如下（你已有 mtxL, distL, mtxR, distR, R, T）
## 可视化棋盘格角点
#def draw_corners(dir_path,img_paths, corners, window_name="Corners"):
#    for img_path in img_paths:
#        img = cv2.imread(os.path.join(dir_path,img_path))
#        img_draw = img.copy()
#        for pt in corners[img_path]:
#            cv2.circle(img_draw, tuple(pt.astype(int)), 5, (0, 0, 255), -1)
#        cv2.imshow(window_name, img_draw)
#        cv2.waitKey(0)
#    cv2.destroyAllWindows()
#
## 可视化内参矩阵
#def print_camera_info(name, mtx, dist):
#    print(f"{name} camera matrix:\n{mtx}")
#    print(f"{name} distortion coefficients:\n{dist.ravel()}")
#
## 可视化立体标定结果
#def print_stereo_info(R, T, E, F):
#    print("Rotation between cameras R:\n", R)
#    print("Translation between cameras T:\n", T)
#    print("Essential matrix E:\n", E)
#    print("Fundamental matrix F:\n", F)
#    print("Baseline (mm):", np.linalg.norm(T))
#
## 绘制左右相机极线示意图
#def draw_epilines(imgL_path, imgR_path, ptsL, ptsR, F):
#    imgL = cv2.imread(imgL_path)
#    imgR = cv2.imread(imgR_path)
#    # 计算极线
#    lines1 = cv2.computeCorrespondEpilines(ptsR.reshape(-1,1,2), 2, F)
#    print("lines1:",lines1[0])
#    print("poinst1:",ptsR[0])
#    lines1 = lines1.reshape(-1,3)
#    lines2 = cv2.computeCorrespondEpilines(ptsL.reshape(-1,1,2), 1, F)
#    lines2 = lines2.reshape(-1,3)
#
#    def draw_lines(img, lines, pts):
#        img_color = img.copy()
#        r, c, _ = img.shape
#        draw_num = 3
#        index = 0
#        for rline, pt in zip(lines, pts):
#            if index > draw_num:
#                break
#            index = index + 1
#            color = tuple(np.random.randint(0,255,3).tolist())
#            x0, y0 = map(int, [0, -rline[2]/rline[1] ])
#            x1, y1 = map(int, [c, -(rline[2]+rline[0]*c)/rline[1] ])
#            print(f"{x0},{x1},{y0},{y1}")
#            img_color = cv2.line(img_color, (x0,y0), (x1,y1), color,1)
#            img_color = cv2.circle(img_color, tuple(pt.astype(int)),5,color,-1)
#        return img_color
#
#    imgL_lines = draw_lines(imgL, lines1, ptsL)
#    imgR_lines = draw_lines(imgR, lines2, ptsR)
#
#    #cv2.imshow("Left Epilines", imgL_lines)
#    #cv2.imshow("Right Epilines", imgR_lines)
#    #cv2.waitKey(0)
#    #cv2.destroyAllWindows()
#image_paths_left = ['1.192.168.1.210.jpg', '2.192.168.1.210.jpg', '3.192.168.1.210.jpg']
## 手动设置每张图片的四个点坐标
#
#image_paths_right = ['1.192.168.1.222.jpg', '2.192.168.1.222.jpg', '3.192.168.1.222.jpg']
## 可视化
#print_camera_info("Left", mtxL, distL)
#print_camera_info("Right", mtxR, distR)
#print_stereo_info(R, T, E, F)
##draw_corners("left",image_paths_left, corners, "Left Corners")
##draw_corners("right",image_paths_right, corners, "Right Corners")
#draw_epilines(f"left/{image_paths_left[0]}", f"right/{image_paths_right[0]}", np.int32(imgpoints_left[0]), np.int32(imgpoints_right[0]), F)
#img1 = cv2.imread(f"left/{image_paths_left[0]}",0)
#img2 = cv2.imread(f"right/{image_paths_right[0]}",0)
#pts1 = np.int32(imgpoints_left[0])
#pts2 = np.int32(imgpoints_right[0])
## F为基本矩阵、mask是返回基本矩阵的值：没有找到矩阵，返回0，找到一个矩阵返回1，多个矩阵返回3
#F1, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_LMEDS)
#print("F recomput",F1)
## 只选择有效数据
##pts1 = pts1[mask.ravel() == 1]
##pts2 = pts2[mask.ravel() == 1]
#
#
#def drawlines(img1, img2, lines, pts1, pts2):
#    """
#    绘制图像极线
#    :param img1:
#    :param img2:
#    :param lines:
#    :param pts1:
#    :param pts2:
#    :return:
#    """
#    r, c = img1.shape
#    img1 = cv2.cvtColor(img1, cv2.COLOR_GRAY2BGR)
#    img2 = cv2.cvtColor(img2, cv2.COLOR_GRAY2BGR)
#    index = 0
#    sum_index = 3
#    for r, pt1, pt2 in zip(lines, pts1, pts2):
#        if index > sum_index:
#            break
#        index = index + 1
#        color = tuple(np.random.randint(0, 255, 3).tolist())
#        x0, y0 = map(int, [0, -r[2] / r[1]])
#        x1, y1 = map(int, [c, -(r[2] + r[0] * c) / r[1]])
#        print(f"{x0},{x1},{y0},{y1}")
#        img1 = cv2.line(img1, (x0, y0), (x1, y1), color, 1)
#        img1 = cv2.circle(img1, tuple(pt1), 5, color, -1)
#        img2 = cv2.circle(img2, tuple(pt2), 5, color, -1)
#    return img1, img2
#
#
## 在右图（第二图）中找到与点相对应的极线，并在左图上画出它的线。
#lines1 = cv2.computeCorrespondEpilines(pts2.reshape(-1, 1, 2), 2, F)
#print(pts2[0])
#print(lines1[0])
#lines1 = lines1.reshape(-1, 3)
#img5, img6 = drawlines(img1, img2, lines1, pts1, pts2)
## 找到与左图像（第一个图像）中的点对应的极线，以及在右图上画线
#lines2 = cv2.computeCorrespondEpilines(pts1.reshape(-1, 1, 2), 1, F)
#lines2 = lines2.reshape(-1, 3)
#img3, img4 = drawlines(img2, img1, lines2, pts2, pts1)
#plt.subplot(121), plt.imshow(img5)
#plt.subplot(122), plt.imshow(img3)
#plt.show()
