# -*- coding: UTF-8 -*-
#/***********************************************
# Copyright (c) 2019, ChangSha
# All rights reserved.
#
# @Filename: click-out-point.py
# @Version：V1.0
# @Author: 
# @Description: ---给的是文件夹 点击四个点自动处理下一张图片
# @Create Time: 2025-12-26 15:17:14
# @Last Modified: 2025-12-26 15:17:14
#***********************************************/
import cv2
import glob
import os

# 图片文件夹路径
img_folder = "lefts"
img_paths = sorted(glob.glob(os.path.join(img_folder, "*.jpg")))
if not img_paths:
    raise ValueError("没有找到图片，请检查文件夹路径！")

# 存储所有图片的点击坐标
all_points = {}

# 当前点击点列表
row_points = []

# 鼠标回调函数
def mouse_callback(event, x, y, flags, param):
    global row_points
    if event == cv2.EVENT_LBUTTONDOWN:
        row_points.append((x, y))
        img_display = param.copy()
        cv2.circle(img_display, (x, y), 5, (0, 0, 255), -1)
        cv2.putText(img_display, str(len(row_points)), (x+5, y-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
        cv2.imshow("Image", img_display)

# 遍历所有图片
for img_path in img_paths:
    img = cv2.imread(img_path)
    if img is None:
        print(f"无法读取图片: {img_path}")
        continue

    row_points = []
    cv2.namedWindow("Image")
    cv2.setMouseCallback("Image", mouse_callback, param=img)

    print(f"\n请点击图片 {os.path.basename(img_path)} 的 4 个点")

    while True:
        cv2.imshow("Image", img)
        key = cv2.waitKey(1) & 0xFF

        # 如果点击完成4个点，自动切换到下一张
        if len(row_points) == 4:
            all_points[os.path.basename(img_path)] = row_points
            print(f"已记录 {img_path} 的 4 个点: {row_points}")
            break

        # 按 'q' 可以提前退出整个程序
        if key == ord('q'):
            print("提前退出")
            cv2.destroyAllWindows()
            exit()

cv2.destroyAllWindows()

# 保存所有点到文件
with open(f"{img_folder}/all_points.txt", "w") as f:
    for img_name, points in all_points.items():
        f.write(f"{img_name}: [" + ", ".join([f"({x},{y})" for x, y in points]) + "]\n")

print("\n所有图片的坐标已保存到 all_points.txt")

