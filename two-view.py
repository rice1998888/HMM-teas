# -*- coding: UTF-8 -*-
#/***********************************************
# Copyright (c) 2019, ChangSha
# All rights reserved.
#
# @Filename: two-view.py
# @Version：V1.0
# @Author: 
# @Description: ---
# @Create Time: 2025-12-23 16:57:07
# @Last Modified: 2025-12-23 16:57:07
#***********************************************/
import pycolmap

pycolmap.verify_matches(
    database_path="database.db",
    verification_options=pycolmap.TwoViewGeometryOptions()
) 
db = pycolmap.Database.connect("database.db")

two_view = db.read_two_view_geometry(image_id1, image_id2)
import pycolmap
import numpy as np
import matplotlib.pyplot as plt

# 数据库路径
db_path = "database.db"

# 连接数据库
db = pycolmap.Database.connect(db_path)

# 获取所有两视图匹配对
image_ids = db.execute("SELECT image_id FROM images").fetchall()
image_ids = [i[0] for i in image_ids]

# 准备绘图
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

# 迭代所有两视图组合
for i in range(len(image_ids)):
    for j in range(i+1, len(image_ids)):
        id1, id2 = image_ids[i], image_ids[j]

        # 读取两视图几何
        try:
            two_view = db.read_two_view_geometry(id1, id2)
        except Exception:
            continue  # 没有匹配的组合跳过

        # 相对旋转和平移
        R = pycolmap.qvec_to_rotmat(two_view.qvec)
        t = two_view.tvec

        # image1 光轴方向
        camera_forward = R.T @ np.array([0, 0, 1])

        # image1 → image2 方向
        view_dir = t / np.linalg.norm(t)

        # 可视化 image1 原点
        C = np.array([0, 0, 0])

        # 绘制光轴方向（蓝色）
        ax.quiver(
            C[0], C[1], C[2],
            camera_forward[0], camera_forward[1], camera_forward[2],
            length=0.1, color='blue', label='Camera forward'
        )

        # 绘制指向 image2 方向（红色）
        ax.quiver(
            C[0], C[1], C[2],
            view_dir[0], view_dir[1], view_dir[2],
            length=0.1, color='red', label='View direction'
        )

ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_title('Two-View Camera Directions')
plt.show()

