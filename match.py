#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import cv2
import numpy as np
import pycolmap

# ========================
# 用户配置
# ========================
database_path = "/home/user/database_2.db"
image_dir = "/workspace/data"
image1_name = "image1.jpg"
image2_name = "image2.jpg"

# ========================
# Step 1: 提取特征 (SIFT)
# ========================
sift_opts = pycolmap.SiftExtractionOptions()
sift_opts.max_num_features = 5000
sift_opts.first_octave = -1
sift_opts.num_octaves = 4
sift_opts.octave_resolution = 3
sift_opts.peak_threshold = 0.0067
sift_opts.edge_threshold = 10.0
sift_opts.use_gpu = True
sift_opts.gpu_index = "0"
from pycolmap._core import Device
device = Device.cuda
print(device)
pycolmap.extract_features(
    database_path,
    image_dir,
    sift_options=sift_opts,
    device=device
)

# ========================
# Step 2: 匹配特征
# ========================
#pycolmap.match_exhaustive(database_pathi,device,gpu_index=0)
match_opts = pycolmap.SiftMatchingOptions()
match_opts.use_gpu = True
match_opts.gpu_index = "0"

pycolmap.match_exhaustive(
    database_path,
    matching_options=match_opts,
    device=device
)
# ========================
# Step 3: 可视化匹配
# ========================
recon = pycolmap.Reconstruction(image_dir)

img1 = recon.images[image1_name]
img2 = recon.images[image2_name]

kps1 = np.array([[kp.x, kp.y] for kp in img1.keypoints])
kps2 = np.array([[kp.x, kp.y] for kp in img2.keypoints])

tv = recon.two_view_geometries[(img1.id, img2.id)]
matches = tv.inlier_matches

img1_bgr = cv2.imread(os.path.join(image_dir, image1_name))
img2_bgr = cv2.imread(os.path.join(image_dir, image2_name))

h1, w1 = img1_bgr.shape[:2]
h2, w2 = img2_bgr.shape[:2]
out = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)
out[:h1, :w1] = img1_bgr
out[:h2, w1:w1 + w2] = img2_bgr

# 绘制匹配线
for idx1, idx2 in matches:
    (x1, y1) = kps1[idx1]
    (x2, y2) = kps2[idx2]
    cv2.line(out, (int(x1), int(y1)), (int(x2) + w1, int(y2)), (0, 0, 255), 1)

# 绘制关键点
for (x, y) in kps1:
    cv2.circle(out, (int(x), int(y)), 3, (0, 255, 0), -1)
for (x, y) in kps2:
    cv2.circle(out, (int(x) + w1, int(y)), 3, (0, 255, 0), -1)

cv2.imshow("Feature Matches", out)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 输出版本信息
print("pycolmap version:", pycolmap.__version__)
print("OpenCV version:", cv2.__version__)

