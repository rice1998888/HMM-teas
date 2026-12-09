import math
import os
import cv2
import numpy as np
# pyd_dll = r"C:\Users\libin\Documents\git\colmap\vcpkg_installed\x64-windows\bin"
# os.add_dll_directory(pyd_dll)
import pycolmap
#from pycolmap._core import  CameraMode, ImageReaderOptions, Device, FeatureExtractionOptions, FeatureMatchingOptions, ExhaustivePairingOptions, TwoViewGeometryOptions, Database

database_path = r"D:\code\multiview_ball_calib\2A_ball_extrinsic_calib\demo_data2\db_72.db"
image_dir = r"D:\code\multiview_ball_calib\2A_ball_extrinsic_calib\demo_data2\input"

db = pycolmap.Database().open(database_path)
image1_name = "rig1/camera02/image0002.jpg"
image2_name = "rig1/camera02/image0003.jpg"
img1 = db.read_image_with_name(image1_name)
img2 = db.read_image_with_name(image2_name)
kps1 = db.read_keypoints(img1.image_id)
kps2 = db.read_keypoints(img2.image_id)


#tv = db.two_view_geometries[(img1.id, img2.id)]
#matches = tv.inlier_matches

matches = db.read_matches(img1.image_id, img2.image_id)

img1_bgr = cv2.imread(os.path.join(image_dir, image1_name))
img2_bgr = cv2.imread(os.path.join(image_dir, image2_name))

h1, w1 = img1_bgr.shape[:2]
h2, w2 = img2_bgr.shape[:2]
out_orig = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)
out_orig[:h1, :w1] = img1_bgr
out_orig[:h2, w1:w1 + w2] = img2_bgr

for (x, y) in kps1:
    cv2.circle(out_orig, (int(x), int(y)), 1, (0, 255, 0), -1)
for (x, y) in kps2:
    cv2.circle(out_orig, (int(x) + w1, int(y)), 1, (0, 255, 0), -1)

# 绘制匹配线
for ind,(idx1, idx2) in enumerate(matches):
    out = out_orig.copy()
    (x1, y1) = kps1[idx1]
    (x2, y2) = kps2[idx2]
    #if math.sqrt((x1-x2)*(x1-x2)+(y1-y2)*(y1-y2)) < 10:
    #    continue
    cv2.line(out, (int(x1), int(y1)), (int(x2) + w1, int(y2)), (0, 0, 255), 2)
    print(f"{ind},({int(x1)},{int(y1)})-({int(x2)},{int(y2)})")
    # 绘制关键点

    resized = cv2.resize(out, (1920, 1080))
    cv2.imshow("Feature Matches", resized)
    key = cv2.waitKey(0)
    if key == 113:
        break
cv2.destroyAllWindows()

# 输出版本信息
print("pycolmap version:", pycolmap.__version__)
print("OpenCV version:", cv2.__version__)
