import glob
import os

from IPython.lib.deepreload import found_now

#pyd_dll = r"C:\Users\libin\Documents\git\colmap\vcpkg_installed\x64-windows\bin"
#os.add_dll_directory(pyd_dll)
from natsort import natsorted
import cv2
import pycolmap
from pycolmap._core import  CameraMode, ImageReaderOptions, Device, FeatureExtractionOptions, FeatureMatchingOptions, ExhaustivePairingOptions, TwoViewGeometryOptions, Database
import datetime
from pycolmap._core import Device
import numpy as np
#data_path = r"Z:"
#data_path = "/media/lb/ef23d0ab-2670-457f-9017-503a59834af9/workspace/tee/9"
data_path = r"D:\code\my_modify_coides\colmap_yuanxiang"
#data_path = r"C:\Users\libin\Documents\git\colmap\colmap_yuanxiang"
image_folder = "images_72"
mask_folder = "masks"
save_folder = "images_bg"
save_bg_folder = os.path.join(data_path,save_folder)
save_rig_folder = os.path.join(save_bg_folder, "rig1")
workspace_dir = r"D:\code\my_modify_coides\colmap_yuanxiang\projects"
database_path = r"D:\code\my_modify_coides\colmap_yuanxiang\projects\db_72.db"
#workspace_dir = r"C:\Users\libin\Documents\git\colmap\colmap_yuanxiang\projects"
#database_path = r"C:\Users\libin\Documents\git\colmap\colmap_yuanxiang\projects\db_72.db"
db = pycolmap.Database().open(database_path)
center_3 =np.asarray([957.0081176757812, 454.37042236328125,0])
picture_center = np.asarray([961, 533,0])
frame  = 8
theta = np.deg2rad((frame-1)*5)
cp =  picture_center - center_3
R = np.array([
    [np.cos(theta), -np.sin(theta), 0],
    [np.sin(theta),  np.cos(theta), 0],
    [0,0,1]
])# 顺时针方向旋转，从旧坐标系到新坐标系 新是第二帧摄像头姿态 绕Z旋转反方向
I = np.eye(3)
result = I - R.T
t_0 = result @ cp
#print(R[0:2,0:2]@pt2_t - t_0[0:2])
t = R @ t_0 # 在新坐标系下 从新坐标到旧坐标偏移

t_cross = np.array([
    [0, -t[2], t[1]],
    [t[2], 0, -t[0]],
    [-t[1], t[0], 0]
])
Ess = t_cross @ R
matches=[]
sum_frame =72
for i in range(1):
    feats_num = 0
    path  = f"rig1/camera{i+1:02d}/image*.jpg"
    images_path = os.path.join(data_path,image_folder,path)
    image_files = natsorted(glob.glob(images_path))
    draw_image_file = None
    for frame_i in range(1,sum_frame):
        fname1 = f"rig1/camera{i+1:02d}/image00{frame_i:02d}.jpg"
        image0 = os.path.join(data_path,image_folder,fname1)
        img = cv2.imread(image0)  # 替换为你的原图路径
        if draw_image_file is None:
            draw_image_file = img.copy()
        if frame_i == sum_frame - 1:
            fname2 = f"rig1/camera{i+1:02d}/image00{1:02d}.jpg"
        else:
            fname2 = f"rig1/camera{i+1:02d}/image00{frame_i+1:02d}.jpg"
        img_db_1 = db.read_image_with_name(fname1)
        img_db_2 = db.read_image_with_name(fname2)
        match = db.read_matches(img_db_1.image_id, img_db_2.image_id)
        matches.append(match)
list_a=[]
for i,j in matches[0]:
    c = i
    c_list = [i]
    for match in matches:
        found = False
        for i1,i2 in match:
            if c == i1:
                found = True
                c = i2
                c_list.append(i2)
                break
        if not found:
            break
    list_a.append(c_list)
fname1 = f"rig1/camera01/image0001.jpg"
fname2 = f"rig1/camera01/image00{frame:02d}.jpg"
img_db_1 = db.read_image_with_name(fname1)
img_db_2 = db.read_image_with_name(fname2)
pt1_ = db.read_keypoints(img_db_1.image_id)
pt2_ = db.read_keypoints(img_db_2.image_id)
match = db.read_matches(img_db_1.image_id, img_db_2.image_id)
cam = db.read_camera(img_db_1.camera_id)
db.close()
match_ = []
for i in range(len(list_a)):
    l = list_a[i]
    if len(l) > 6:
        match_.append([l[0],l[6]])
pt1_t_i = list_a[0][0]
pt2_t_i = list_a[0][frame-1]
pt1_t = pt1_[pt1_t_i]
pt2_t = pt2_[pt2_t_i]

a = np.array(pt1_t)-center_3[0:2]
b = np.array(pt2_t)-center_3[0:2]
print(np.degrees(np.arccos(np.dot(a,b)/(np.linalg.norm(a) * np.linalg.norm(b)))))
cam1 = cam.calibration_matrix()
inv_calibration_matrix = np.linalg.inv(cam1)
Fun =  inv_calibration_matrix.T @  Ess @ inv_calibration_matrix

pt1_t_h =np.array([pt1_t[0],pt1_t[1],1]).reshape(1,3)
pt2_t_h =np.array([pt2_t[0],pt2_t[1],1]).reshape(1,3)
pt1_t_c = np.squeeze(pt1_t_h) - center_3
pt2_t_c = np.squeeze(pt2_t_h) - center_3
Ept1_t_h = Fun @ pt1_t_h.T
print(pt2_t_h @ Ept1_t_h)
print(np.sum(pt2_t_h * Ept1_t_h.T))
print(pt1_t_i)
print(pt2_t_i)
print(pt1_t)
print(pt2_t)


idx1 = match[:,0]
idx2 = match[:,1]

def draw_vector(img, origin, vector, color=(0, 255, 0), thickness=2, tip_length=0.1):

    # 计算终点坐标
    end_point = (int(origin[0] + vector[0]), int(origin[1] + vector[1]))
    origin = (int(origin[0]), int(origin[1]))

    # 绘制箭头
    img = cv2.arrowedLine(img, origin, end_point, color, thickness,
                          tipLength=tip_length)

    # 绘制原点标记
    cv2.circle(img, origin, 5, color, -1)

    return img

image0 = os.path.join(data_path,image_folder,fname1)
img1 = cv2.imread(image0)
cv2.circle(img1, (int(center_3[0]), int(center_3[1])), 6, (0,0,255), -1)  # 红点
cv2.circle(img1, (int(pt1_t[0]), int(pt1_t[1])), 6, (0,0,255), -1)  # 红点
draw_vector(img1,(int(center_3[0]), int(center_3[1])),(int(pt1_t_c[0]), int(pt1_t_c[1])))
image2 = os.path.join(data_path,image_folder,fname2)
img2 = cv2.imread(image2)
cv2.circle(img2, (int(center_3[0]), int(center_3[1])), 6, (0,0,255), -1)  # 红点
cv2.circle(img2, (int(pt2_t[0]), int(pt2_t[1])), 6, (0,0,255), -1)  # 红点
draw_vector(img2,(int(center_3[0]), int(center_3[1])),(int(pt2_t_c[0]), int(pt2_t_c[1])))
cv2.imshow("img1", img1)
cv2.imshow("img2", img2)
cv2.waitKey(-1)


match = np.array(match_)
cam1 = cam.calibration_matrix()
cam2 = cam.calibration_matrix()
inv_calibration_matrix = np.linalg.inv(cam1)
Fun =  inv_calibration_matrix.T @  Ess @ inv_calibration_matrix
idx1 = match[:,0]
idx2 = match[:,1]
# 匹配点坐标
points1 = pt1_[idx1, :2]  # 取 x,y
points2 = pt2_[idx2, :2]
image1 = os.path.join(data_path, image_folder, fname1)
image2 = os.path.join(data_path, image_folder, fname2)
# img1_ = cv2.imread(image1)
# img2_ = cv2.imread(image2)
# for i in range(len(match)):
#     img1 = img1_.copy()
#     img2 = img2_.copy()
#     p1 = points1[i,:2]
#     p2 = points2[i,:2]
#     cv2.circle(img1, (int(p1[0]), int(p1[1])), 6, (0,0,255), -1)  # 红点
#     cv2.circle(img2, (int(p2[0]), int(p2[1])), 6, (0,255,0), -1)  # 绿点
#     h1, w1 = img1.shape[:2]
#     h2, w2 = img2.shape[:2]
#     h = max(h1, h2)
#     if h1 < h:
#         pad = np.zeros((h - h1, w1, 3), dtype=np.uint8)
#         img1 = np.vstack([img1, pad])
#     if h2 < h:
#         pad = np.zeros((h - h2, w2, 3), dtype=np.uint8)
#         img2 = np.vstack([img2, pad])
#     img_concat = np.hstack([img1, img2])
#     img_small = cv2.resize(img_concat, (img_concat.shape[1] // 2, img_concat.shape[0] // 2))
#     print(f"the current point {i+1}")
#     cv2.imshow("Matched Points", img_small)
#     cv2.waitKey(0)
# cv2.destroyAllWindows()
# exit()
print("points1 shape:", points1.shape)
print("points2 shape:", points2.shape)

options = pycolmap.RANSACOptions()
# options.
fundament = pycolmap.estimate_fundamental_matrix(points1, points2, options)
print("fundament:", fundament['F'].reshape(3,3))
print("fundament:", Fun)
F1 = fundament['F'].reshape(3,3)

# 另一个 F 矩阵（比如手算或其他方法）
F2 = Fun  # 3x3 numpy array
N = 10
x1_h = np.hstack([points1[0:N,:], np.ones((N,1))])  # N x 3
x2_h = np.hstack([points2[0:N,:], np.ones((N,1))])  # N x 3

res1 = np.abs(np.sum(x2_h * (F1 @ x1_h.T).T, axis=1))
res2 = np.abs(np.sum(x2_h * (F2 @ x1_h.T).T, axis=1))
print("F1 residual mean:", np.mean(res1), "max:", np.max(res1))
print("F2 residual mean:", np.mean(res2), "max:", np.max(res2))
Essential = pycolmap.estimate_essential_matrix(points1,points2,cam,cam,options)
print("Essential:", Essential['E'].reshape(3,3))
print("Essential:", Ess)