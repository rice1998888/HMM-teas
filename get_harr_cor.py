import glob
import pickle

import cv2
import numpy as np
import os

import json

img_path = r"D:\code\my_modify_coides\colmap_yuanxiang\demo_data2\images\rig1\camera01"
sum = 73

harr_cor = []
mask_files = cv2.imread("ring_mask.jpg", 0)
cycle_x, cycle_y = 948, 569
xc, yc = 813, 624
xd = xc - cycle_x
yd = yc - cycle_y
radius = np.sqrt(xd ** 2 + yd ** 2)
v_xc = np.array([[xd], [yd]])
pref_xi = xc
pref_yi = yc
delete_points = []
for i in range(1,sum):
    filename = f"image00{i:02d}.jpg"
    image = cv2.imread(os.path.join(img_path, filename))
    theta = 5 / 180 * np.pi * (i - 1)
    if i > 37:
        theta =  theta - 2 * np.pi
    R = np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    v_g = R @ v_xc + np.array([[cycle_x],[cycle_y]])
    mask_files_0 = np.zeros_like(mask_files)
    mask_files_2 = cv2.circle(mask_files_0, (int(v_g[0,0]),int(v_g[1,0])), 30, 255, -1)
    #cv2.circle(mask_files_0, (cycle_x, cycle_y), int(radius), 255, 2)
    masked_image = cv2.bitwise_and(image, image, mask=mask_files_2)
    gray = cv2.cvtColor(masked_image, cv2.COLOR_BGR2GRAY)
    gray = np.float32(gray)

    # dst = cv2.cornerHarris(gray, blockSize=2, ksize=3, k=0.04)
    # dst = cv2.dilate(dst, None)

    # threshold = 0.1 * dst.max()
    # corners = np.where(dst > threshold)
    # corners = np.transpose(corners)
    # corners = np.float32(np.transpose(corners))
    # cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1),
    #                 (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
    # for corner in zip(corners[0], corners[1]):
    corners = cv2.goodFeaturesToTrack(gray, maxCorners=20,
                                      qualityLevel=0.1,
                                      minDistance=3)

    cv2.circle(masked_image, (cycle_x, cycle_y), int(radius), (0, 255, 0), 2)
    current = 1000
    best = -1
    orig_mask = masked_image.copy()

    for ic,corner in enumerate(corners):
        xi,yi  = int(corner[0,0]),int(corner[0,1])
        #xdi,ydi = xi-cycle_x,yi-cycle_y
        #dist_rad = np.abs(np.sqrt(xdi ** 2 + ydi ** 2) - radius)
        xdi_g, ydi_g = xi - v_g[0,0], yi - v_g[1,0]
        dist_rad2 = np.sqrt(xdi_g ** 2 + ydi_g ** 2)
        # debug code
        # if i == 4:
        #     print(f"{dist_rad2},{current},{ic},{best},({corners[ic,0,0]},{corners[ic,0,1]}),({corners[best,0,0]},{corners[best,0,1]}),({int(v_g[0, 0])},{int(v_g[1, 0])})")
        #     cv2.circle(orig_mask, (int(v_g[0, 0]), int(v_g[1, 0])), 3, (255, 0, 0), -1)
        #     cv2.circle(orig_mask, (xi, yi), 3, (0, 0, 255), -1)
        #     cv2.imshow("result_t", orig_mask)
        #     key = cv2.waitKey(0)
        #     if key == ord('q'):
        #         cv2.destroyWindow("result_t")
        #         break
        ###
        if dist_rad2 < current:
            current = dist_rad2
            best = ic
        #masked_image[int(corner[0,0]), int(corner[0,1])] = [0,0,255]
    xb,yb = int(corners[best,0,0]), int(corners[best,0,1])
    pref_xi, pref_yi = xb, yb
    cv2.circle(masked_image, (int(v_g[0, 0]), int(v_g[1, 0])), 3, (255, 0, 0), -1)
    cv2.circle(masked_image, (xb,yb), 3, (0, 0, 255), -1)
    #cv2.imshow("result", masked_image)
    xdi_g, ydi_g = xb - v_g[0, 0], yb - v_g[1, 0]
    dist_rad2 = np.sqrt(xdi_g ** 2 + ydi_g ** 2)
    print(f"the current corner:{i}-{(xb,yb)}-{dist_rad2}")
    harr_cor.append([xb,yb])
    # key = cv2.waitKey(0)
    # if key == ord('c'):
    #     delete_points.append(i)

# with open("harr_cor.txt","w") as f:
#     for i,item in enumerate(harr_cor):
#         if i+1 not in delete_points:
#             f.write(f"{i+1},{item[0]},{item[1]}\n")
#np.save("harr_cor.npy", np.array(harr_cor))
np_points = np.asarray(harr_cor)
cycle_x = np_points[:, 0]
cycle_y = np_points[:, 1]

cycle_A = np.column_stack((cycle_x, cycle_y, np.ones(len(np_points))))
cycle_B = -(cycle_x ** 2 + cycle_y ** 2)
cycle_D, cycle_E, cycle_F = np.linalg.lstsq(cycle_A, cycle_B, rcond=None)[0]

cycle_a = -cycle_D / 2
cycle_b = -cycle_E / 2
cycle_r = np.sqrt(cycle_a ** 2 + cycle_b ** 2 - cycle_F)
print(f"cycle_a:{cycle_a}")
print(f"cycle_b:{cycle_b}")
print(f"radius:{cycle_r}")
np_points_t = np_points.copy()
np_points[:,0] = np_points[:,0]- cycle_a
np_points[:,1] = np_points[:,1]- cycle_b
start = np_points[0,:].transpose()
ab = np_points @ start
b_norm = np.linalg.norm(np_points, axis=1, keepdims=True)
a_norm = np.sqrt(start.T @ start)
ab_norm = b_norm * a_norm
ab_norm = ab_norm.squeeze()
abt = np.divide(ab,ab_norm)
thetas = np.arccos(abt)
thetas[37:] = -thetas[37:]
np.save("theta.np", thetas)
print(thetas/np.pi*180)

X = [-147.29803466796875,89.79535675048828,1438.61767578125]
Rs = []
Ts = []
images_pose = []
intrinsics_json = r"D:\code\multiview_ball_calib\1_intrinsic_calib\demo_data2\intrinsics_calib.json"
intrinsics_json = json.load(open(intrinsics_json, 'r'))
K = intrinsics_json['0']['K']
K_inv = np.linalg.inv(K)
for i,theta in enumerate(thetas):
    R = np.array([
        [np.cos(theta), -np.sin(theta), 0],
        [np.sin(theta), np.cos(theta), 0],
        [0, 0, 1]
    ])
    Rs.append(R)
    x_h = R @ X
    t = x_h[2] * K_inv @ [[np_points[i,0]], [np_points[i,1]],[1]] - x_h
    Ts.append(t)
    images_pose.append(- R.T @ t)

pklprefix = "D:\\code\\multiview_ball_calib"
#data_globalref = pickle.load(open("calibration.globalrefpkl", 'rb'))
input = "2A_ball_extrinsic_calib\\demo_data2\\output.calibpkl"
input_dir = os.path.join(pklprefix, input)
data_calib = pickle.load(open(input_dir, 'rb'))
assert 'ba_poses' in data_calib, "ba_poses is expected in calibpkl"
