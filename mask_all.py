import glob

import cv2
import numpy as np
import os
from natsort import natsorted
image_dir = r"D:\code\multiview_ball_calib\2A_ball_extrinsic_calib\demo_data2\bg_fg"
mask_image_dir = r"D:\code\multiview_ball_calib\2A_ball_extrinsic_calib\demo_data2\masks"
masks_1_exist = False
for cam_num1 in range(1,26):
    #cam_num1 = input("input first camera num(1-25):").strip()

    image1_name = f"rig1/camera{cam_num1:02d}/image0001.jpg"
    path = f"rig1/camera{cam_num1:02d}/image*.jpg"

    image_files = natsorted(glob.glob(os.path.join(image_dir, path)))
    # ---------- 配置 ----------

    mask_dir = mask_image_dir                          # mask 保存文件夹
    if masks_1_exist:
        mask_dir_2 = "masks2"
    point_radius = 5
    all_masks = os.path.dirname(os.path.join(mask_dir, path))
    os.makedirs(mask_dir, exist_ok=True)

    # ---------- 记录点 ----------
    points_dict = {f"camera{cam_num1}": []}

    # ---------- 回调函数 ----------
    current_img_idx = 0
    if masks_1_exist:
        mask_path_png = ".".join([image1_name, "png"])
        mask_img = cv2.imread(os.path.join(mask_dir, mask_path_png),0)
        img1_orig = cv2.imread(os.path.join(image_dir, image1_name))
        img1_bgr = cv2.bitwise_and(img1_orig, img1_orig, mask=mask_img)
    else:
        img1_bgr = cv2.imread(os.path.join(image_dir, image1_name))

    h1, w1 = img1_bgr.shape[:2]

    out = np.zeros((h1, w1, 3), dtype=np.uint8)
    out[:h1, :w1] = img1_bgr
    height, width = out.shape[:2]
    # 缩小一倍
    new_width = width
    new_height = height
    # 缩放
    resized = cv2.resize(out, (new_width, new_height), interpolation=cv2.INTER_AREA)

    points_dict = {image1_name: []}
    def mouse_callback(event, x, y, flags, param):
        global resized, w1, points_dict
        #print(f"x_out{x_out},w1{w1}")
        if event == cv2.EVENT_LBUTTONDOWN:
            print(f"{image1_name},point_dict{points_dict}")
            points_dict[image1_name].append((x, y))
            cv2.circle(resized, (x, y), point_radius, (0, 0, 255), -1)
            cv2.imshow("Select Points", resized)


    # ---------- 创建窗口 ----------
    cv2.namedWindow("Select Points")
    cv2.setMouseCallback("Select Points", mouse_callback)

    cv2.imshow("Select Points",resized)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    # ---------- 生成 mask ----------
    for image_path in image_files:
        img_path = os.path.dirname(image1_name)
        filename = os.path.basename(image_path)
        mask_file = os.path.join(img_path, filename)
        img = cv2.imread(image_path)
        mask = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)
        pts = np.array(points_dict[image1_name], dtype=np.int32)

        # # 2. 提取多边形区域
        # result = cv2.bitwise_and(img, img, mask=mask)
        # for x, y in :
        #     cv2.circle(mask, (x, y), point_radius, 255, -1)
        if masks_1_exist:
            mask_path = os.path.join(mask_dir_2, mask_file)
            cv2.fillPoly(mask_img, [pts], 0)
            mask = mask_img
        else:
            cv2.fillPoly(mask, [pts], 255)
            mask_path = os.path.join(mask_dir, mask_file)
            #mask_path = image1_name.replace("images", mask_dir)
        os.makedirs(os.path.dirname(mask_path), exist_ok=True)
        mask_path_png = ".".join([mask_path,"png"])
        cv2.imwrite(mask_path_png,mask)
        print(f"{image_path} 的 mask 已保存为 {mask_path_png}，共 {len(points_dict[image1_name])} 个点")