import glob

import cv2
import numpy as np
import os
from natsort import natsorted
image_dir = "D:\\code\\my_modify_coides\\colmap_yuanxiang\\demo_data2\\center of rotation"
masks_1_exist = False
image1_name = "192.168.1.101_1.jpg"
resized = cv2.imread(os.path.join(image_dir, image1_name))
point_radius = 2
points_dict= {image1_name:[(896, 568), (917, 564), (923, 585), (900, 594), (987, 562), (1010, 556), (1014, 578),(993,582)]}
#points_dict= {image1_name:[]}
def mouse_callback(event, x, y, flags, param):
    global resized, w1, points_dict
    #print(f"x_out{x_out},w1{w1}")
    if event == cv2.EVENT_LBUTTONDOWN:
        print(f"clicked{x} {y}")
        if len(points_dict[image1_name]) < 8:
            points_dict[image1_name].append((x, y))
            print(f"{image1_name},point_dict{points_dict}")
        if len(points_dict[image1_name]) == 8:
            mask = np.zeros((resized.shape[0], resized.shape[1]), dtype=np.uint8)
            pts1 = np.array(points_dict[image1_name][:4], dtype=np.int32)
            pts2 = np.array(points_dict[image1_name][4:], dtype=np.int32)
            cv2.fillPoly(mask, [pts1], 255)
            cv2.fillPoly(mask, [pts2], 255)
            masked_image = cv2.bitwise_and(resized, resized, mask=mask)
            gray = cv2.cvtColor(masked_image, cv2.COLOR_BGR2GRAY)
            _,masked_image_1 = cv2.threshold(gray,127,255,cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(masked_image_1, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            mask_display = np.zeros_like(gray)
            for x1,y1 in points_dict[image1_name]:
                cv2.circle(mask_display,  (x1,y1), point_radius, 255, -1)
            for i,cnt in enumerate(contours):
                if len(cnt) < 10:
                    continue
                print(f"current contour:{i}")
                cv2.drawContours(mask_display, contours, i, 255, 1)
                cv2.imshow("result", mask_display)
                cv2.waitKey(0)
        (x1_p,y1_p),radius1 = cv2.minEnclosingCircle(contours[2])
        (x2_p, y2_p), radius2 = cv2.minEnclosingCircle(contours[7])
        xm = 0.5*(x1_p + x2_p)
        ym = 0.5 * (y1_p + y2_p)
        print(f"current contour:{x1_p}-{y1_p}-{radius1},{x2_p}-{y2_p}-{radius2},{xm}-{ym}")
        cv2.circle(resized, (x, y), point_radius, (0, 0, 255), -1)
        cv2.imshow("Select Points", resized)




    # ---------- 创建窗口 ----------
cv2.namedWindow("Select Points")
cv2.setMouseCallback("Select Points", mouse_callback)

cv2.imshow("Select Points",resized)
cv2.waitKey(0)
cv2.destroyAllWindows()
