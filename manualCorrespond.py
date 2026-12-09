import cv2
import numpy as np
import os
image_dir = "images_72/"
cam_num1 = input("input first camera num(1-20):").strip()
cam_num2 = input("input match camera num(1-20):").strip()
if cam_num1 == cam_num2:
    print("input num must different")
    exit()
image1_name = f"rig1/camera{int(cam_num1):02d}/image0001.jpg"
image2_name = f"rig1/camera{int(cam_num2):02d}/image0001.jpg"

# ---------- 配置 ----------
image_paths = [image1_name, image2_name]  # 要显示的两张图片
save_dir = "save_match"                          # mask 保存文件夹
point_radius = 5

os.makedirs(save_dir, exist_ok=True)

# ---------- 记录点 ----------
points_dict = {f"camera{int(cam_num1):02d}": [],f"camera{int(cam_num2):02d}":[]}

# ---------- 回调函数 ----------
current_img_idx = 0

img1_bgr = cv2.imread(os.path.join(image_dir, image1_name))
img2_bgr = cv2.imread(os.path.join(image_dir, image2_name))

h1, w1 = img1_bgr.shape[:2]
h2, w2 = img2_bgr.shape[:2]
out = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)
out[:h1, :w1] = img1_bgr
out[:h2, w1:w1 + w2] = img2_bgr
height, width = out.shape[:2]
# 缩小一倍
new_width = width // 2
new_height = height
# 缩放
resized = cv2.resize(out, (new_width, new_height), interpolation=cv2.INTER_AREA)
print(f"h1{h1},h2{h2},w1{w1},w2{w2},out{height},out{width}")
#points_dict = {os.path.basename(p): [] for p in image_paths}
def mouse_callback(event, x, y, flags, param):
    global resized, w1, points_dict
    x_out = x * 2
    #print(f"x_out{x_out},w1{w1}")
    if event == cv2.EVENT_LBUTTONDOWN:
        if x_out > w1:
            img_name = f"camera{int(cam_num2):02d}"
            x_name = x_out - w1
        else:
            img_name = f"camera{int(cam_num1):02d}"
            x_name = x_out
        print(f"{img_name},point_dict{points_dict}")
        points_dict[img_name].append((x_name, y))
        cv2.circle(resized, (x, y), point_radius, (0, 0, 255), -1)
        cv2.imshow("Select Points", resized)
        print(f"{img_name}: 选了个点 ({x_name}, {y})")


# ---------- 创建窗口 ----------
cv2.namedWindow("Select Points")
cv2.setMouseCallback("Select Points", mouse_callback)

# ---------- 依次显示两张图片 ----------
cv2.imshow("Select Points",resized)
cv2.waitKey(0)
cv2.destroyAllWindows()
np1 = np.array(points_dict[f"camera{int(cam_num1):02d}"])
np2 = np.array(points_dict[f"camera{int(cam_num2):02d}"])
data = np.hstack((np1, np2))
np.save(os.path.join(save_dir, f"{cam_num1}-{cam_num2}-1.txt"), data=data)
# ---------- 生成 mask ----------
# for image_path in image_paths:
#     img_name = os.path.basename(os.path.dirname(image_path))
#     img = cv2.imread(os.path.join(image_dir,image_path))
#     mask = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)
#     for x, y in points_dict[img_name]:
#         cv2.circle(mask, (x, y), point_radius, 255, -1)
#     mask_path = os.path.join(mask_dir, image_path)
#     os.makedirs(os.path.dirname(mask_path), exist_ok=True)
#     mask_path_png = ".".join([mask_path,"png"])
#     cv2.imwrite(mask_path_png,mask)
#     print(f"{img_name} 的 mask 已保存为 {mask_path_png}，共 {len(points_dict[img_name])} 个点")

