import cv2
import os
import json
import numpy as np
# -------------------- 配置 --------------------

#image_dir = "git/gassian-grouping/data/crawfish/data/rig1/camera1"          # 原始图片目录
#output_dir = "git/gassian-grouping/data/crawfish/data1/rig1/camera1" # 裁剪后的图片保存目录
#image_dirs = [f"git/gassian-grouping/data/crawfish/data/rig1/camera{i+1}" for i in range(20)]
#output_dirs = [f"git/gassian-grouping/data/crawfish/data1/rig1/camera{i+1}" for i in range(20)]
#
cam_num = input("请输入摄像头编号 (1-20): ").strip()
image_dir = f"git/gassian-grouping/data/crawfish/data/rig1/camera{cam_num}"
output_dir = f"git/gassian-grouping/data/crawfish/output/rig1/camera{cam_num}"

if not os.path.exists(output_dir):
    os.makedirs(output_dir, exist_ok=True)
click_points_file = "click_points.json"
# -------------------------------------------

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

click_points = []

def mouse_callback(event, x, y, flags, param):
    global click_points
    if event == cv2.EVENT_LBUTTONDOWN:
        print(f"点击点: ({x}, {y})")
        click_points.append((x, y))
        cv2.circle(img, (x, y), 5, (0, 0, 255), -1)
        cv2.imshow("image", img)

# 1️⃣ 在第一张图片上点击四个点
#first_image_path = os.path.join(image_dir, os.listdir(image_dir)[0])
first_image_path = os.path.join(image_dir, "image0001.jpg")
img = cv2.imread(first_image_path)
if img is None:
    print("无法读取第一张图片")
    exit(1)

cv2.imshow("image", img)
cv2.setMouseCallback("image", mouse_callback)
print("请在图片上点击四个点（顺序任意），点击完四个点后按 'q' 退出")

while True:
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or len(click_points) >= 4:
        break

cv2.destroyAllWindows()

if len(click_points) != 4:
    print("未点击四个点，程序退出")
    exit(1)

# 保存点击点
with open(click_points_file, "w") as f:
    json.dump(click_points, f, indent=4)
print(f"点击点已保存到 {click_points_file}")

# 2️⃣ 批量裁剪目录下所有图片
for filename in os.listdir(image_dir):
    if not filename == "image0001.jpg":
        continue
    if not filename.lower().endswith((".jpg", ".png", ".jpeg")):
        continue

    img_path = os.path.join(image_dir, filename)
    img = cv2.imread(img_path)
    if img is None:
        continue

    # 获取裁剪坐标
    xs = [p[0] for p in click_points]
    ys = [p[1] for p in click_points]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    mask = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)
    pts = np.array(click_points, np.int32)
    cv2.fillPoly(mask, [pts], 255)

# 创建空白图（透明背景）
    #output_img = np.zeros_like(img, dtype=np.uint8)
    output_img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)  # 转成4通道
    output_img[:, :, 3] = mask  # 用 mask 作为 alpha 通道
    output_img[:, :, 0:3] = img[:, :, 0:3] * (mask[..., None] // 255)  
# 把裁剪区域拷贝到原位置
    #for c in range(4):  # B,G,R,A
    #    output_img[:, :, c] = img[:, :, c] * (mask // 255)
    #cropped = img[y_min:y_max, x_min:x_max]
    save_path = os.path.join(output_dir, filename)
    cv2.imwrite(save_path, output_img)

print(f"裁剪完成，所有图片保存到 {output_dir}")
