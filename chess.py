import cv2
import numpy as np
#import pydevd_pycharm
#pydevd_pycharm.settrace('localhost', port=41427, stdout_to_server=True, stderr_to_server=True)
# 用来存储用户点击的四个点
click_points = []


# 检测并提取棋盘角点
def extract_chessboard_corners(img, points, pattern_size=(9,6), output_size=(400,400)):
    """
    points: 用户点击的平行四边形四个点，顺时针或逆时针
    output_size: warp后的矩形大小 (width, height)
    """
    width, height = output_size

    # 透视变换：原图四个点 -> 目标矩形四个点
    pts1 = np.float32(points)
    pts2 = np.float32([[0,0], [width-1,0], [width-1,height-1], [0,height-1]])
    matrix = cv2.getPerspectiveTransform(pts1, pts2)

    # warp到矩形
    warped = cv2.warpPerspective(img, matrix, (width, height))
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)

    # 查找棋盘角点
    ret, corners = cv2.findChessboardCorners(gray, pattern_size, None)
    if ret:
        # 亚像素优化
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners = cv2.cornerSubPix(gray, corners, (11,11), (-1,-1), criteria)

        # 将角点坐标映射回原图
        # 构造齐次坐标
        corners_hom = np.concatenate([corners, np.ones((corners.shape[0], 1, 1), dtype=np.float32)], axis=2)  # (N,1,3)
        M_inv = cv2.getPerspectiveTransform(pts2, pts1)
        mapped_hom = np.matmul(M_inv, corners_hom.transpose(0, 2, 1)).transpose(0, 2, 1)

        # 齐次归一化
        mapped_xy = mapped_hom[:, 0, :2] / mapped_hom[:, 0, 2:3]  # 取 x,y，shape=(N,2)
        # reshape 成 (N,1,2) 并保证 float32
        mapped = mapped_xy.reshape(-1, 1, 2).astype(np.float32)

        # 绘制
        img_vis = img.copy()
        cv2.drawChessboardCorners(img_vis, pattern_size, mapped, ret)
        for col_idx, (x, y) in enumerate(points):
            # 画点
            cv2.circle(img_vis, (x, y), 6, (0, 0, 255), -1)
        cv2.imshow("Corners on Original Image", img_vis)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

        return mapped
    else:
        img_vis = img.copy()
        for col_idx, (x, y) in enumerate(points):
            # 画点
            cv2.circle(img_vis, (x, y), 6, (0, 0, 255), -1)
        cv2.imshow("Corners on Original Image", img_vis)
        print("棋盘角点未检测到！")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return None

# 用来获取用户点击的四个点
def click_event(event, x, y, flags, param):
    global click_points

    if event == cv2.EVENT_LBUTTONDOWN:
        click_points.append((x, y))  # 将点击的坐标保存到列表中
        cv2.circle(img, (x, y), 5, (0, 0, 255), -1)  # 在点击位置画一个红点
        cv2.imshow("Image", img)  # 更新显示

        if len(click_points) == 4:  # 用户点击了四个点后
            print("四个点已选中，开始提取棋盘区域。")
            #cv2.destroyAllWindows()


# 保存角点坐标到文本文件
def save_corners_to_file(corners, image_path, file_path='corners.txt'):
    with open(file_path, 'a') as f:
        f.write(f"Image: {image_path}\n")
        for corner in corners:
            f.write(f"{corner[0][0]}, {corner[0][1]}\n")  # 保存每个角点的坐标
        f.write("\n")  # 每张图片之间用空行分隔


# 加载图片并进行角点检测
image_paths = ['192.168.1.201_0.jpg', '192.168.1.201_1.jpg', '192.168.1.201_2.jpg',]
## 手动设置每张图片的四个点坐标
# image_points = {
#     'image1.jpg': [(918, 807), (1047, 711), (1203, 856), (1081, 968)],
#     'image2.jpg': [(938, 775), (1091, 715), (1204, 889), (1042, 961)],
#     'image3.jpg': [(974, 754), (1136, 726), (1196, 922), (1014, 950)],
# }
#image_paths = ['1.192.168.1.222.jpg', '2.192.168.1.222.jpg', '3.192.168.1.222.jpg']
## 手动设置每张图片的四个点坐标
#image_points = {
#    '1.192.168.1.222.jpg': [(993,691), (1172,703), (1183,923), (984,914)],  # 例如：设置 image1.jpg 四个点
#    '2.192.168.1.222.jpg': [(1035,690), (1209,733), (1154,946), (961,891)],  # image2.jpg 的四个点
#    '3.192.168.1.222.jpg': [(1076,684), (1238,774), (1119,964), (951,860)],  # image3.jpg 的四个点
#}
#image_paths = ['1.192.168.1.210.jpg']
# 在这些图片上进行处理
for image_path in image_paths:
    img = cv2.imread(f"lefts/{image_path}")
    cv2.imshow(f"Image", img)

    # 用户点击四个点来提取棋盘区域
    click_points.clear()
    print(f"Click four points on {image_path}")
    cv2.setMouseCallback(f"Image", click_event)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    # 如果手动点击复杂 可以采用文本的方式输入
    #click_points.clear()
    #click_points = [(300,300),(1500,500),(1500,1000),(500,1000)]
    #click_points = image_points.get(image_path)
    # 提取棋盘角点
    corners = extract_chessboard_corners(img, click_points)
    if corners is not None:
        print(f"成功提取到棋盘角点，图像路径: {image_path}")
        # 将角点保存到文本文件
        save_corners_to_file(corners, image_path)
