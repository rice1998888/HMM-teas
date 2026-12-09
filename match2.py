#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import cv2
import numpy as np
import pycolmap
from pycolmap._core import  CameraMode, ImageReaderOptions, Device, FeatureExtractionOptions, FeatureMatchingOptions, ExhaustivePairingOptions, TwoViewGeometryOptions, Database
import datetime
#import pydevd_pychar.strip())
#pydevd_pycharm.settrace(
#    'localhost',           # PyCharm debug server 地址（本地或远程）
#    port=35203,            # PyCharm 配置的端口
#    stdout_to_server=True, # 将 stdout 输出到 IDE 控制台
#    stderr_to_server=True, # 将 stderr 输出到 IDE 控制台
#    suspend=True           # True 表示连接时暂停，False 表示立即运行
#)
# ========================
# 用户配置
# ========================
image_dir = "tee_5_13"
workspace_dir = "2511"
mask_dir = "masks"
os.makedirs(image_dir, exist_ok=True)
os.makedirs(workspace_dir, exist_ok=True)

def nothing(x):
    pass

# ========================
# 创建窗口
# ========================
cv2.namedWindow("SIFT Feature Extraction", cv2.WINDOW_NORMAL)
cv2.resizeWindow("SIFT Feature Extraction", 1000, 700)
cv2.namedWindow("image",cv2.WINDOW_NORMAL)
# ========================
# 创建滑块
# ========================
#cv2.createTrackbar("Max Features", "SIFT Feature Extraction", 20000, 50000, nothing)
#cv2.createTrackbar("Peak Th x10", "SIFT Feature Extraction", , 100, nothing)
#cv2.createTrackbar("Edge Th", "SIFT Feature Extraction", 200, 500, nothing)
# max_num_features: 默认8192, 可调1k~50k
cv2.createTrackbar("Max Features", "SIFT Feature Extraction", 8192, 50000, nothing)
# first_octave: 默认-1, 可调 -2~2
cv2.createTrackbar("First Octave", "SIFT Feature Extraction", 0, 3, nothing)  # 滑块0->-1,1->0,2->1,3->2
# num_octaves: 默认4, 可调1~8
cv2.createTrackbar("Num Octaves", "SIFT Feature Extraction", 1, 8, nothing)
# octave_resolution: 默认3, 可调1~8
cv2.createTrackbar("Octave Resolution", "SIFT Feature Extraction", 1, 8, nothing)
# peak_threshold: 默认0.006666..., 可调0~0.1（乘1000显示整数）
cv2.createTrackbar("Peak Th x1000", "SIFT Feature Extraction", 3, 100, nothing)
# edge_threshold: 默认10, 可调1~100
cv2.createTrackbar("Edge Th", "SIFT Feature Extraction", 60, 100, nothing)
cv2.createTrackbar("Max Image Size", "SIFT Feature Extraction", 16000, 20000, nothing)
cv2.createTrackbar("Threads", "SIFT Feature Extraction", 4, 32, nothing)
# max_ratio: 默认0.8, 范围0.0~1.0, 用乘100显示整数
cv2.createTrackbar("Max Ratio x100", "SIFT Feature Extraction", 80, 100, nothing)
# max_distance: 默认0.7, 范围0.0~1.0, 用乘100显示整数
cv2.createTrackbar("Max Distance x100", "SIFT Feature Extraction", 70, 100, nothing)
# cross_check: 默认True, 用0/1滑块表示
cv2.createTrackbar("Cross Check", "SIFT Feature Extraction", 0, 1, nothing)
# cpu_brute_force_matcher: 默认False, 用0/1滑块表示
cv2.createTrackbar("CPU Brute Force", "SIFT Feature Extraction", 0, 1, nothing)
cv2.createTrackbar("Block Size", "SIFT Feature Extraction", 50, 200, nothing)
print("按 e 执行特征提取，按 q 退出（别慌，不会立刻爆显存 😄）")

def read_keypoints(db, image_id):
    row = db.execute(
        "SELECT data FROM keypoints WHERE image_id = ?",
        (image_id,)
    ).fetchone()

    if row is None or row[0] is None:
        return None

    blob = row[0]  # BLOB data
    arr = np.frombuffer(blob, dtype=np.float32)
    # 自动判断维度（4 或 6）
    if arr.size % 6 == 0:
        kps = arr.reshape(-1, 6)
    elif arr.size % 4 == 0:
        kps = arr.reshape(-1, 4)
    else:
        raise ValueError(f"Unknown keypoint dimension: total floats={arr.size}")

    xy = kps[:, :2]   # x, y
    return xy


from pycolmap._core import Device
device = Device.cpu
print(device)

while True:
    key = cv2.waitKey(50) & 0xFF

    # 读取滑块值
    #max_features = cv2.getTrackbarPos("Max Features", "SIFT Feature Extraction")
    #peak_th = cv2.getTrackbarPos("Peak Th x10", "SIFT Feature Extraction") / 10.0
    #edge_th = cv2.getTrackbarPos("Edge Th", "SIFT Feature Extraction")
        # not sift 
    max_image_size = cv2.getTrackbarPos("Max Image Size", "SIFT Feature Extraction")
    num_threads = max(1, cv2.getTrackbarPos("Threads", "SIFT Feature Extraction"))
    # sift
    max_features = cv2.getTrackbarPos("Max Features", "SIFT Feature Extraction")
    first_octave_slider = cv2.getTrackbarPos("First Octave", "SIFT Feature Extraction")
    num_octaves = cv2.getTrackbarPos("Num Octaves", "SIFT Feature Extraction")
    octave_resolution = cv2.getTrackbarPos("Octave Resolution", "SIFT Feature Extraction")
    peak_th = cv2.getTrackbarPos("Peak Th x1000", "SIFT Feature Extraction") / 1000.0
    edge_th = cv2.getTrackbarPos("Edge Th", "SIFT Feature Extraction")
    # first_octave 映射回默认范围 (-1~2)
    first_octave = first_octave_slider - 1
    # sift paramter match
    max_ratio = cv2.getTrackbarPos("Max Ratio x100", "SIFT Feature Extraction") / 100.0
    max_distance = cv2.getTrackbarPos("Max Distance x100", "SIFT Feature Extraction") / 100.0
    cross_check = bool(cv2.getTrackbarPos("Cross Check", "SIFT Feature Extraction"))
    cpu_brute_force_matcher = bool(cv2.getTrackbarPos("CPU Brute Force", "SIFT Feature Extraction"))

    block_size = cv2.getTrackbarPos("Block Size", "SIFT Feature Extraction")
    if key == ord('e'):
        print("开始提取特征：")
        print(f"  max_features={max_features}")
        print(f"  peak_threshold={peak_th}")
        print(f"  edge_threshold={edge_th}")
        print(f"  max_image_size={max_image_size}")
        print(f"  num_threads={num_threads}")
        # 获取当前时间，包括毫秒
        now = datetime.datetime.now()

        # 格式化时间，例如：2023-04-01_15-45-30.123456
        timestamp = now.strftime("%Y-%m-%d_%H-%M-%S.%f")[:-3]  # 去掉毫秒后的最后三位，因为它们通常是000，除非有特殊情况

        # 使用格式化后的时间来命名文件
        filename = f"colmap_{timestamp}.db"

        database_path = os.path.join(workspace_dir, filename)
        file_path = database_path
        if os.path.exists(file_path) and os.path.isfile(file_path):
            os.remove(file_path)
            print(f"{file_path} 已删除")
        else:
            print(f"{file_path} 不存在或不是文件")
        reader_opts = ImageReaderOptions()
        #reader_opts.single_camera_per_folder = True
        # ========================
        # Step 1: 配置特征提取参数
        # ========================
        extraction_options = FeatureExtractionOptions()
        extraction_options.max_image_size = max_image_size
        extraction_options.num_threads = num_threads
        extraction_options.sift.max_num_features = max_features
        extraction_options.sift.first_octave = first_octave
        extraction_options.sift.num_octaves = num_octaves
        #extraction_options.sift.octave_resolution = octave_resolution
        extraction_options.sift.peak_threshold = peak_th
        extraction_options.sift.edge_threshold = edge_th
        image_options = ImageReaderOptions()
        image_options.mask_path = mask_dir
        # ========================
        # Step 2: 提取特征
        # ========================
        pycolmap.extract_features(
            database_path,
            image_dir,
            camera_mode=CameraMode.PER_FOLDER,
            extraction_options=extraction_options,
            reader_options=image_options,
            device=device
        )
        db = pycolmap.Database().open(database_path)
        sum = db.num_keypoints()
        print(f"count:{sum}")
        db.close()
        #continue
        matching_options = FeatureMatchingOptions()
        #matching_options.max_num_matches = 1
        #matching_options.num_threads = 1
        matching_options.guided_matching = True
        matching_options.sift.max_ratio = max_ratio
        matching_options.sift.max_distance = max_distance
        matching_options.sift.cross_check = cross_check
        matching_options.sift.cpu_brute_force_matcher = True
        exhaustive_options = ExhaustivePairingOptions()
        exhaustive_options = block_size
        twoview_options = TwoViewGeometryOptions()
        twoview_options.min_num_inliers = 3
        options = pycolmap.TwoViewGeometryOptions(
            min_num_inliers=15,
            min_E_F_inlier_ratio=0.95,
            max_H_inlier_ratio=0.8,
            watermark_min_inlier_ratio=0.7,
            watermark_border_size=0.1,
            detect_watermark=True,
            multiple_ignore_watermark=True,
            watermark_detection_max_error=4.0,
            filter_stationary_matches=False,
            stationary_matches_max_error=4.0,
            force_H_use=False,
            compute_relative_pose=False,
            multiple_models=False,
            ransac=pycolmap.RANSACOptions(
                max_error=4.0,
                min_inlier_ratio=0.25,
                confidence=0.999,
                dyn_num_trials_multiplier=3.0,
                min_num_trials=100,
                max_num_trials=10000,
                random_seed=-1
            )
        )
        # ========================
        # Step 3: 匹配特征
        # ========================
        pycolmap.match_exhaustive(
            database_path,
            matching_options=matching_options,
            pairing_options=ExhaustivePairingOptions(),
            verification_options=twoview_options,
            device=device
        )
        db = pycolmap.Database().open(database_path)
        images = db.read_all_images()
        #print(images)
        rig_config = pycolmap.read_rig_config()
        pycolmap.apply_rig_config(rig_config, db)
        db.close()
        #
        # ========================
        # Step 4: 从数据库读取匹配点
        # ========================
        import sqlite3
        conn = sqlite3.connect(database_path)
        db = conn.cursor()
        image1_name = "192.168.1.210.jpg"
        image2_name = "192.168.1.222.jpg"
        image1_id = db.execute("SELECT image_id FROM images WHERE name = ?", (image1_name,)).fetchone()
        image2_id = db.execute("SELECT image_id FROM images WHERE name = ?", (image2_name,)).fetchone()
        
        if image1_id is None or image2_id is None:
            print("图片未在数据库中找到")
            exit()

        image_id1 = image1_id[0]
        image_id2 = image2_id[0]
        image1_id = int(image_id1)
        image2_id = int(image_id2)
 
        pair_id2 = pycolmap.image_pair_to_pair_id(image1_id,image2_id)
        print(f"image1_id:{image1_id},image2_id:{image2_id},pair_id:{pair_id2}")
        # 获取匹配对
        matches_rows = db.execute("SELECT data FROM matches WHERE pair_id = ?",(pair_id2,)).fetchone()
        
        kps1 = read_keypoints(db, image1_id)
        kps2 = read_keypoints(db, image2_id)
        
        # ========================
        # Step 5: 可视化匹配点
        # ========================
        img1_bgr = cv2.imread(os.path.join(image_dir, image1_name))
        img2_bgr = cv2.imread(os.path.join(image_dir, image2_name))
        mask1_bgr = cv2.imread(os.path.join(mask_dir, f"{image1_name}.png"), cv2.IMREAD_GRAYSCALE)
        mask2_bgr = cv2.imread(os.path.join(mask_dir, f"{image2_name}.png"), cv2.IMREAD_GRAYSCALE)
        mask1_bgr = (mask1_bgr > 0).astype(np.uint8)
        mask2_bgr = (mask2_bgr > 0).astype(np.uint8)
        h1, w1 = img1_bgr.shape[:2]
        h2, w2 = img2_bgr.shape[:2]
        out = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)
        out[:h1, :w1] = img1_bgr
        out[:h2, w1:w1 + w2] = img2_bgr
        #mask_out = np.zeros((max(h1, h2), w1 + w2), dtype=np.uint8)
        #mask_out[:h1, :w1] = mask1_bgr
        #mask_out[:h2, w1:w1 + w2] = mask2_bgr
        #kernel = np.ones((10, 10), np.uint8)
        #mask_out = cv2.erode(mask_out, kernel, iterations=1)
        #out = cv2.bitwise_and(out, out, mask=mask_out)
        if matches_rows is None or matches_rows[0] is None:
            print("未找到匹配点")
        else:
            blob = matches_rows[0]  # bytes
            matches = np.frombuffer(blob, dtype=np.uint32).reshape(-1, 2)
            print("Match count:", matches.shape[0])
            print(matches)
        db_db = pycolmap.Database().open(database_path)
        with pycolmap.DatabaseTransaction(db_db):
            matches_db = db_db.read_matches(image1_id,image2_id)
            if True:
                db_db.clear_matches()
                #rematches = np.array([
                #    [0, 0],
                #    [6, 3],
                #    [1, 5],
                #], dtype=np.uint32)
                rematches = np.delete(matches_db, 7, axis=0)
                db_db.write_matches(image_id1=image1_id, image_id2=image2_id, matches=rematches)
            matches_db = db_db.read_matches(image1_id,image2_id)
        print(matches_db)
        current_index = 0
        for idx1, idx2 in matches_db:
            (x1, y1) = kps1[idx1]
            (x2, y2) = kps2[idx2]
            cv2.line(out, (int(x1), int(y1)), (int(x2) + w1, int(y2)), (0, 0, 255), 1)
            mx = int((x1 + (x2 + w1)) / 2)
            my = int((y1 + y2) / 2)
            cv2.putText(out,str(current_index),(mx, my),cv2.FONT_HERSHEY_SIMPLEX,0.4,(255, 0, 0),1,cv2.LINE_AA)
            current_index = current_index + 1
        if not kps1 is None:
            index = 0
            for (x, y) in kps1:
                cv2.circle(out, (int(x), int(y)), 3, (0, 255, 0), -1)
                #cv2.putText(out, f"{index} ", (int(x)+index*20, int(y)), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                index = index + 1
            print(f"kps1:{len(kps1)}")    
        if not kps2 is None:
            index = 0
            for (x, y) in kps2:
                cv2.circle(out, (int(x) + w1, int(y)), 3, (0, 255, 0), -1)
                #cv2.putText(out, f"{index} ", (int(x)+w1+index*20, int(y)), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                index = index + 1
            print(f"kps2:{len(kps2)}")    
        cv2.imshow("image",out)
        if key == ord('q'):
            break
cv2.destroyAllWindows()
