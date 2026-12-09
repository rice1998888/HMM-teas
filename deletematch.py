import os
pyd_dll = r"C:\Users\libin\Documents\git\colmap\vcpkg_installed\x64-windows\bin"
os.add_dll_directory(pyd_dll)
import pycolmap
from pycolmap._core import  CameraMode, ImageReaderOptions, Device, FeatureExtractionOptions, FeatureMatchingOptions, ExhaustivePairingOptions, TwoViewGeometryOptions, Database
import datetime
from pycolmap._core import Device

device = Device.cuda
#device = Device.cpu
print(device)

image_dir = "C:\\Users\\libin\\Documents\\git\\colmap\\colmap_yuanxiang\\images"
workspace_dir = "C:\\Users\\libin\\Documents\\git\\colmap\\colmap_yuanxiang\\projects"
now = datetime.datetime.now()
timestamp = now.strftime("%Y-%m-%d_%H-%M-%S.%f")[:-3]  # 去掉毫秒后的最后三位，因为它们通常是000，除非有特殊情况
#filename = f"colmap_{timestamp}.db"
filename = "dbimage_9_5.db"

database_path = os.path.join(workspace_dir, filename)
db = pycolmap.Database().open(database_path)
imageNames = [f"rig1/camera01/image00{i+1:02d}.jpg" for i in range(9)]
image_ids = [db.read_image_with_name(imageName).image_id for imageName in imageNames]
for i in image_ids:
    for j in image_ids:
        if i == j:
            continue
        db.delete_matches(i,j)
        db.delete_two_view_geometry(i,j)
db.close()
