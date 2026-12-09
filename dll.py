import ctypes
import os
import sys
import traceback
import contextlib
import ctypes
import importlib
import platform
import textwrap
from pathlib import Path
from typing import TYPE_CHECKING

# _core.pyd 路径
#pyd_path = r"C:\Users\libin\anaconda3\envs\LightGlue\Lib\site-packages\pycolmap\_core.cp311-win_amd64.pyd"
#pyd_path2 = r"C:\Users\libin\anaconda3\envs\LightGlue\Lib\site-packages\_core.cp311-win_amd64.pyd"
pyd_path = r"C:\Users\libin\anaconda3\envs\my_modify_coides\Lib\site-packages\pycolmap\_core.cp311-win_amd64.pyd"
pyd_path2 = r"C:\Users\libin\anaconda3\envs\my_modify_coides\Lib\site-packages\_core.cp311-win_amd64.pyd"
# 注册依赖 DLL 目录
libs_dir = os.path.join(os.path.dirname(pyd_path2), "pycolmap.libs")
if os.path.isdir(libs_dir):
    os.add_dll_directory(libs_dir)
def check_files_exist(files):
    """
    检查文件列表是否存在
    :param files: 文件路径列表
    """
    for f in files:
        if os.path.isfile(f):
            print(f"✅ 存在: {f}")
        else:
            print(f"❌ 缺失: {f}")
def _preload_cuda_lib(module_name: str, lib_name: str):
    """Preload a single library."""
    try:
        module = importlib.import_module(module_name)
    except ImportError:
        return
    else:
        # TODO: update the logic to handle CUDA 13,
        # using as reference https://github.com/pytorch/pytorch/pull/163661.

        # Resolve the library directory robustly
        if module_file_path := getattr(module, "__file__", None):
            lib_dir = Path(module_file_path).parent
        elif paths := getattr(module, "__path__", None):
            # Implicit namespace packages have __path__ but no __file__
            lib_dir = Path(list(paths)[0])
        else:
            return
        #he pattern
        if lib_path := next((lib_dir / "lib").glob(lib_name), None):
            with contextlib.suppress(OSError):
                ctypes.CDLL(str(lib_path))


def _preload_cuda_deps():
    """Preloads CUDA dependencies from pip packages on Linux."""
    if platform.system() != "Linux":
        return
    cuda_libs = {
        "nvidia.cuda_runtime": "libcudart.so.*[0-9]",
        "nvidia.curand": "libcurand.so.*[0-9]",
    }
    for module_name, lib_glob in cuda_libs.items():
        _preload_cuda_lib(module_name, lib_glob)


_preload_cuda_deps()
# 尝试加载 DLL
try:
    check_files_exist([pyd_path])
    ctypes.WinDLL(pyd_path)
    print("DLL 加载成功")
except OSError as e:
    print("加载失败，缺失 DLL 或模块：", e)
    traceback.print_exc()