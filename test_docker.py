import requests
import subprocess

# 待检查镜像列表
images = [
    "nvidia/cuda:12.1.105-cudnn8-devel-ubuntu22.04",
    "python:3.11",
    "tensorflow/tensorflow:2.14.0"
]

HUB_API = "https://hub.docker.com/v2/repositories/"


def get_repo_info(image):
    """获取 Docker Hub 仓库信息"""
    # 解析仓库和标签
    if ":" in image:
        repo, tag = image.split(":")
    else:
        repo, tag = image, "latest"

    url = f"{HUB_API}{repo}/tags/{tag}/"
    resp = requests.get(url)
    if resp.status_code == 200:
        data = resp.json()
        return {
            "exists": True,
            "last_updated": data.get("last_updated"),
            "images": data.get("images"),
            "tag_name": data.get("name"),
        }
    else:
        return {"exists": False}


def check_pull(image):
    """检查镜像是否可拉取"""
    try:
        subprocess.run(
            ["docker", "pull", image],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        return True
    except subprocess.CalledProcessError:
        return False


for img in images:
    print(f"检查镜像: {img}")

    # 1. 可拉取性
    can_pull = check_pull(img)
    print(f"  可拉取: {'✅' if can_pull else '❌'}")

    # 2. 仓库信息
    info = get_repo_info(img)
    if info["exists"]:
        print(f"  标签存在: ✅")
        print(f"  最近更新时间: {info['last_updated']}")
        print(f"  支持架构: {[i['architecture'] for i in info['images'] if 'architecture' in i]}")
    else:
        print(f"  标签存在: ❌")

    print("-" * 40)