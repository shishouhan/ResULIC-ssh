# import json
# import os
# from PIL import Image
# from torch.utils.data import Dataset
# import random

# class MyDataset2(Dataset):
#     def __init__(self, transform=None):
        
#         json_path = '/home/shenbin/data/shi/code/ResULIC-main/dataset/prompt_flicker.json'
#         with open(json_path, 'r') as f:
#             self.data = json.load(f)
        
#         self.image_paths = list(self.data.keys())
#         self.prompts = [self.data[path][0] for path in self.image_paths]  

#         self.transform = transform

#     def __len__(self):

#         return len(self.image_paths)

#     def __getitem__(self, idx):

#         image_path = self.image_paths[idx]
#         prompt = self.prompts[idx]

#         if random.random() < 0.3:
#             prompt = ""

#         img = Image.open(image_path).convert("RGB")

#         if self.transform:
#             img = self.transform(img)

#         img = img * 2 - 1

#         return dict(jpg=img, txt=prompt, hint=img)

import json
import os
from PIL import Image
from torch.utils.data import Dataset
import random

class MyDataset2(Dataset):
    def __init__(self, transform=None):
        # ================= 修改点 1：定义路径 =================
        # 指向代码目录下的 prompt_flicker.json 文件
        json_path = '/home/shenbin/data/shi/code/ResULIC-main/dataset/prompt_flicker.json'
        
        # 【核心修改】硬编码指向Flicker2W数据集真实图片文件夹
        self.image_root = '/home/shenbin/data/shi/Datasets/flicker_2W_images'
        # ====================================================

        print(f"[Flicker] 正在加载 JSON: {json_path}")
        
        # 检查图片文件夹是否存在，防止路径填错导致后面报错难查
        if not os.path.exists(self.image_root):
            raise ValueError(f"❌ 致命错误：找不到图片文件夹 {self.image_root}，请检查路径拼写！")

        # 加载 JSON 数据
        with open(json_path, 'r') as f:
            self.data = json.load(f)
        
        # data.keys() 是旧的路径，data[path][0] 是对应的文本描述
        self.image_paths = list(self.data.keys())
        self.prompts = [self.data[path][0] for path in self.image_paths]  
        
        print(f"✅ [Flicker] 成功加载索引，共 {len(self.image_paths)} 条数据")

        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # ================= 修改点 2：智能路径重组 =================
        # 1. 从 JSON 里拿到旧路径，例如: "D:/Data/Flickr2W/00001.png"
        original_path = self.image_paths[idx]
        
        # 2. 只提取文件名，例如: "00001.png"
        # 这一步是关键！它帮我们忽略掉了作者原本的目录结构
        file_name = os.path.basename(original_path)
        
        # 3. 拼接到您的真实路径，变成: "/home/shenbin/.../flicker_2W_images/00001.png"
        image_path = os.path.join(self.image_root, file_name)
        # ========================================================
        
        prompt = self.prompts[idx]

        # ================= 修改点 3：Prompt 随机丢弃策略 =================
        # 为了让模型在没有文本提示时也能工作（无条件生成能力），
        # 训练时有 30% 的概率把提示词设为空字符串。这是多模态训练的标准操作。
        if random.random() < 0.3:
            prompt = ""

        try:
            # 读取图片并转为 RGB (防止有灰度图导致通道数不对)
            img = Image.open(image_path).convert("RGB")
        except Exception as e:
            # ================= 修改点 4：容错机制 =================
            # 如果某张图真的损坏了，不要让训练崩溃停止，而是打印警告并返回一张黑图
            # 这样您可以跑完训练后再去处理坏图
            print(f"⚠️ Warning: 无法读取图片 {image_path}, 错误: {e}")
            img = Image.new('RGB', (512, 512))

        if self.transform:
            img = self.transform(img)

        # 归一化到 [-1, 1] 区间，这是 Diffusion 模型的标准输入要求
        img = img * 2 - 1

        # 返回字典：jpg是图像张量，txt是文本描述，hint是图像本身(作为Condition)
        return dict(jpg=img, txt=prompt, hint=img)