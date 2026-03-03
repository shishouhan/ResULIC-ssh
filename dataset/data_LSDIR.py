# import json
# import cv2
# import numpy as np
# from PIL import Image
# import torch
# import random
# from torch.utils.data import Dataset


# class MyDataset(Dataset):
#     def __init__(self, transform=None):
#         self.data = []
#         with open('/workspace/test/ProSrc/data/LSDIR/prompt1.json', 'rt') as f:
#             self.data = json.load(f)
#         self.transform = transform

#     def __len__(self):
#         return len(self.data)

#     def __getitem__(self, idx):
#         item = self.data[idx]

#         #source_filename = item['source']
#         target_filename = item['target']
#         prompt = item['prompt']
#         if random.random() < 0.3:
#             prompt = ""
#         img = Image.open(target_filename).convert("RGB")
#         target = self.transform(img)
#         target = target * 2 - 1

#         return dict(jpg=target, txt=prompt, hint=target)
import json
import os
from PIL import Image
from torch.utils.data import Dataset
import random

class MyDataset(Dataset):
    def __init__(self, transform=None):
        # 1. JSON 路径
        json_path = '/home/shenbin/data/shi/code/ResULIC-main/dataset/prompt_lsdir.json'
        
        # 2. 图片根目录
        self.image_root = '/home/shenbin/data/shi/Datasets/LSDIR/images'
        
        print(f"📂 [LSDIR] 正在初始化...")
        print(f"   - JSON: {json_path}")
        print(f"   - Root: {self.image_root}")

        if not os.path.exists(self.image_root):
            raise ValueError(f"❌ 错误：找不到图片目录 {self.image_root}")

        # =================【步骤1：建立物理文件索引】=================
        # 扫描所有子文件夹，建立 "文件名 -> 真实绝对路径" 的映射
        print("🔍 正在扫描子文件夹建立索引 (约需几秒钟)...")
        self.path_map = {}
        file_count = 0
        for root, dirs, files in os.walk(self.image_root):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                    # 关键：只用文件名做 Key (例如 '0057129.png')
                    self.path_map[file] = os.path.join(root, file)
                    file_count += 1
        print(f"✅ 索引建立完成！磁盘上共找到 {file_count} 张图片。")
        
        # =================【步骤2：解析 JSON 并匹配】=================
        with open(json_path, 'r') as f:
            self.data_list = json.load(f) # 这是一个列表 List
        
        self.final_images = []
        self.final_prompts = []
        
        print(f"🔄 正在匹配 JSON ({len(self.data_list)}条) 与 磁盘文件...")
        
        matched_count = 0
        for item in self.data_list:
            # 1. 从 JSON 里的伪路径提取文件名
            # "/your_LSDIR_path/.../0057129.png" -> "0057129.png"
            fake_path = item['target'] 
            filename = os.path.basename(fake_path)
            
            # 2. 尝试在物理索引里找这个文件
            real_path = self.path_map.get(filename)
            
            if real_path:
                self.final_images.append(real_path)
                self.final_prompts.append(item['prompt'])
                matched_count += 1
            # else:
            #     print(f"⚠️ 警告：JSON里有文件 {filename} 但磁盘上没找到，跳过。")

        print(f"✅ 匹配完成！有效训练数据: {matched_count} 张 (丢弃了 {len(self.data_list) - matched_count} 张找不到的文件)")

        self.transform = transform

    def __len__(self):
        return len(self.final_images)

    def __getitem__(self, idx):
        # 直接取准备好的真实路径和 prompt
        image_path = self.final_images[idx]
        prompt = self.final_prompts[idx]
        
        # 随机丢弃 prompt (做 classifier-free guidance 训练)
        if random.random() < 0.3:
            prompt = ""

        try:
            img = Image.open(image_path).convert("RGB")
        except Exception as e:
            # 极低概率：文件坏了
            print(f"❌ 读取错误: {image_path}")
            img = Image.new('RGB', (512, 512))

        if self.transform:
            img = self.transform(img)

        img = img * 2 - 1

        return dict(jpg=img, txt=prompt, hint=img)