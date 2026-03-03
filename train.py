import os
# 指定显卡，根据您服务器实际空闲情况修改
os.environ["CUDA_VISIBLE_DEVICES"] = '2'

from argparse import ArgumentParser
import pytorch_lightning as pl
from omegaconf import OmegaConf
import torch
from torchvision import transforms
from torch.utils.data import ConcatDataset, DataLoader

# 导入数据集类
from dataset.data_LSDIR import MyDataset as DatasetLSDIR
from dataset.data_Flicker import MyDataset2 as DatasetFlicker
from utils.common import instantiate_from_config, load_state_dict

def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, default='./configs/train_zc_eps.yaml')
    parser.add_argument(
        "--patch-size",
        type=int,
        nargs=2,
        default=(512, 512),
        help="Size of the patches to be cropped (default: %(default)s)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=4, help="Batch size (default: %(default)s)"
    )
    args = parser.parse_args()
    
    config = OmegaConf.load(args.config)
    # pl.seed_everything(config.lightning.seed, workers=True)
    
    # 定义预处理
    train_transforms = transforms.Compose([
        transforms.Resize(512), 
        transforms.CenterCrop(args.patch_size),  
        transforms.ToTensor() 
    ])
        
    # ================= 核心修改区域 =================
    print("🚀 正在初始化数据集...")

    # 1. 加载 LSDIR (8万+张)
    print("   - Loading LSDIR...")
    dataset_lsdir = DatasetLSDIR(train_transforms)
    print(f"   ✅ LSDIR 就绪: {len(dataset_lsdir)} 张图片")

    # 2. 加载 Flicker (2万张)
    print("   - Loading Flicker2W...")
    dataset_flicker = DatasetFlicker(train_transforms)
    print(f"   ✅ Flicker 就绪: {len(dataset_flicker)} 张图片")

    # 3. 合并数据集
    final_dataset = ConcatDataset([dataset_lsdir, dataset_flicker])
    total_len = len(final_dataset)
    print(f"📊 [最终统计] 混合数据集总数: {total_len} 张")
    print(f"============================================")
    # ===============================================

    # DataLoader (num_workers 根据 CPU 核心数调整，通常 4-8)
    dataloader = DataLoader(final_dataset, num_workers=8, batch_size=args.batch_size, shuffle=True)

    model = instantiate_from_config(OmegaConf.load(config.model.config))
    
    # 恢复权重
    if config.model.get("resume"):
        print(f"📥 正在加载预训练权重: {config.model.resume}")
        load_state_dict(model, torch.load(config.model.resume, map_location="cuda"), strict=True)
    
    callbacks = []
    for callback_config in config.lightning.callbacks:
        callbacks.append(instantiate_from_config(callback_config))
    
    trainer = pl.Trainer(callbacks=callbacks, **config.lightning.trainer)
    trainer.fit(model, dataloader)


if __name__ == "__main__":
    main()