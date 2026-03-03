# config.py
import os
from torchvision import transforms

use_gpu=True
gpu_name=0
gpu_name2 = 3

# pre_model=os.path.join('pth','model.pth')
pre_model = "/media/xd132/USER/CYH/cyh代码/MTD_Net/pre_train_log/model_stage1_epoch1000.pth"
save_path="/media/xd132/USER/CYH/cyh代码/MTD_Net/pre_train_log/"
save_path_xijing3="/media/xd132/USER/CYH/cyh代码/MTD_Net/baseline/save_path/"
save_path_xijing2="/media/xd132/USER/CYH/cyh代码/MTD_Net/xijing2_log/"
save_path_houston="/media/xd132/USER/CYH/cyh代码/MTD_Net/Houston_log/"
save_path_ablation_Finetune = "/media/xd132/USER/CYH/cyh代码/MTD-Net/ablation/Finetune/save_path/"

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(32),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
    transforms.RandomGrayscale(p=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010])])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010])])
