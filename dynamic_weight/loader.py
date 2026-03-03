import torch
import numpy as np
import torch.nn as nn
from scipy.io import loadmat
import cv2 as cv
from torch.utils.data import DataLoader
import os
from sklearn.decomposition import PCA
from PIL import Image
from torchvision import transforms
import random
from scipy.io import savemat
from sklearn.decomposition import PCA


class Dataset_2(nn.Module):
    def __init__(self, cemlabel, data, mode, channel=189, padding=2, nums=500, input_spectral='target1'):
        super(Dataset_2, self).__init__()
        self.channel = channel
        self.mode = mode
        # self.filename_T1 = name1
        self.filename_data = data
        self.PCA = PCA(n_components=1)
        self.nums = nums
        self.padding = padding
        self.cemlabel = cemlabel
        self.I = loadmat(os.path.join(self.filename_data))['data']
        self.h, self.w = self.I.shape[0], self.I.shape[1]
        self.input_spectral = loadmat('./data/Salinas_targets_spectral.mat')[input_spectral]
        # self.input_spectral = loadmat('./data/X3/X3_targets_spectral.mat')[input_spectral]
        #self.input_spectral = loadmat('./data/X4_targets_spectral.mat')[input_spectral]
        # random.seed(1)

        if self.mode == "train_1":
            self.whole_pointt = loadmat(os.path.join(self.cemlabel))['cem_1'].reshape(-1, 1)
            # self.whole_pointt = loadmat(os.path.join(self.filename_data))['label'].reshape(-1, 1)
            T_Changed_p = list(np.where(self.whole_pointt == 1)[0])
            T_NChanged_p = list(np.where(self.whole_pointt == 0)[0])
            T_Changed_point = random.sample(T_Changed_p, np.ceil(len(T_Changed_p) * 0.5).astype('int32'))
            T_NChanged_point = random.sample(T_NChanged_p, np.ceil(len(T_NChanged_p) * 0.007).astype('int32'))
            self.random_point = T_Changed_point + T_NChanged_point #包含了所有用于训练的随即点索引
            self.whole_pointt = self.whole_pointt.reshape(self.h, self.w)
            self.label = np.zeros_like(self.whole_pointt)
            self.label[self.whole_pointt == 1] = 1
            # savemat('post_0.005_label_New.mat', {'output': self.random_point})
        if self.mode == "train_2":
            self.whole_pointt = loadmat(os.path.join(self.cemlabel))['cem_2'].reshape(-1, 1)
            # self.whole_pointt = loadmat(os.path.join(self.filename_data))['label_2'].reshape(-1, 1)
            T_b = list(np.where(self.whole_pointt == 0)[0])
            T_2 = list(np.where(self.whole_pointt == 2)[0])
            T0 = random.sample(T_b, np.ceil(len(T_b) * 0.007).astype('int32'))
            T2 = random.sample(T_2, np.ceil(len(T_2) * 0.5).astype('int32'))
            self.random_point = T0 + T2
            self.whole_pointt = self.whole_pointt.reshape(self.h, self.w)
            self.label = np.zeros_like(self.whole_pointt)
            self.label[self.whole_pointt == 2] = 1
        if self.mode == "train_3":
            self.whole_pointt = loadmat(os.path.join(self.cemlabel))['cem_3'].reshape(-1, 1)
            # self.whole_pointt = loadmat(os.path.join(self.filename_data))['label'].reshape(-1, 1)
            T_b = list(np.where(self.whole_pointt == 0)[0])
            T_3 = list(np.where(self.whole_pointt == 3)[0])
            T0 = random.sample(T_b, np.ceil(len(T_b) * 0.007).astype('int32'))
            T3 = random.sample(T_3, np.ceil(len(T_3) * 0.5).astype('int32'))
            self.random_point = T0 + T3
            self.whole_pointt = self.whole_pointt.reshape(self.h, self.w)
            self.label = np.zeros_like(self.whole_pointt)
            self.label[self.whole_pointt == 3] = 1
        if self.mode == "train_4":
            self.whole_pointt = loadmat(os.path.join(self.cemlabel))['cem_4'].reshape(-1, 1)
            T_b = list(np.where(self.whole_pointt == 0)[0])
            T_4 = list(np.where(self.whole_pointt == 4)[0])
            T0 = random.sample(T_b, np.ceil(len(T_b) * 0.007).astype('int32'))
            T4 = random.sample(T_4, np.ceil(len(T_4) * 0.5).astype('int32'))
            self.random_point = T0 + T4
            self.whole_pointt = self.whole_pointt.reshape(self.h, self.w)
            self.label = np.zeros_like(self.whole_pointt)
            self.label[self.whole_pointt == 4] = 1
        if self.mode == "test_1":
            self.whole_pointt = loadmat(os.path.join(self.filename_data))['label'].reshape(-1, 1)
            self.whole_pointt = self.whole_pointt.reshape(self.h, self.w)
            self.label = np.zeros_like(self.whole_pointt)
            self.label[self.whole_pointt == 1] = 1
            self.random_point = list(range(self.h * self.w))
        if self.mode == "test_2":
            self.whole_pointt = loadmat(os.path.join(self.filename_data))['label'].reshape(-1, 1)
            self.whole_pointt = self.whole_pointt.reshape(self.h, self.w)
            self.label = np.zeros_like(self.whole_pointt)
            self.label[self.whole_pointt == 2] = 1
            self.random_point = list(range(self.h * self.w))
        if self.mode == "test_3":
            self.whole_pointt = loadmat(os.path.join(self.filename_data))['label'].reshape(-1, 1)
            self.whole_pointt = self.whole_pointt.reshape(self.h, self.w)
            self.label = np.zeros_like(self.whole_pointt)
            self.label[self.whole_pointt == 3] = 1
            self.random_point = list(range(self.h * self.w))
        if self.mode == "test_4":
            self.whole_pointt = loadmat(os.path.join(self.filename_data))['label'].reshape(-1, 1)
            self.whole_pointt = self.whole_pointt.reshape(self.h, self.w)
            self.label = np.zeros_like(self.whole_pointt)
            self.label[self.whole_pointt == 4] = 1
            self.random_point = list(range(self.h * self.w))

    def __len__(self):
        return len(self.random_point)

    def __getitem__(self, index):

        original_i = int((self.random_point[index] / self.w))
        original_j = (self.random_point[index] - original_i * self.w)
        new_i = original_i + self.padding
        new_j = original_j + self.padding
        label_R = self.label[original_i, original_j]
        imgr = self.I[new_i, new_j, :].astype(np.float32)# 从高光谱图像 self.I 中提取新坐标 (new_i, new_j) 处的光谱数据。
        imgR = torch.from_numpy(imgr.reshape(imgr.shape[0], 1, 1)) #将提取的光谱数据转换为浮点型，并调整形状为 (C, 1, 1)，其中 C 是波段数。
        input = torch.from_numpy(self.input_spectral).unsqueeze(2) # 将目标光谱转换为tensor类型
        data = imgR - input
        return input, imgR, label_R # 分别返回：目标光谱（C，1，1）、该位置对应的提取的光谱数据（C，1，1）、该位置对应的标签值


class Dataset_ood(nn.Module):
    def __init__(self, cemlabel, data, mode, channel, id, phase='initial'): #"id": 加载属于目标类别的光谱曲线（分布内数据）。"ood": 加载不属于目标类别的光谱曲线（分布外数据）。"train": 加载训练集中的目标类别光谱曲线。"prototype": 加载原型数据（通常是从 .mat 文件中读取的光谱曲线）。
        super(Dataset_ood, self).__init__()
        self.mode = mode
        self.channel = channel
        self.id = id

        if mode == "id":
            # 加载属于A类的光谱曲线
            self.cemlabel = loadmat(cemlabel)[phase].ravel()  # 确保 cemlabel 是一维数组 使用scipy.io.loadmat加载.mat文件中的标签数据；[phase]表示从文件中提取指定键对应的值；.ravel()将数组展平为一维数组。.ravel()展平后，修改展平后的同时会改变展平前的；.flatten()展平后，修改展平后的不会改变展平前的。
            self.data = loadmat(data)['data']  # 真实数据
            self.indices = [i for i, label in enumerate(self.cemlabel) if label == self.id] # 遍历self.cemlabel中的每个标签，筛选出与目标类别self.id匹配的索引，将匹配的索引放在列表self.indices中。
            self.indices = random.sample(self.indices, int(len(self.indices) * 0.01)) # 对self.indices中的索引进行随机采样，采样数量为原索引数量的1%。
        elif mode == "ood":
            # 加载不属于A类的光谱曲线
            self.cemlabel = loadmat(cemlabel)[phase].ravel()  # 确保 cemlabel 是一维数组
            self.data = loadmat(data)['data']  # 真实数据
            self.indices = [i for i, label in enumerate(self.cemlabel) if label != self.id]#这里的id是动态模型的index
            self.indices = random.sample(self.indices, int(len(self.indices) * 0.001))
        elif mode == "train":
            # 加载训练集的光谱曲线
            self.cemlabel = loadmat(cemlabel)[phase].ravel()  # 确保 cemlabel 是一维数组
            self.data = loadmat(data)['data']  # 真实数据
            self.indices = [i for i, label in enumerate(self.cemlabel) if label == self.id] #这里的id是随着循环（1-4）
            self.indices = random.sample(self.indices, int(len(self.indices) * 0.01))
        elif mode == "prototype": # 原型数据通常是从 .mat 文件中读取的目标类别的平均光谱曲线。
            # 原型数据的光谱曲线
            self.indices = [0]
            old_data = loadmat(data)['prototype']
            self.data = np.transpose(old_data, (2, 1, 0))
            self.cemlabel = [1]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        index = self.indices[idx]
        h, w, c = self.data.shape
        reshaped_data = np.reshape(self.data, (h * w, c))
        data = reshaped_data[index]
        label = self.cemlabel[index]
        return torch.tensor(data, dtype=torch.float32), torch.tensor(label, dtype=torch.long) #返回（C，）一条光谱曲线和标量，标签值


if __name__ == "__main__":
    # pass
    db = Dataset_2(cemlabel='dataset/X3_cem_1.mat', data="dataset/Xijing_3.mat",
                   mode="train_1",
                   channel=64,
                   padding=0)

    train_data = DataLoader(db, batch_size=16, shuffle=True, num_workers=8, pin_memory=True)
    for step, (imgR, label_R) in enumerate(train_data):
        print("step: %d" % (step + 1), imgR.shape, label_R)
        # print("step: %d" % (step + 1), label_R)
        # if (label_R.bool()):
        #     print("step: %d" % (step + 1), label_R)
