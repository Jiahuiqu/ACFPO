import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.resnet import resnet50
import numpy as np
from scipy.io import loadmat

device = torch.device("cuda:1")  # 或者 "cpu"
# tensor_on_cpu = tensor_on_gpu.to(device)

class Model_1(nn.Module):
    def __init__(self):
        super(Model_1, self).__init__()

        self.f = []

        for name, module in resnet50().named_children():
            if name == 'conv1':
                module = nn.Conv2d(224, 64, kernel_size=3, stride=1, padding=1, bias=False) # xijing3 130||salinas 224
            if not isinstance(module, nn.Linear) and not isinstance(module, nn.MaxPool2d):
                self.f.append(module)
        # encoder
        self.fl = nn.Sequential(*self.f)
        # projection head
        self.fc1 = nn.Sequential(nn.Linear(2048, 512, bias=False),
                               nn.BatchNorm1d(512),
                               nn.ReLU(inplace=True),
                               nn.Linear(512, 2, bias=True))

    def forward(self, x):
        x = self.fl(x)
        feature = torch.flatten(x, start_dim=1)
        out = self.fc1(feature)
        return F.normalize(feature, dim=-1), F.normalize(out, dim=-1)#目的为了使向量的模长为1，常用于对比学习或嵌入空间中的相似度计算。


# stage two ,supervised learning
class Model_2(torch.nn.Module):
    def __init__(self, num_class):
        super(Model_2, self).__init__()
        # encoder
        self.f = Model_1().fl
        # classifier 线性分类器
        self.fc2 = nn.Sequential(nn.Linear(2048, 512, bias=False),
                               nn.BatchNorm1d(512),
                               nn.ReLU(inplace=True),
                               nn.Linear(512, num_class, bias=True))
        # self.fc2 = nn.Linear(2048, num_class, bias=True)
        # ISC 增量式光谱分类器
        # self.fc = SimCLRStage2.isc()

        # 冻结编码器
        # for param in self.f.parameters():
        #     param.requires_grad = False

    def euclidean_distance(x1, x2):
        # 计算欧式距离
        return np.sqrt(np.sum((x1 - x2) ** 2))

    def softmax(scores):
        # 计算softmax概率
        exp_scores = np.exp(scores)
        return exp_scores / exp_scores.sum()

    def isc(features, class_centers):
        # 计算与各个类别中心的欧式距离
        distances = [Model_2.euclidean_distance(features, center) for center in class_centers]

        # 计算相似度得分，取相反数（更大的距离得分更低）
        similarity_scores = [-dist for dist in distances]

        # 计算softmax概率
        class_probabilities = Model_2.softmax(similarity_scores)
        predicted_class = np.argmax(class_probabilities)

        return class_probabilities, predicted_class


    def forward(self, x):
        # print(x)
        # x
        # xx = self.f(x)
        # center = []
        # y1 = loadmat("/media/xd132/USER/CYH/cyh代码/MTD_Net/center_1.mat")['target_1']
        # b1 = loadmat("/media/xd132/USER/CYH/cyh代码/MTD_Net/center_1.mat")['background_1']
        # y1 = y1.astype(np.float32)
        # y1 = torch.from_numpy(y1.reshape(1, y1.shape[0], 1, 1)).to(device)
        # yy1 = y1.repeat(batch_size, 1, 1, 1)
        # y = self.f(yy1)
        # b1 = b1.astype(np.float32)
        # b1 = torch.from_numpy(b1.reshape(1, b1.shape[0], 1, 1)).to(device)
        # bb1 = b1.repeat(batch_size, 1, 1, 1)
        # b = self.f(bb1)
        # center.append(y)
        # center.append(b)
        # center_tensor = torch.stack(center, dim=0)
        # flattened_tensor = center_tensor.view(center_tensor.size(0), -1)
        # print(flattened_tensor.shape)
        # x_feature = torch.flatten(xx, start_dim=1)
        # y_feature = torch.flatten(flattened_tensor, start_dim=1)
        # _, out = SimCLRStage2.isc(x_feature, y_feature[:,0:2048])
        x = self.f(x)
        feature = torch.flatten(x, start_dim=1)
        out = self.fc2(feature)
        return F.normalize(feature, dim=-1), F.normalize(out, dim=-1) #目的为了使向量的模长为1，常用于对比学习或嵌入空间中的相似度计算。

class SimCLRStage3(torch.nn.Module):
    def __init__(self, num_class):
        super(SimCLRStage3, self).__init__()
        # encoder
        self.f = Model_1().fl
        # classifier 线性分类器
        self.fc3 = nn.Sequential(nn.Linear(2048, 512, bias=False),
                               nn.BatchNorm1d(512),
                               nn.ReLU(inplace=True),
                               nn.Linear(512, num_class, bias=True))
        # self.fc2 = nn.Linear(2048, num_class, bias=True)
        # ISC 增量式光谱分类器
        # self.fc = SimCLRStage2.isc()

        # 冻结编码器
        # for param in self.f.parameters():
        #     param.requires_grad = False

    def forward(self, x):
        x = self.f(x)
        feature = torch.flatten(x, start_dim=1)
        out = self.fc3(feature)
        return F.normalize(feature, dim=-1), F.normalize(out, dim=-1)

class SimCLRStage4(torch.nn.Module):
    def __init__(self, num_class):
        super(SimCLRStage4, self).__init__()
        # encoder
        self.f = Model_1().fl
        # classifier 线性分类器
        self.fc4 = nn.Sequential(nn.Linear(2048, 512, bias=False),
                               nn.BatchNorm1d(512),
                               nn.ReLU(inplace=True),
                               nn.Linear(512, num_class, bias=True))
        # self.fc2 = nn.Linear(2048, num_class, bias=True)
        # ISC 增量式光谱分类器
        # self.fc = SimCLRStage2.isc()

        # 冻结编码器
        # for param in self.f.parameters():
        #     param.requires_grad = False

    def forward(self, x):
        x = self.f(x)
        feature = torch.flatten(x, start_dim=1)
        out = self.fc4(feature)
        return F.normalize(feature, dim=-1), F.normalize(out, dim=-1)

class Loss(torch.nn.Module): #自定义的对比学习损失函数，通常用于自监督学习任务，例如SimCLR或者其他基于对比学习的模型。
    def __init__(self):
        super(Loss, self).__init__()

    def forward(self, out_1, out_2, batch_size, temperature=0.7):
        # 分母 ：X.X.T，再去掉对角线值，分析结果一行，可以看成它与除了这行外的其他行都进行了点积运算（包括out_1和out_2）,
        # 而每一行为一个batch的一个取值，即一个输入图像的特征表示，
        # 因此，X.X.T，再去掉对角线值表示，每个输入图像的特征与其所有输出特征（包括out_1和out_2）的点积，用点积来衡量相似性
        # 加上exp操作，该操作实际计算了分母
        # [2*B, D]
        out = torch.cat([out_1, out_2], dim=0)
        # [2*B, 2*B]
        sim_matrix = torch.exp(torch.mm(out, out.t().contiguous()) / temperature)
        mask = (torch.ones_like(sim_matrix) - torch.eye(2 * batch_size, device=sim_matrix.device)).bool()
        # [2*B, 2*B-1]
        sim_matrix = sim_matrix.masked_select(mask).view(2 * batch_size, -1)

        # 分子： *为对应位置相乘，也是点积
        # compute loss
        pos_sim = torch.exp(torch.sum(out_1 * out_2, dim=-1) / temperature)
        # [2*B]
        pos_sim = torch.cat([pos_sim, pos_sim], dim=0)
        return (- torch.log(pos_sim / sim_matrix.sum(dim=-1))).mean()


if __name__=="__main__":
    for name, module in resnet50().named_children():
        print(name, module)

