import os
from sklearn.metrics.pairwise import cosine_similarity
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.resnet import resnet50
import numpy as np
from scipy.io import loadmat

device = torch.device("cuda:1")  # 或者 "cpu"


# tensor_on_cpu = tensor_on_gpu.to(device)

# stage one ,unsupervised learning
class Model_1(nn.Module):
    def __init__(self):
        super(Model_1, self).__init__()

        self.f = []

        for name, module in resnet50().named_children():
            if name == 'conv1':
                module = nn.Conv2d(224, 64, kernel_size=3, stride=1, padding=1, bias=False)  # xijing3 130||salinas 224
            if not isinstance(module, nn.Linear) and not isinstance(module, nn.MaxPool2d): #如果module不是nn.Linear也不是nn.MaxPool2d则添加进self.f列表中。
                self.f.append(module)
        # encoder
        self.fl = nn.Sequential(*self.f)#将self.f列表中的多个子模块组合成一个顺序模型，*是解包操作符，可以将列表中的元素逐一解包为单独的参数。即将列表中的子模块按顺序一一传给nn.Sequential()
        # projection head
        self.fc1 = nn.Sequential(nn.Linear(2048, 512, bias=False),
                                 nn.BatchNorm1d(512),
                                 nn.ReLU(inplace=True),
                                 nn.Linear(512, 2, bias=True))

    def forward(self, x):
        x = self.fl(x)
        feature = torch.flatten(x, start_dim=1)
        out = self.fc1(feature)
        norm_feature = F.normalize(feature, dim=-1)
        norm_out = F.normalize(out, dim=-1)
        return norm_feature, norm_out


class BaseNetwork(nn.Module):
    def __init__(self):
        super(BaseNetwork, self).__init__()
        resnet = resnet50(pretrained=True)  # 加载预训练的 ResNet50

        # 修改初始卷积层的输入通道数
        resnet.conv1 = nn.Conv2d(224, 64, kernel_size=3, stride=1, padding=1, bias=False)

        # 选择关键的 3 个残差块层
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool

        self.layer1 = resnet.layer1  # 第一个残差块层
        # 定义一个新的层，输出特征维度为 (batch_size, 64, 1, 1)
        self.custom_layer = nn.Sequential(
            nn.Conv2d(64, 16, kernel_size=1, stride=1, padding=0, bias=False),  # 1x1 卷积降维
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))  # 自适应平均池化，确保输出尺寸为 1x1
        )


    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        # x = self.layer1(x)
        # x = self.custom_layer(x)

        x = torch.flatten(x, start_dim=1)  # 展平特征
        return x


class SiameseNetwork(nn.Module):
    def __init__(self):
        super(SiameseNetwork, self).__init__()
        self.base_network = BaseNetwork()
        # self.fc1 = nn.Sequential(
        #     nn.Linear(2048, 512, bias=False),
        #     nn.BatchNorm1d(512),
        #     nn.ReLU(inplace=True),
        #     nn.Dropout(0.5),
        #     nn.Linear(512, 2, bias=True)
        # )

    def forward(self, x, tar_spec):
        # # 计算 x 和 tar_spec 的最大值
        # max_x = torch.max(x)
        # max_tar_spec = torch.max(tar_spec)
        # # 选择两者中的最大值作为归一化的基准
        # max_value = torch.max(max_x, max_tar_spec)
        # # 如果最大值为 0，避免除零错误
        # if max_value == 0:
        #     raise ValueError("Maximum value is zero. Cannot normalize.")
        # # 归一化输入
        # x = x / max_value
        # tar_spec = tar_spec / max_value

        # 通过基础网络提取特征
        feature_x = self.base_network(x)
        feature_tar_spec = self.base_network(tar_spec)

        # 计算特征向量的余弦相似度
        out = F.cosine_similarity(feature_x, feature_tar_spec, dim=1, eps=1e-6)

        # 归一化特征向量
        norm_feature_x = F.normalize(feature_x, dim=-1)
        # norm_feature_tar_spec = F.normalize(feature_tar_spec, dim=-1)

        return norm_feature_x, out

class MSDU_Network(nn.Module):
    def __init__(self):
        super(MSDU_Network, self).__init__()
        # 加载预训练的 ResNet50
        resnet = resnet50(pretrained=True)

        # 修改初始卷积层的输入通道数
        resnet.conv1 = nn.Conv2d(224, 64, kernel_size=3, stride=1, padding=1, bias=False)

        # 选择关键的 3 个残差块层
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool

        # self.layer1 = resnet.layer1  # 第一个残差块层
        # # 定义一个新的层，输出特征维度为 (batch_size, 64, 1, 1)
        # self.custom_layer = nn.Sequential(
        #     nn.Conv2d(64, 16, kernel_size=1, stride=1, padding=0, bias=False),  # 1x1 卷积降维
        #     nn.BatchNorm2d(16),
        #     nn.ReLU(inplace=True),
        #     nn.AdaptiveAvgPool2d((1, 1))  # 自适应平均池化，确保输出尺寸为 1x1
        # )

    def forward(self, x, tar_spec):
        # 通过基础网络提取特征
        feature_x = self.forward_once(x)
        feature_tar_spec = self.forward_once(tar_spec)

        # 计算特征向量的余弦相似度
        out = F.cosine_similarity(feature_x, feature_tar_spec, dim=1, eps=1e-6)

        # 归一化特征向量
        norm_feature_x = F.normalize(feature_x, dim=-1) #对每个样本的特征向量沿着最后一个维度单独归一化，将每个样本的特征向量缩放到单位长度，便于后续计算（如余弦相似度，点积等）
        # norm_feature_tar_spec = F.normalize(feature_tar_spec, dim=-1)

        return norm_feature_x, out

    def forward_once(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        # x = self.layer1(x)
        # x = self.custom_layer(x)

        x = torch.flatten(x, start_dim=1)  # 展平特征
        return x #虽然网络结构很简单，但是通过复用resnet50的前几层，既利用了预训练权重优势，又保持了网络的简洁性。


if __name__ == "__main__":
    for name, module in resnet50().named_children():
        print(name, module)

    # 示例使用
    model = SiameseNetwork()
    x = torch.randn(3, 224, 224, 224)  # 假设有3个样本，每个样本224个通道
    tar_spec = torch.randn(3, 224, 224, 224)  # 目标光谱

    norm_feature_x, norm_feature_tar_spec, out = model(x, tar_spec)
    print("Normalized Feature X:", norm_feature_x)
    print("Normalized Feature Tar Spec:", norm_feature_tar_spec)
    print("Output:", out)
