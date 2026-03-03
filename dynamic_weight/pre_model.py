import torch
import torch.nn as nn
import torch.nn.functional as F


class ShallowFeatureExtractor(nn.Module):
    def __init__(self):
        super(ShallowFeatureExtractor, self).__init__()
        # 第一个卷积层
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        # 第二个卷积层
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        # 最大池化层
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        # 第一个卷积层 + ReLU + 批归一化
        x = self.conv1(x)
        x = F.relu(x)
        x = self.bn1(x)

        # 第二个卷积层 + ReLU + 批归一化
        x = self.conv2(x)
        x = F.relu(x)
        x = self.bn2(x)

        # 最大池化层
        x = self.pool(x)

        return x


class SpectralFeatureExtractor(nn.Module):
    def __init__(self, input_channels, output_channels):
        super(SpectralFeatureExtractor, self).__init__()
        # 第一个一维卷积层
        self.conv1 = nn.Conv1d(in_channels=input_channels, out_channels=32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(32)

        # 第二个一维卷积层
        self.conv2 = nn.Conv1d(in_channels=32, out_channels=output_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(output_channels)

        # 最大池化层
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)

    def forward(self, x):
        # 第一个卷积层 + ReLU + 批归一化
        x = self.conv1(x)
        x = F.relu(x)
        x = self.bn1(x)

        # 第二个卷积层 + ReLU + 批归一化
        x = self.conv2(x)
        x = F.relu(x)
        x = self.bn2(x)

        # 最大池化层
        x = self.pool(x)

        return x

if __name__ == '__main__':

    # 创建模型实例
    model = ShallowFeatureExtractor()

    # 假设输入图像的尺寸为 (batch_size, 3, 224, 224)
    input_image = torch.randn(1, 3, 224, 224)

    # 获取浅层特征
    shallow_features = model(input_image)

    print(shallow_features.shape)  # 输出特征的尺寸


    # 创建模型实例
    # 假设输入光谱的通道数为1（例如，单个光谱），输出特征通道数为64
    model = SpectralFeatureExtractor(input_channels=1, output_channels=64)

    # 假设输入光谱的尺寸为 (batch_size, 1, L)，其中L是光谱的长度
    input_spectrum = torch.randn(1, 1, 224)  # 示例光谱长度为224

    # 获取浅层特征
    shallow_features = model(input_spectrum)

    print(shallow_features.shape)  # 输出特征的尺寸