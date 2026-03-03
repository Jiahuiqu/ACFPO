import math
import torch
import numpy as np
import scipy.io as sio
from skimage.segmentation import slic
import matplotlib.pyplot as plt
from skimage import io
import torch.nn as nn
# from main import model_paths
from pretrain import pre_data


# 定义自注意力模块
class matrix(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(matrix, self).__init__()
        self.query = nn.Linear(input_dim, hidden_dim)
        self.key = nn.Linear(input_dim, hidden_dim)
        self.value = nn.Linear(input_dim, hidden_dim) # 上面三行用nn.Linear生成Q，K，V矩阵
        self.softmax = nn.Softmax(dim=-1) # 用于计算注意力权重
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

    def get_weight(self, x): # 自注意力计算
        # x的形状为 (batch_size, seq_len, input_dim)
        Q = self.query(x)  # 查询矩阵
        K = self.key(x)  # 键矩阵
        V = self.value(x)  # 值矩阵

        # 计算注意力分数
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.hidden_dim)

        # 应用softmax得到注意力权重
        attention_weights = self.softmax(attention_scores)
        # print(attention_weights)
        # 计算加权和
        # output = torch.matmul(attention_weights, V)
        return attention_weights

    def get_model(self, model_paths, target='target3'): # 模型路径选择，model_paths是前面读进来的不同pth文件。
        # global model_paths  # 声明使用全局变量 model_paths
        spectral_model = pre_data()
        spectra = spectral_model.get_train_spectral(target=target)#spectra为所有类别平均光谱数据和当前目标光谱（target1-4）的拼接结果 假设尺寸为（batch_size,N,D）根据SLIC分好的平均光谱和target去利用自注意力模块计算去选择模型训练。

        # 将numpy数组转换为torch.Tensor，并指定数据类型（例如，这里假设为float32）
        spectra = torch.from_numpy(spectra).float()

        torch.manual_seed(1)  # 1
        # 设置输入和隐藏维度
        # input_dim = 224  # 输入维度
        # hidden_dim = 128  # 隐藏维度

        # 创建自注意力模块实例
        attention_module = matrix(self.input_dim, self.hidden_dim)

        # 对光谱数据进行自注意力计算
        output = attention_module.get_weight(spectra)#计算spectra的自注意力权重,output的尺寸为（batch_size,N,N）
        last_row = output[-1, :]  # 获取最后一行(N,)；本质是最后一行（目标光谱）对前面所有类别光谱的关注程度(原型)
        max_value_index = torch.argmax(last_row)  # 找到最大值所在的列索引
        # 初始化模型路径
        default_model_path = '0'

        if max_value_index.item() in model_paths: # 动态选择模型路径，根据索引model_paths选择对应的模型路径。如果，max_value_index的键值在model_paths中的话，返回对应键值的模型。否则返回键值0对应的模型。
            return max_value_index, model_paths[max_value_index.item()]
        else:
            return max_value_index, default_model_path #返回


# 示例：修改全局变量 model_paths 中键为2的值
def update_model_path(key, model_paths, new_path):
    # global model_paths  # 声明使用全局变量 model_paths
    model_paths[key] = new_path


if __name__ == '__main__':
    # 更新全局变量 model_paths 中键为2的值
    model_paths = {
        0: '0',
        1: '0',
        2: '0',
        3: '0'
    }

    # update_model_path(2, model_paths, 'path2')

    spectral_model = matrix(input_dim=130, hidden_dim=128)
    index, path = spectral_model.get_model(model_paths)
    print(index)
