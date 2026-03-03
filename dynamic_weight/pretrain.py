import numpy as np
import scipy.io as sio
from skimage.segmentation import slic
import matplotlib.pyplot as plt
from skimage import io
import torch.nn as nn


class pre_data(nn.Module): # 根据输入的高光谱图像，选择一定的波段进行归一化，并使用SLIC进行超像素分割，得到gt图。
    def __init__(self):
        self.datapath = './data/Salinas_new.mat' #高光谱图像文件
        self.save_datapath = './data/initial.mat'  # 是SLIC超像素分割后的gt图
        self.save_spectral = './data/spect_init.mat' # 是根据SLIC超像素分割后的gt图，根据不同类别计算光谱平均值，得到所有类别的平均光谱数组
        self.train_spectral = './data/Salinas_targets_spectral.mat' #目标光谱
        # self.train_spectral = './data/X3_targets_spectral.mat'

    def get_init_class(self):
        # 读取.mat文件
        mat_data = sio.loadmat(self.datapath)
        image = mat_data['data']  # 假设数据存储在'salinas'键中

        # 选择几个波段进行可视化（例如第10、50、100波段）
        selected_bands = [10, 50, 100]
        #selected_bands = [30, 80, 100]
        rgb_image = image[:, :, selected_bands]

        # 归一化图像数据到[0, 1]范围
        def normalize_image(image):
            min_val = np.min(image)
            max_val = np.max(image)
            return (image - min_val) / (max_val - min_val)

        rgb_image_normalized = normalize_image(rgb_image)

        # 显示原始图像
        plt.figure(figsize=(12, 6))
        plt.subplot(1, 2, 1)
        plt.imshow(rgb_image_normalized)
        plt.title('Original Image')
        plt.axis('off')

        # 超像素分割
        # 使用SLIC算法进行超像素分割
        segments = slic(rgb_image, n_segments=3, compactness=15, sigma=1)

        # 显示超像素分割后的图像
        plt.subplot(1, 2, 2)
        plt.imshow(segments, cmap='nipy_spectral')
        plt.title('Superpixel Segmentation')
        plt.axis('off')
        plt.show()
        # 生成ground truth图
        # 假设我们根据某种规则或先验知识将超像素标记为不同的类别
        # 这里简单示例，将所有超像素标记为同一类别

        ground_truth = np.zeros_like(segments)

        # 根据需要将不同的超像素标记为不同的类别
        # 例如，根据超像素的平均光谱特征进行分类
        for segment_id in np.unique(segments):
            mask = (segments == segment_id)
            # 这里可以添加分类逻辑，例如基于光谱特征的分类
            # 假设我们简单地将所有超像素标记为类别1
            ground_truth[mask] = segment_id

        # 保存ground truth图
        sio.savemat(self.save_datapath, {'initial': ground_truth})

        # 可视化ground truth图
        plt.imshow(ground_truth, cmap='gray')
        plt.title('Ground Truth')
        plt.show()

    def get_Spectral(self):#加载高光谱图像数据和初始类别信息 ;计算每个类别的平均光谱 ;将平均光谱保存为字典形式，并存储为 .mat 文件 。
        # 读取初始类别信息
        initial_data = sio.loadmat(self.save_datapath)
        classes = initial_data['initial']  # 假设类别信息存储在'initial'键中 ——>超像素分割后的类别信息
        # 读取高光谱图像数据
        image_data = sio.loadmat(self.datapath)
        image = image_data['data']  # 假设图像数据存储在'data'键中

        # 获取图像的形状
        height, width, bands = image.shape

        # 计算每个类别的平均光谱
        unique_classes = np.unique(classes) # 获取所有唯一的类别 ID
        average_spectra = {} # 用于存储每个类别的平均光谱。
        spectra_array = np.zeros((len(unique_classes), bands))# 用于存储所有类别的平均光谱。

        for i, class_id in enumerate(unique_classes):
            if class_id == 0:  # 假设0表示背景或未分类区域，跳过
                continue
            mask = (classes == class_id) # 使用布尔掩码 (classes == class_id) 提取属于当前类别的像素点。
            pixels = image[mask] #pixel尺寸为(N,bands)N为当前类的数量。
            average_spectrum = np.mean(pixels, axis=0) # 对这些像素点的光谱数据沿列（像素维度）求平均值，得到该类别的平均光谱。尺寸为（1，N）
            average_spectra[class_id] = average_spectrum
            spectra_array[i, :] = average_spectrum # 将平均光谱存入字典 average_spectra 和数组 spectra_array。

        # 将平均光谱保存为字典形式
        spect_init = {f'class_{class_id}': spectrum for class_id, spectrum in average_spectra.items()}

        # 保存所有类别的平均光谱数组
        spect_init['all_spectra'] = spectra_array #spectra_array形状为（3，224）3为SILC结果类别数，224为高光谱通道数

        # 保存为spect_init.mat文件
        sio.savemat(self.save_spectral, spect_init) # spect_init为一个字典内容为（spect_init = {'class_1': array([...]),  # 形状为 (224,)'class_2': array([...]),'class_3': array([...]),'all_spectra': array([...])  # 形状为 (3, 224)}）

    def get_train_spectral(self, target):# 加载目标类别的训练光谱数据 ;加载所有类别的平均光谱数据 ;合并两类光谱数据 ，并返回结果。
        train_spectral = sio.loadmat(self.train_spectral)
        train_spectral = train_spectral[target]

        all_spectral = sio.loadmat(self.save_spectral)
        all_spectral = all_spectral['all_spectra']

        print("all_spectral 的形状：", all_spectral.shape)
        print("train_spectral 的形状：", train_spectral.shape)

        spectra = np.concatenate((all_spectral, train_spectral.transpose()), axis=0)
        return spectra #返回目标光谱和所有类别的平均光谱数据的合并结果，形状为（N+M,D）D为光谱维度

if __name__ == '__main__':
    model = pre_data()
    model.get_init_class()
    model.get_Spectral()

    shape = model.get_train_spectral()
    print(shape.shape)