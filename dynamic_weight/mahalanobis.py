import torch
import numpy as np
from torchvision.models.feature_extraction import create_feature_extractor, get_graph_node_names
from torch.autograd import Variable
import torch.nn as nn


def variable_use_cuda(var, use_cuda):
    if use_cuda:
        torch.cuda.set_device(0)  # 设置使用 GPU 0
        torch.backends.cudnn.deterministic = True #启用CuDNN确定性模式，确保每次运行的结果一致，对于调试和复现实验非常重要，可能会降低性能。
        torch.backends.cudnn.benchmark = False#当输入大小固定时，启用 benchmark 可以提高性能；但对于动态输入大小，禁用 benchmark 更安全。
        var = var.cuda(0)
    return Variable(var)# 在现代版本的 PyTorch 中（>0.4），Variable 已被弃用，因为张量本身已经支持自动求导功能。因此，直接返回张量即可。



def evaluate_mahalanobis_distance(net, idloader, oodloader, feature_extractor, module_names,
                                  use_cuda=True, verbose=True, alpha=None, feature_combination=False,
                                  trainloader=None, OOD_dict={'name': ['Mahalanobis']}, **kwargs):#**kwargs 的作用是捕获并存储传递给函数的额外关键字参数，提供灵活性和扩展性，使得函数能够接受未明确列出的参数。
    """
    计算 ID 和 OOD 数据的马氏距离得分。

    参数:
        net (torch.nn.Module): 模型。
        idloader (DataLoader): ID 数据加载器。
        oodloader (DataLoader): OOD 数据加载器。
        modules (list): 需要提取特征的模块名称。
        modules_to_skip (list): 需要跳过的模块名称。
        use_cuda (bool): 是否使用 GPU。
        verbose (bool): 是否打印进度信息。
        alpha (list): 特征组合的权重（如果使用）。
        feature_combination (bool): 是否组合不同模块的特征。
        trainloader (DataLoader): 训练数据加载器（用于计算均值和协方差）。
        OOD_dict (dict): OOD 检测结果存储字典。
        **kwargs: 其他参数。

    返回:
        list: ID 和 OOD 数据的马氏距离得分。
    """
    # 模型评估模式
    net.eval()
    if use_cuda:
        net.cuda()

    # 设置CUDNN的确定性和基准测试模式，确保结果可复现
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # # 获取模型的节点名称，并根据 modules 和 modules_to_skip 参数筛选出需要提取特征的模块名称
    # node_names = get_graph_node_names(net)
    # try:
    #     module_names = [node_names[0][k] for k in modules if k not in modules_to_skip]
    # except:
    #     raise ValueError('modules {} is out of range. The model has {} modules.'.format(modules, len(node_names[0])))
    #
    # # 使用 create_feature_extractor 创建一个特征提取器，返回指定模块的特征
    # feature_extractor = create_feature_extractor(net, return_nodes=module_names)

    # 计算训练数据的均值和协方差矩阵，用于后续的马氏距离计算
    training_data_statistics = estimate_mean_precision(module_names=module_names, feature_extractor=feature_extractor,
                                                       trainloader=trainloader, **kwargs)

    # 遍历 ID 和 OOD 数据集，计算每个批次的马氏距离得分，并将得分存储在 conf_list 中
    conf_list = [[[] for _ in range(len(module_names))] for _ in range(2)]
    for OOD, loader in enumerate([idloader, oodloader]):
        if verbose:
            print('Evaluating ' + ['ID', 'OOD'][OOD] + ' dataset')
        l = len(loader)
        print_progress(0, l, prefix='Progress:', suffix='Complete', length=50, verbose=verbose)
        for batch_idx, (inputs, target) in enumerate(loader):
            print_progress(batch_idx + 1, l, prefix='Progress:', suffix='Complete', length=50, verbose=verbose)
            conf = calc_mahalanobis_score(inputs=inputs, feature_extractor=feature_extractor, modules=module_names,
                                          num_classes=2, training_data_statistics=training_data_statistics, **kwargs)
            for i in range(len(conf)):
                conf_list[OOD][i].extend((-conf[i]).cpu().tolist())

    # 特征组合
    if feature_combination:
        return list(map(list, zip(*conf_list)))
    else:
        # 如果 feature_combination 为 False，则分别输出每个模块的得分
        for module in module_names:
            OOD_dict['name'].append('Mahalanobis (module ' + str(module) + ')')
        return list(map(list, zip(*conf_list)))


def format_modules(modules):
    """
    格式化模块名称，将连续的模块编号合并为范围表示。

    参数:
        modules (list): 模块编号列表。

    返回:
        str: 格式化后的模块名称。
    """
    ranges = []
    skipped_modules = []
    start = modules[0]
    end = modules[0]

    for module in modules[1:]:
        if module == end + 1:
            end = module
        else:
            if start == end:
                ranges.append(str(start))
            else:
                ranges.append(f"{start}-{end}")
            for skipped_module in range(end + 1, module):
                skipped_modules.append(skipped_module)
            start = end = module

    if start == end:
        ranges.append(str(start))
    else:
        ranges.append(f"{start}-{end}")

    formatted_modules = ', '.join(ranges)
    modules_skipped_string = (f"{modules[0]}-{modules[-1]}, skipped {','.join(map(str, skipped_modules))}")
    if len(formatted_modules) < len(modules_skipped_string):
        return formatted_modules
    else:
        return modules_skipped_string


# 用于打印进度条。
def print_progress(iteration, total, prefix='', suffix='', decimals=1, length=100, fill='█', printEnd="\r",
                   verbose=True):
    if verbose:
        if total == 0:
            percent = 100.0  # 或者设置为 0.0，取决于你的需求
            filledLength = length
        else:
            percent = ("{0:." + str(decimals) + "f}").format(100 * (iteration / float(total)))
            filledLength = int(length * iteration // total)
        bar = fill * filledLength + '-' * (length - filledLength)
        print(f'\r{prefix} |{bar}| {percent}% {suffix}', end=printEnd)

        # Print New Line on Complete
        if iteration == total:
            space_length = length + len(prefix) + len(suffix) + 11
            spaces = ' ' * max(space_length, 0)
            print(spaces, end=printEnd, flush=True)
    else:
        return None


def estimate_mean_precision(module_names, feature_extractor, trainloader=None, num_classes=2, use_cuda=True, RMD=False,
                            verbose=True, **kwargs):
    """
    计算训练数据的均值和协方差矩阵。

    参数:
        module_names (list): 模块名称列表。
        feature_extractor (torch.nn.Module): 特征提取器。
        trainloader (DataLoader): 训练数据加载器。
        num_classes (int): 类别数量。
        use_cuda (bool): 是否使用 GPU。
        RMD (bool): 是否计算相对马氏距离。
        verbose (bool): 是否打印进度信息。
        **kwargs: 其他参数。

    返回:
        dict: 包含均值和协方差矩阵的字典。
    """
    num_sample_per_class = [np.zeros(num_classes) for _ in range(len(module_names))]
    latent_dim_data = [[0 for _ in range(num_classes)] for _ in range(len(module_names))]

    # 提取每个模块的特征
    print("Computing the sample means and precisions for each class in the training data")
    l = len(trainloader)
    print_progress(0, l, prefix='Progress:', suffix='Complete', length=50, verbose=verbose)
    for batch_idx, (ts, data, target) in enumerate(trainloader):
        print_progress(batch_idx + 1, l, prefix='Progress:', suffix='Complete', length=50, verbose=verbose)

        data = variable_use_cuda(data, use_cuda)
        ts = torch.zeros_like(data)
        ts = variable_use_cuda(ts, use_cuda)
        batch_size = data.size(0)
        with torch.no_grad():
            out_features = feature_extractor(data.float(), ts.float())
        for module_count, module in enumerate(module_names):
            # out_features[module] = out_features[module].view(out_features[module].size(0), out_features[module].size(1),-1)
            # out_features[module] = torch.mean(out_features[module].data, 2)
            for i in range(batch_size):
                if num_sample_per_class[module_count][target[i]] == 0:
                    latent_dim_data[module_count][target[i]] = out_features[module][i].view(1, -1)
                else:
                    latent_dim_data[module_count][target[i]] \
                        = torch.cat((latent_dim_data[module_count][target[i]], out_features[module][i].view(1, -1)), 0)
                num_sample_per_class[module_count][target[i]] += 1
        del out_features

    # 计算每个类别的均值和协方差矩阵
    training_data_statistics = {}

    statistics_to_measure = ['mean_list', 'precision_list'] if not RMD else ['mean_list', 'precision_list',
                                                                             'total_mean_list', 'total_precision_list']
    for statistic in statistics_to_measure:
        training_data_statistics[statistic] = [[] for _ in range(len(module_names))]

    for module_count, module in enumerate(module_names):
        if RMD:
            class_means, total_mean = get_class_means(latent_dim_data[module_count], RMD=True)
            class_precisions, total_precision = estimate_inv_covariance(latent_dim_data[module_count], class_means,
                                                                        RMD=True, total_mean=total_mean)
            training_data_statistics['total_mean_list'][module_count] = total_mean
            training_data_statistics['total_precision_list'][module_count] = total_precision
        else:
            class_means = get_class_means(latent_dim_data[module_count])
            class_precisions = estimate_inv_covariance(latent_dim_data[module_count], class_means)
        training_data_statistics['mean_list'][module_count] = class_means
        training_data_statistics['precision_list'][module_count] = class_precisions

    return training_data_statistics


def get_class_means(data, RMD=False):
    """
    计算每个类别的均值。

    参数:
        data (list): 每个类别的特征数据。
        RMD (bool): 是否计算相对马氏距离。

    返回:
        torch.Tensor: 每个类别的均值。
    """
    for target_class in range(len(data)):
        if target_class == 0:
            class_means = torch.mean(data[target_class], 0).view(1, -1)
        else:
            class_means = torch.cat((class_means, torch.mean(data[target_class], 0).view(1, -1)), 0)
    if RMD:
        total_mean = torch.mean(class_means, axis=0)
        return class_means, total_mean
    return class_means


def estimate_inv_covariance(data, class_means, RMD=False, total_mean=None):
    """
    计算每个类别的协方差矩阵的逆矩阵。

    参数:
        data (list): 每个类别的特征数据。
        class_means (torch.Tensor): 每个类别的均值。
        RMD (bool): 是否计算相对马氏距离。
        total_mean (torch.Tensor): 总均值（如果 RMD 为 True）。

    返回:
        torch.Tensor: 每个类别的协方差矩阵的逆矩阵。
    """
    class_precisions = []
    for target_class in range(len(data)):
        delta = data[target_class] - class_means[target_class]
        cov_matrix = torch.matmul(delta.T, delta) / delta.size(0)

        if target_class == 0:
            class_precisions = torch.linalg.pinv(cov_matrix).view(1, -1).reshape(1, len(cov_matrix[0]),
                                                                                 len(cov_matrix[0]))
        else:
            class_precisions = torch.cat((class_precisions,
                                          torch.linalg.pinv(cov_matrix).view(1, -1).reshape(1, len(cov_matrix[0]),
                                                                                            len(cov_matrix[0]))), 0)

    if RMD:
        for target_class in range(len(data)):
            delta_total_temp = data[target_class] - total_mean
            if target_class == 0:
                delta_total = delta_total_temp
            else:
                delta_total = torch.cat((delta_total, delta_total_temp), 0)
        cov_matrix_total = torch.matmul(delta_total.T, delta_total) / delta_total.size(0)
        total_precision = torch.linalg.pinv(cov_matrix_total).view(1, -1).reshape(1, len(cov_matrix[0]),
                                                                                  len(cov_matrix[0]))
        return class_precisions, total_precision
    return class_precisions


def calc_mahalanobis_score(inputs, feature_extractor, modules, num_classes, training_data_statistics, magnitude=0,
                           preprocess=False, RMD=False, use_cuda=True, **kwargs):
    """
    计算输入数据与每个类别均值的马氏距离。

    参数:
        inputs (torch.Tensor): 输入数据。
        feature_extractor (torch.nn.Module): 特征提取器。
        modules (list): 模块名称列表。
        num_classes (int): 类别数量。
        training_data_statistics (dict): 训练数据的均值和协方差矩阵。
        magnitude (float): 扰动的大小（如果 preprocess 为 True）。
        preprocess (bool): 是否对输入数据进行扰动。
        RMD (bool): 是否计算相对马氏距离。
        use_cuda (bool): 是否使用 GPU。
        **kwargs: 其他参数。

    返回:
        list: 每个模块的马氏距离得分。
    """
    inputs = Variable(inputs, requires_grad=True)
    if preprocess:
        requires_grad = True
    else:
        requires_grad = False
    score_list = []

    inputs = variable_use_cuda(inputs, use_cuda)
    ts = torch.zeros_like(inputs)
    if requires_grad == False:
        with torch.no_grad():
            # out_features = feature_extractor(inputs.permute(0, 3, 1, 2))
            out_features = feature_extractor(inputs.unsqueeze(2).unsqueeze(3), ts.unsqueeze(2).unsqueeze(3))
    else:
        inputs = Variable(inputs, requires_grad=True)
        out_features = feature_extractor(inputs)

    training_data_statistics_module = {}

    for module_index, module in enumerate(modules):
        # out_features[module] = out_features[module].view(out_features[module].size(0), out_features[module].size(1), -1)
        # out_features[module] = torch.mean(out_features[module], 2)

        for statistic in training_data_statistics:
            training_data_statistics_module[statistic] = training_data_statistics[statistic][module_index]

        gaussian_score = calc_gaussian_score(out_features[module], training_data_statistics_module, num_classes,
                                             RMD=RMD, use_cuda=use_cuda)
        score_list.append(torch.min(gaussian_score, 1).values)

    # 应用 FGSM 扰动以增强马氏距离得分的置信度
    if preprocess:
        score_sum = torch.sum(torch.stack(score_list), 0)
        criterion = nn.MSELoss()
        inputs_perturbed = perturb_x_Mahalanobis(inputs, score_sum, criterion, magnitude)
        del inputs, score_sum
        preprocess = False
        score_list = calc_mahalanobis_score(inputs_perturbed, feature_extractor, modules, num_classes,
                                            training_data_statistics, preprocess=False, RMD=RMD, use_cuda=use_cuda,
                                            **kwargs)

    return score_list


def perturb_x_Mahalanobis(inputs, mahal_score, criterion, noiseMagnitude):
    """
    使用 FGSM 扰动输入数据以增强马氏距离得分的置信度。

    参数:
        inputs (torch.Tensor): 输入数据。
        mahal_score (torch.Tensor): 马氏距离得分。
        criterion (torch.nn.Module): 损失函数。
        noiseMagnitude (float): 扰动的大小。

    返回:
        torch.Tensor: 扰动后的输入数据。
    """
    loss = criterion(mahal_score, torch.zeros(mahal_score.size()).cuda())
    loss.backward()

    gradient = torch.ge(inputs.grad.data, 0)
    gradient = (gradient.float() - 0.5) * 2

    return inputs - gradient * noiseMagnitude


def calc_gaussian_score(out_features, training_data_statistics_module, num_classes, RMD=False, use_cuda=False):
    """
    计算输入数据与每个类别均值的马氏距离。

    参数:
        out_features (torch.Tensor): 输入数据的特征。
        training_data_statistics_module (dict): 模块的均值和协方差矩阵。
        num_classes (int): 类别数量。
        RMD (bool): 是否计算相对马氏距离。
        use_cuda (bool): 是否使用 GPU。

    返回:
        torch.Tensor: 每个类别的马氏距离得分。
    """
    gaussian_score = 0
    for i in range(num_classes):
        class_mean = training_data_statistics_module['mean_list'][i]
        # print("class_mean.shape:", class_mean.shape)
        # print("out_features.shape", out_features.shape)
        # 将 class_mean 扩展到与 out_features 相同的形状
        if out_features.dim() == 4:
            class_mean_expanded = class_mean.view(1, -1, 1, 1)  # 形状变为 (1, 224, 1, 1)
            class_mean_expanded = class_mean_expanded.expand_as(out_features)  # 形状变为 (1, 224, 1, 1)

            # 计算 delta
            delta = out_features - class_mean_expanded  # 形状保持为 (106, 224, 1, 1)
            # delta = out_features - class_mean

            # 确保 delta 是二维张量 (106, 224)
            delta = delta.squeeze(2).squeeze(2)  # 移除大小为 1 的维度
            assert delta.dim() == 2  # 确保 delta 是二维张量
        elif out_features.dim() == 2:
            class_mean_expanded = class_mean.view(1, -1).expand_as(out_features)
            delta = out_features - class_mean_expanded
        else:
            delta = out_features - class_mean

        if RMD:
            delta_total = out_features - training_data_statistics_module['total_mean_list']
            delta_total = delta_total.view(delta.size(0), -1)
            term_gau = torch.matmul(torch.matmul(delta, training_data_statistics_module['precision_list'][i]),
                                    delta.T).diag() - torch.matmul(
                torch.matmul(delta_total, training_data_statistics_module['total_precision_list'][0]),
                delta_total.T).diag()
        else:
            # term_gau = torch.matmul(torch.matmul(delta.squeeze(2).squeeze(2), training_data_statistics_module['precision_list'][i]), delta.T).diag()
            # 获取协方差矩阵的逆矩阵
            precision_matrix = training_data_statistics_module['precision_list'][i]
            # assert precision_matrix.shape[0] == precision_matrix.shape[1] == delta.shape[1]  # 确保维度匹配

            # 计算马氏距离
            # print("delta:", delta.shape, "precision:", precision_matrix.shape)
            if delta.dim() == 1:
                delta = delta.view(-1, 1)
            term_gau = torch.matmul(delta, precision_matrix)  # (106, 224) x (224, 224)
            # print("term_gau", term_gau.shape)
            term_gau = torch.matmul(term_gau, delta.T)  # (106, 224) x (224, 106)
            term_gau = term_gau.diag()  # 提取对角线元素

        if i == 0:
            gaussian_score = term_gau.view(-1, 1)
        else:
            gaussian_score = torch.cat((gaussian_score, term_gau.view(-1, 1)), 1)

    return gaussian_score
