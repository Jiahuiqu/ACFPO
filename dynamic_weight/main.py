import datetime
import pickle

import numpy as np
import torch, argparse, os
from torchvision.models.feature_extraction import create_feature_extractor, get_graph_node_names
import scipy.io
import HSI_model
import config
from torch.utils.data import DataLoader
import loader
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from Attention_Match import matrix
from mahalanobis import evaluate_mahalanobis_distance

prototype = {
    0: './data/prototype_target1.mat',
    1: './data/prototype_target1.mat', #师兄：按理说应该是全为0的，但是没调好，所以需要加进去。利用输入数据和原型（通过SLIC得到的）比较来判断选择那个模型去训练。模型都是一样的，只不过根据来的数据的特性（也就是和原型对比）去选择性训练，让模型更加的适配不同增量任务。
    2: './data/prototype_target1.mat',
    3: './data/prototype_target1.mat'
}
# prototype = {
#     0: '0',
#     1: '0', #师兄：按理说应该是全为0的，但是没调好，所以需要加进去。利用输入数据和原型（通过SLIC得到的）比较来判断选择那个模型去训练。模型都是一样的，只不过根据来的数据的特性（也就是和原型对比）去选择性训练，让模型更加的适配不同增量任务。
#     2: '0',
#     3: '0',
# }
# 定义全局变量 model_paths,针对SLIC分块的目标去设置4个模型，每次来新的数据通过计算与原型的距离来选择是丢弃还是选择一个模型去训练，比如0对应的就是SLIC觉得是适合target1的检测模型...
model_paths = {
    0: '0',
    1: '0',
    2: '0',
    3: '0'
}


def plot_roc_curve(y, pred, title):
    # 检查 y 和 pred 中是否有 NaN 或无穷大值
    if torch.isnan(y).any() or torch.isinf(y).any():
        raise ValueError("真实标签 y 中包含 NaN 或无穷大值")

    if torch.isnan(pred).any() or torch.isinf(pred).any():
        # 替换 NaN 或无穷大值为 0
        pred = torch.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)

    # 确保数据类型正确
    y = y.to(torch.float32)
    pred = pred.to(torch.float32)

    # 将 Tensor 转换为 NumPy 数组
    y_np = y.cpu().numpy()
    pred_np = pred.cpu().numpy()

    # 计算 ROC 曲线
    fpr, tpr, threshold = roc_curve(y_np, pred_np)
    roc_auc = auc(fpr, tpr)

    # 打印 AUC 值
    print('roc_auc:', roc_auc)
    return roc_auc


def distillation_loss(y_pred_student, y_soft_labels, temperature=1.0):  # (新，旧)
    loss = torch.nn.KLDivLoss()(torch.log_softmax(y_pred_student / temperature, dim=1),
                                torch.softmax(y_soft_labels / temperature, dim=1))
    return loss


def update_prototype(key, new_prototype):
    global prototype
    prototype[key] = new_prototype


def main(args, model_paths):
    # 设置环境变量
    os.environ['CUDA_LAUNCH_BLOCKING'] = '0'
    if torch.cuda.is_available() and config.use_gpu:
        DEVICE = torch.device("cuda:0")  # config.gpu_name
        torch.backends.cudnn.benchmark = True
    else:
        DEVICE = torch.device("cpu")
    print("current device:", DEVICE)

    train_dataset = loader.Dataset_2(cemlabel=args.cemlabel, data=args.data, mode=args.phase_train, channel=64,
                                     padding=0, input_spectral=args.target)
    train_data = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, drop_last=True)
    eval_dataset = loader.Dataset_2(cemlabel='', data=args.data, mode=args.phase_test, channel=64,
                                    padding=0, input_spectral=args.target)
    eval_data = DataLoader(eval_dataset, batch_size=args.sizemage, shuffle=False, num_workers=4, drop_last=False)

    model = HSI_model.MSDU_Network().to(DEVICE)

    if args.pre_model != '0': # ood分布外数据（指模型在训练时未见过的、与训练数据分布不一致的数据。）id分布内数据（指模型在训练时见过的、与训练数据分布一致的数据。），这个模型被选中训练几次，这里的标记就加1，最后也就是多少。
        print(f"model: {args.pre_model}")
        model.load_state_dict(torch.load(args.pre_model, map_location='cpu'), strict=False) # strict=False 允许部分加载权重，即使新旧模型结构不完全一致
        old_model = model

        iddataset = loader.Dataset_ood(cemlabel='./data/initial.mat', data=args.data, mode="id", channel=64, #initial.mat是在pretrain中生成的 data为高光谱图像，id为选择的模型index，
                                        id=args.index.item() + 1)
        idloader = DataLoader(iddataset, batch_size=args.batch_size, shuffle=False, num_workers=4, drop_last=False)
        ooddataset = loader.Dataset_ood(cemlabel='./data/initial.mat', data=args.data, mode="ood", channel=64,
                                         id=args.index.item() + 1)
        oodloader = DataLoader(ooddataset, batch_size=args.batch_size, shuffle=False, num_workers=4, drop_last=False)
        traindataset = loader.Dataset_ood(cemlabel=args.cemlabel, data=args.data, mode="train", channel=64, id=args.id, #这里的id随着循环走（1-4）
                                           phase=args.phase)
        trainloader = DataLoader(traindataset, batch_size=args.batch_size, shuffle=False, num_workers=4,
                                 drop_last=False)
        olddataset = loader.Dataset_ood(cemlabel='', data=prototype[args.index.item()], mode="prototype", channel=64,
                                         id=1, phase='')
        oldloader = DataLoader(olddataset, batch_size=args.batch_size, shuffle=False, num_workers=1, drop_last=False)

        # 冻结所有参数
        for param in model.parameters(): # filter(flambda p: p.requires_grad, model.parameters())在这里，filter 遍历 model.parameters() 中的所有参数，并通过 lambda p: p.requires_grad 判断每个参数是否需要梯度更新。最终返回一个生成器，包含所有 requires_grad=True 的参数。
            param.requires_grad = False

        # 计算马氏距离
        train_node_names, eval_node_names = get_graph_node_names(model) #get_graph_node_names获得模型的所有节点名称，返回训练模式下的所有模块名称和推理模式下的所有模块名称。列出模型中所有可用的模块名称，方便后续选择需要提取的模块。
        modules_to_skip = ['fc1']  # 跳过全连接层
        return_nodes = [name for name in train_node_names if name not in modules_to_skip] #设置好moudules_to_skip列表模块（不需要的），然后将剩余需要的放在return_nodes列表中。
        feature_extractor = create_feature_extractor(model, return_nodes=return_nodes) # 使用 create_feature_extractor 创建一个特征提取器对象。return_nodes 参数指定需要提取的模块名称。特征提取器会在模型前向传播时，自动提取指定模块的输出。提取的特征可以用于后续的马氏距离计算、敏感度分析等任务。
        #feature_extractor会在前向传播时返回类似以下{'conv1':tensor(...),'bn1':tensor(...),'relu':tensor(...),'maxpool':tensor(...)}的字典
        start_time = datetime.datetime.now()
        # id_mahalanobis_scores存储的是 ID 数据集上每个样本在每个模块上的马氏距离得分
        id_mahalanobis_scores = evaluate_mahalanobis_distance(model, idloader, trainloader, feature_extractor,
                                                              return_nodes,
                                                              use_cuda=True, verbose=True, trainloader=train_data)
        startIID_time = datetime.datetime.now()
        print(f"计算ID花费时间：{(startIID_time - start_time).total_seconds()}秒")
        ood_mahalanobis_scores = evaluate_mahalanobis_distance(model, idloader, oodloader, feature_extractor,
                                                               return_nodes,
                                                               use_cuda=True, verbose=True, trainloader=train_data)
        end_time = datetime.datetime.now()
        print(f"计算OOD花费时间：{(end_time - startIID_time).total_seconds()}秒")
        old_mahalanobis_scores = evaluate_mahalanobis_distance(model, idloader, oldloader, feature_extractor,
                                                               return_nodes,
                                                               use_cuda=True, verbose=True, trainloader=train_data)
        # 选择高敏感度参数层
        sensitive_layers = []
        for i, (id_score, ood_score, old_score) in enumerate(
                zip(id_mahalanobis_scores, ood_mahalanobis_scores, old_mahalanobis_scores)):
            if ood_score > id_score > old_score: #师兄：最核心的，想了最久的部分。当前分布内数据特征得分大于旧类原型的得分同时小于分布外数据特征得分的地方进行参数学习。     即：当是新来的是分布外数据时，这时候该数据和区域原型（不动的）特征差异较大，不进行模型更新；当新来的是分布比较不稳定的分布内数据时，它和区域原型进行特征相比，相差小的部分进行参数更新，相差大的部分进行冻结（因为相差的大的部分，有的可以理解为已经是近似于分布外特征了，所以不用更新）。
                sensitive_layers.append(return_nodes[i])

        print("高敏感度参数层:", sensitive_layers)

        # 解冻高敏感度参数层
        for name, param in model.named_parameters():
            if any(layer in name for layer in sensitive_layers): #any()；layer in name 表示检查name是否包含layer的字符串，把敏感层的参数给解冻了。（即找到model中敏感层，把它的param.requires_grad设为True）
                param.requires_grad = True

        # 检查是否有需要梯度更新的参数
        trainable_params = list(filter(lambda p: p.requires_grad, model.parameters()))
        if not trainable_params:
            print("没有需要训练的参数。")
            # return
            # 解冻所有参数 根据ood、id和old马氏距离的比较，实现了对模型中间特征的敏感度分析，为后续的微调训练提供了基础
            for param in model.parameters():
                param.requires_grad = True


    loss_cross = torch.nn.CrossEntropyLoss()
    # loss_criterion = HSI_model.MahalanobisLoss()

    # 更新优化器
    optimizer = torch.optim.SGD(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-5, momentum=0.9,
                                weight_decay=1e-5)
    max_AUC = 0
    for epoch in range(1, args.max_epoch + 1):
        model.train()
        total_loss = 0
        for batch, (ts, data, target) in enumerate(train_data): #ts为目标光谱，data为某位置的光谱特征，target为某对应位置的标签
            ts = ts.float().to(DEVICE)
            data = data.float().to(DEVICE)
            target = target.float().to(DEVICE)
            feature, out = model(data, ts) # out为data和ts特征的余弦相似度，feature为data的特征的归一化结果。
            # feature, out = model(data)
            if args.pre_model != '0':
                optimizer.zero_grad()
                with torch.no_grad():
                    old_model_feature, _ = old_model(data, ts)
                loss_cro = loss_cross(out, target)
                # loss = loss_criterion(mahalanobis_distance, target, model.threshold)
                # KD loss
                # kd_loss = distillation_loss(feature, old_model_feature, temperature=2.0)
                # T_loss = loss_cro + kd_loss * 0.5
                loss_cro.backward()
                optimizer.step()
            else:
                # loss_cro = loss_cross(out, target)
                loss_cro = loss_cross(out, target)
                # loss = loss_criterion(mahalanobis_distance, target, model.threshold)
                # T_loss = loss + loss_cro * 0.5
                # 反向传播和优化
                optimizer.zero_grad()
                loss_cro.backward()  # 只让特征提取器部分的参数参与反向传播
                optimizer.step()

            total_loss += loss_cro.item() #此处为跑完一轮的累计损失，可以通过➗len(train_data)得到每一轮单个批次的平均损失。
            # print(loss_cro.item())
            # 检查梯度是否为nan
            # for name, param in model.named_parameters():
            #     if param.grad is not None: #被冻结的参数，或者没有梯度跳过检查
            #         if torch.isnan(param.grad).any(): # 检查梯度张量中是否存在NaN值，利用.any()返回布尔值，表示梯度张量中是否存在至少一个NaN
            #             print(f"NaN gradient in {name}")

        if epoch % 100 == 0:
            model.eval()
            with torch.no_grad():
                print(f"Epoch {epoch}")
                total_num = 0
                for batch, (ts, data, target) in enumerate(eval_data):
                    ts = ts.float().to(DEVICE)
                    data = data.float().to(DEVICE)
                    _, out = model(data, ts)
                    AUC = plot_roc_curve(target, out.cpu(), epoch)
                    if AUC > max_AUC or AUC > 0.97:
                        max_AUC = AUC
                        model_path = os.path.join('./model/Sa_' + str(args.target) + str(AUC) + '.pth')
                        torch.save(model.state_dict(), model_path) #当前AUC值大于历史最大值，或者超过0.97，则保存模型权重到model_path字典中。
                        if epoch > 850:  # 知道每阶段的检测结果
                            model_paths[args.index.item()] = model_path
                            plt.figure(figsize=(15, 10))
                            plt.subplot(1, 2, 1)
                            plt.axis("off")
                            plt.title(epoch)
                            plt.imshow(target.cpu().reshape(512, 217), cmap='viridis')
                            plt.subplot(1, 2, 2)
                            plt.axis("off")
                            total_num += data.size(0)
                            print("测试点：", total_num)
                            AUC = plot_roc_curve(target, out.cpu(), epoch)
                            plt.title(AUC)
                            plt.imshow(out.cpu().detach().numpy().reshape(512, 217), cmap='viridis')
                            plt.show()
                        # 保存 model_paths 字典到文件
                        with open('model_paths.pkl', 'wb') as f: #model_paths就是在这里得到填充的。这个东西一开始是没有的
                            pickle.dump(model_paths, f)

    model.load_state_dict(torch.load(model_path, map_location='cpu'), strict=False) #表示从model_path中加载模型权重文件，map_location='cpu'表示将权重加载到CPU上，（即使权重原本实在GPU上保存的）。strict=False表示允许部分加载权重（即模型结构和权重文件不需要完全匹配）。如果某些层的权重缺失或多余，不会报错。
    model.eval() #切换为评估模式，该模式下模型会关闭类似如Dropout和BatchNorm的更新。
    target_spectra = []
    with torch.no_grad(): #禁用梯度计算，减少内存消耗，并加速推理过程。
        for batch, (ts, data, target) in enumerate(eval_data):
            print("start eval")
            ts = ts.float().to(DEVICE)
            data = data.float().to(DEVICE)
            _, out = model(data, ts)
            total_num += data.size(0) #data.size(0)返回当前批次的样本数。
            print("point：", total_num)
            mask = out > 0.8 # 根据模型输出out创建布尔掩码，标记输出值大于0.8的样本
            target_spectra.extend(data[mask].cpu().numpy()) #利用mask筛选出data中符合条件的样本，并从GPU移回CPU，并转换为NumPy数组，再加入target_spectra列表中。
            print('over')

        # 计算所有检测为目标的光谱曲线的平均值 (在任务的最后，根据检测的目标去更新原型（这里更新的原型叫做下一个更新模型的旧类原型），)
        if target_spectra:
            target_spectra = np.stack(target_spectra, axis=0) #将target_spectra列表中的所有样本堆叠成一个NumPy数组，如（N,D）N为样本数量，D为每条光谱的维度。
            prototype_spectra = np.mean(target_spectra, axis=0)#对堆叠后的数据（N，D）沿样本维度求平均值，得到prototype_spectra平均光谱曲线形状为（D，）
            prototype_file_name = f'./data/prototype_{args.target}.mat'
            scipy.io.savemat(prototype_file_name, {'prototype': prototype_spectra})
            # update_prototype(args.index.item(), prototype_file_name)
            prototype[args.index.item()] = prototype_file_name
            print(f"Saved prototype for target {args.target} to {args.index.item()} model")
        else:
            print(f"No target spectra found for target {args.target}")


if __name__ == '__main__':
    target = {
        1: 'target1',
        2: 'target2',
        3: 'target3',
        4: 'target4'
    }
    cemlabel = {
        1: './data/Sa_cem_1.mat',   # cem是用cem方法生成的伪标签
        2: './data/Sa_cem_2.mat',
        3: './data/Sa_cem_3.mat',
        4: './data/Sa_cem_4.mat'
    }
    phase_train = {
        1: "train_1",
        2: "train_2",
        3: "train_3",
        4: "train_4"
    }
    phase_test = {
        1: "test_1",
        2: "test_2",
        3: "test_3",
        4: "test_4"
    }
    phase = {
        1: 'cem_1',
        2: 'cem_2',
        3: 'cem_3',
        4: 'cem_4'
    }

    for t in range(1, 5):
        # 加载 model_paths 字典
        if os.path.exists('model_paths.pkl'):
            with open('model_paths.pkl', 'rb') as f:
                model_paths = pickle.load(f) # 序列化数据的读取（比如json,xml,pickle格式）将内存中的数据结构映射到一种线性化的表示形式 ，比如字节流、字符串或其他可存储/传输的格式。
        select = matrix(input_dim=224, hidden_dim=128)
        index, pre_model = select.get_model(model_paths=model_paths, target=target[t])
        parser = argparse.ArgumentParser(description='Train SimCLR') # 使用 argparse.ArgumentParser 创建一个解析器对象，并通过 add_argument 方法定义多个命令行参数。
        parser.add_argument('--batch_size', default=512, type=int, help='')
        parser.add_argument('--pre_model', default=pre_model, type=str, help='')#pre_model是通过select.get_model()中的自注意力，从多个权重模型中得到的某一个权重。
        parser.add_argument('--index', default=index, type=int, help='')
        parser.add_argument('--prototype', default=prototype, type=int, help='')
        parser.add_argument('--max_epoch', default=1000, type=int, help='')
        parser.add_argument('--num_class', default=2, type=int, help='')
        parser.add_argument('--sizemage', default=512 * 217, type=int, help='')
        # parser.add_argument('--sizemage', default=189 * 398, type=int, help='')
        parser.add_argument('--data', default="./data/Salinas_new.mat", type=str, help='')
        # parser.add_argument('--data', default="./data/Xijing_3.mat", type=str, help='')
        parser.add_argument('--cemlabel', default=cemlabel[t], type=str, help='')
        parser.add_argument('--target', default=target[t], type=str, help='')
        parser.add_argument('--phase_train', default=phase_train[t], type=str, help='')
        parser.add_argument('--phase_test', default=phase_test[t], type=str, help='')
        parser.add_argument('--phase', default=phase[t], type=str, help='')
        parser.add_argument('--id', default=t, type=int, help='')
        args = parser.parse_args()# 将通过 parser.add_argument 定义的命令行参数解析为一个命名空间对象 args。每个参数都会成为 args 的一个属性，可以通过 args.<parameter> 的方式访问。
        main(args, model_paths)
