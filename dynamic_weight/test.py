from sklearn.metrics import roc_curve, auc
import torch, argparse
import config
import HSI_model
from torch.utils.data import DataLoader
import loader
import scipy.io
import pickle

from Attention_Match import matrix


def plot_roc_curve(y, pred, title):
    fpr, tpr, threshold = roc_curve(y, pred)
    roc_auc = auc(fpr, tpr)
    print('roc_auc:', roc_auc)
    return roc_auc


def test(args, model_paths):
    if torch.cuda.is_available() and config.use_gpu:
        DEVICE = torch.device("cuda:0")  # config.gpu_name
        torch.backends.cudnn.benchmark = True
    else:
        DEVICE = torch.device("cpu")
    print("current deveice:", DEVICE)

    # 测试第一步，目标和背景
    test_dataset_1 = loader.Dataset_2(cemlabel='',  # cem_label_1.mat
                                      data=args.data,
                                      mode="test_1",
                                      channel=64,
                                      padding=0,
                                      input_spectral='target1')
    test_data_1 = torch.utils.data.DataLoader(test_dataset_1, batch_size=args.batch_size, shuffle=False, num_workers=1,
                                              drop_last=True)
    test_dataset_2 = loader.Dataset_2(cemlabel='', data=args.data,
                                      mode="test_2",
                                      channel=64,
                                      padding=0,
                                      input_spectral='target2')
    test_data_2 = torch.utils.data.DataLoader(test_dataset_2, batch_size=args.batch_size, shuffle=False, num_workers=1,
                                              drop_last=True)
    test_dataset_3 = loader.Dataset_2(cemlabel='', data=args.data,
                                      mode="test_3",
                                      channel=64,
                                      padding=0,
                                      input_spectral='target3')
    test_data_3 = torch.utils.data.DataLoader(test_dataset_3, batch_size=args.batch_size, shuffle=False, num_workers=1,
                                              drop_last=True)
    # test_dataset_4 = loader.Dataset_2(cemlabel='', data=args.data,
    #                                   mode="test_4",
    #                                   channel=64,
    #                                   padding=0,
    #                                   input_spectral='target4')
    # test_data_4 = torch.utils.data.DataLoader(test_dataset_4, batch_size=args.batch_size, shuffle=False, num_workers=1,
    #                                           drop_last=True)
    # model = HSI_model.Model_1().to(DEVICE)
    model = HSI_model.MSDU_Network().to(DEVICE)
    # model = HSI_model.SiameseNetwork().to(DEVICE)
    # model = torch.nn.DataParallel(model)
    model.load_state_dict(torch.load(args.model, map_location=DEVICE))
    # model.load_state_dict(torch.load('./model/X4_target20.9993655341003731.pth', map_location=DEVICE))
    if args.target == 'target1':
        test_data = test_data_1
    elif args.target == 'target2':
        test_data = test_data_2
    elif args.target == 'target3':
        test_data = test_data_3
    # elif args.target == 'target4':
    #     test_data = test_data_4
    else:
        print("目标缺失")
    model.eval()
    with torch.no_grad():
        total_num = 0
        for batch, (ts, data, target) in enumerate(test_data):
            # print("start eval")
            data = data.float().to(DEVICE)
            ts = ts.float().to(DEVICE)
            feature, out = model(data, ts)
            total_num += data.size(0)
            print("测试阶段：", args.target)
            AUC = plot_roc_curve(target, out.cpu(), "target3")
            file_name = f'./result/X4/{args.target}out_{str(AUC)}.mat'
            scipy.io.savemat(file_name, {'out': out.cpu().detach().numpy()})
            # print('over')



if __name__ == '__main__':
    target = {
        1: 'target1',
        2: 'target2',
        3: 'target3',
        4: 'target4'
    }
    for t in range(1, 4):
        # 加载 model_paths 字典从文件
        with open('model_paths.pkl', 'rb') as f:
            model_paths = pickle.load(f)
            # model_paths[3] = './model/X3_target40.9999693953587396.pth'
            # model_paths[1] = './model/X3_target30.958499817734034.pth'
            # # # 保存 model_paths 字典到文件
            # with open('model_paths_X3.pkl', 'wb') as f:
            #     pickle.dump(model_paths, f)
        select = matrix(input_dim=130, hidden_dim=128)
        index, model = select.get_model(model_paths=model_paths, target=target[t])
        # print(model_paths[index.item()])
        parser = argparse.ArgumentParser(description='PLRS')
        parser.add_argument('--model', default=model, type=str, help='')
        parser.add_argument('--target', default=target[t], type=str, help='')
        # parser.add_argument('--batch_size', default=512 * 217, type=int, help='')
        # parser.add_argument('--batch_size', default=189 * 398, type=int, help='')
        parser.add_argument('--batch_size', default=192 * 398, type=int, help='')
        # parser.add_argument('--data', default="./data/Salinas_new.mat", type=str,
        # parser.add_argument('--data', default="./data/X3/Xijing_3.mat", type=str,
        parser.add_argument('--data', default="./data/Xijing_4.mat", type=str,
                            help='')
        args = parser.parse_args()
        test(args, model_paths)
