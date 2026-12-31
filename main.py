import torch
import torch.nn as nn
import torch.optim as optim
import os
from VGG19 import VGG
import numpy as np
import random
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from torch.utils.tensorboard import SummaryWriter

from data import CLASSES as classes, load_datasets, split_train_val, make_loader
from engine import train_one_epoch, validate_one_epoch, evaluate_test, print_class_accuracy

writer = SummaryWriter('runs/vgg')

device = 'cuda' if torch.cuda.is_available() else 'cpu'

def set_seed(seed=2026):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


epochs = 300
batchsize = 128
best_acc = 0
#0.4914、0.4822、0.4465
#0.2470、0.2435、0.2616

# 数据预处理（transform_train / transform_test）与数据集由 data.py 统一提供
trainset, trainset_no_aug, testset = load_datasets()


def validating(epoch, net, valloader, criterion, writer, optimizer, scheduler):
    global best_acc
    epoch_loss, epoch_acc = validate_one_epoch(epoch, net, valloader, criterion, device, writer)

    latest_state = {
        'net': net.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
        'acc': epoch_acc,
        'epoch': epoch,
        'best_acc': best_acc
    }
    os.makedirs('./mynet', exist_ok=True)
    torch.save(latest_state, './mynet/latest.pth')

    print(f'Epoch Accuracy : {epoch_acc:.2f}')
    if epoch_acc > best_acc:
        print('Accuracy Raised, Saving...')
        state = {
            'net' : net.state_dict(),
            'epoch' : epoch
        }
        best_acc = epoch_acc
        os.makedirs('./mynet', exist_ok=True)
        torch.save(state, './mynet/parameters.pth')


def finaltest(model_path='./mynet/parameters.pth'):
    bestpara = torch.load(model_path, map_location='cpu')

    print(f"\n FinalTest(using best parameters)...")
    print(f'Best accuracy from epoch : {bestpara["epoch"]}')

    # 1. 初始化模型并加载权重
    net = VGG().to(device)
    net.load_state_dict(bestpara['net'])

    # 2. 准备测试数据
    testloader = make_loader(testset, shuffle=False)

    # 3. 推理并统计
    overall_acc, class_correct, class_total, all_preds, all_targets = evaluate_test(
        net, testloader, device)

    # 4. 计算并输出结果
    print(f"Overall Accuracy: {overall_acc:.2f}%")
    print_class_accuracy(class_correct, class_total)

    cm = confusion_matrix(all_targets, all_preds)
    cm_norm = cm.astype('float') / cm.sum(axis=1, keepdims=True)
    tick_marks = np.arange(len(classes))

    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     horizontalalignment="center",
                     color="white" if cm[i, j] > thresh else "black")

    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    os.makedirs('./mynet', exist_ok=True)
    plt.savefig('./mynet/confusion_matrix.png', dpi=200)
    plt.show()
    plt.close()


    plt.figure(figsize=(10, 8))
    plt.imshow(cm_norm, interpolation='nearest', cmap=plt.cm.Blues, vmin=0, vmax=1)
    plt.title('Normalized Confusion Matrix')
    plt.colorbar()
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    for i in range(cm_norm.shape[0]):
        for j in range(cm_norm.shape[1]):
            plt.text(j, i, format(cm_norm[i, j], '.2f'),
                     horizontalalignment="center",
                     color="white" if cm_norm[i, j] > 0.5 else "black")

    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    plt.savefig('./mynet/confusion_matrix_normalized.png', dpi=200)
    plt.show()
    plt.close()


def visualize_predictions(model_path='./mynet/parameters.pth', n_show=8):
    import matplotlib.pyplot as plt

    # 反归一化，用于显示图像
    def denormalize(img_tensor):
        mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
        std = torch.tensor([0.2470, 0.2435, 0.2610]).view(3, 1, 1)
        img = img_tensor.cpu() * std + mean
        img = torch.clamp(img, 0, 1)
        return img.permute(1, 2, 0).numpy()

    # 绘制网格图
    def plot_samples(imgs, trues, preds, title, save_path, ncols=4):
        if len(imgs) == 0:
            print(f"{title}: 没有可展示的样本")
            return
        nrows = (len(imgs) + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.5, nrows * 3))
        axes = np.array(axes).flatten()
        for idx in range(nrows * ncols):
            ax = axes[idx]
            ax.axis('off')
            if idx < len(imgs):
                ax.imshow(imgs[idx])
                ax.set_title(f"True: {classes[trues[idx]]}\nPred: {classes[preds[idx]]}", fontsize=10)
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        plt.show()
        plt.close()

    # 1. 加载模型
    bestpara = torch.load(model_path, map_location='cpu')
    net = VGG().to(device)
    net.load_state_dict(bestpara['net'])
    net.eval()

    testloader = make_loader(testset, shuffle=False)

    # 2. 准备存储变量
    correct_imgs, correct_trues, correct_preds = [], [], []
    wrong_imgs, wrong_trues, wrong_preds = [], [], []

    # 3. 遍历测试集
    with torch.no_grad():
        for inputs, targets in testloader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = net(inputs)
            _, predicted = outputs.max(1)

            for i in range(targets.size(0)):
                label = targets[i].item()
                pred = predicted[i].item()

                if pred == label:
                    if len(correct_imgs) < n_show:
                        correct_imgs.append(denormalize(inputs[i]))
                        correct_trues.append(label)
                        correct_preds.append(pred)
                else:
                    if len(wrong_imgs) < n_show:
                        wrong_imgs.append(denormalize(inputs[i]))
                        wrong_trues.append(label)
                        wrong_preds.append(pred)

            # 如果正确和错误的样本都收集够了，提前结束
            if len(correct_imgs) >= n_show and len(wrong_imgs) >= n_show:
                break

    # 4. 绘图并保存
    os.makedirs('./mynet', exist_ok=True)
    plot_samples(correct_imgs, correct_trues, correct_preds,
                 'Correct Predictions', './mynet/predictions_correct.png')
    plot_samples(wrong_imgs, wrong_trues, wrong_preds,
                 'Wrong Predictions', './mynet/predictions_wrong.png')

def main():
    train_dataset, val_dataset = split_train_val(trainset, trainset_no_aug)

    trainloader = make_loader(train_dataset, shuffle=True, batch_size=batchsize)
    valloader = make_loader(val_dataset, shuffle=False, batch_size=batchsize)

    net = VGG()
    net = net.to(device)
    dummy_input = torch.randn(1, 3, 32, 32).to(device)
    writer.add_graph(net, dummy_input)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    start_epoch = 0
    resume_path = './mynet/latest.pth'

#CheckPoint Restore
    if os.path.exists(resume_path):
        print(f"Found Checkpoint，Restoring...")
        checkpoint = torch.load(resume_path, map_location=device)

        # 恢复模型、优化器、学习率调度器
        net.load_state_dict(checkpoint['net'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])

        # 恢复 epoch 和 best_acc
        start_epoch = checkpoint['epoch'] + 1
        best_acc = checkpoint.get('best_acc', 0.0)
    else:
        print("Training from beginning...")

    for epoch in range(start_epoch, epochs):
        train_one_epoch(epoch, net, trainloader, optimizer, criterion, device, writer)
        validating(epoch, net, valloader, criterion, writer, optimizer, scheduler)
        scheduler.step()

    writer.close()

if __name__ == '__main__':
    print(f'Training on {device}')
    set_seed()
    main()
    finaltest()
    visualize_predictions()
