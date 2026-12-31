import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
import os

from data import load_datasets, split_train_val, make_loader
from engine import train_one_epoch, validate_one_epoch, evaluate_test, print_class_accuracy

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# 1. 数据预处理与数据集由 data.py 统一提供
trainset, trainset_no_aug, testset = load_datasets()


# 2. 构建迁移学习模型
def get_resnet18():
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    # 适配 32x32：将 7x7 卷积替换为 3x3，步长改为 1，去掉原有的 MaxPool
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()

    # 替换最后的分类头 (10类)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 10)

    return model.to(device)


# 3. 最终独立测试函数
def finaltest(model, testloader):
    print("\n" + "=" * 50)
    print("FinalTest (using best parameters)...")
    print("=" * 50)

    overall_acc, class_correct, class_total, _, _ = evaluate_test(model, testloader, device)
    print(f"Overall Accuracy: {overall_acc:.2f}%\n")
    print_class_accuracy(class_correct, class_total)
    print("=" * 50)


if __name__ == '__main__':
    print(f'Training on {device}')

    # 划分 10% 验证集
    train_dataset, val_dataset = split_train_val(trainset, trainset_no_aug)

    trainloader = make_loader(train_dataset, shuffle=True)
    valloader = make_loader(val_dataset, shuffle=False)
    testloader = make_loader(testset, shuffle=False)

    # 超参数设置
    epochs = 20
    net = get_resnet18()
    criterion = nn.CrossEntropyLoss()

    # 微调学习率
    optimizer = optim.SGD(net.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0
    os.makedirs('./mynet', exist_ok=True)

    for epoch in range(epochs):
        # 调用带进度条的训练和验证
        train_loss, train_acc = train_one_epoch(epoch, net, trainloader, optimizer, criterion, device)
        val_loss, val_acc = validate_one_epoch(epoch, net, valloader, criterion, device)
        scheduler.step()

        print(f'Epoch {epoch + 1} Summary: Train Acc {train_acc:.2f}% | Val Acc {val_acc:.2f}%')

        # 保存最佳模型
        if val_acc > best_acc:
            print('Accuracy Raised, Saving...')
            best_acc = val_acc
            torch.save(net.state_dict(), './mynet/resnet18_best.pth')

    print(f"\nTraining Complete! Best Val Acc: {best_acc:.2f}%")

    # 加载最佳权重进行最终测试
    net.load_state_dict(torch.load('./mynet/resnet18_best.pth'))
    finaltest(net, testloader)
