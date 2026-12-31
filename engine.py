"""训练 / 验证 / 测试的公共流程。

main.py 和 pretrained_resnet18.py 共用；TensorBoard 记录由可选的 writer 参数控制。
"""
import sys
import torch
from tqdm import tqdm

from data import CLASSES


def train_one_epoch(epoch, net, trainloader, optimizer, criterion, device, writer=None):
    net.train()
    train_loss = 0.0
    correct = 0
    total = 0
    pbar = tqdm(trainloader, desc=f'Train Epoch {epoch}', file=sys.stdout)
    for inputs, targets in pbar:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = net(inputs)
        loss = criterion(outputs, targets)

        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

        pbar.set_postfix({'loss': loss.item(), 'acc': 100. * correct / total})

    epoch_loss = train_loss / len(trainloader)
    epoch_acc = 100. * correct / total

    if writer is not None:
        writer.add_scalar('Loss/train', epoch_loss, epoch)
        writer.add_scalar('Accuracy/train', epoch_acc, epoch)

    return epoch_loss, epoch_acc


def validate_one_epoch(epoch, net, valloader, criterion, device, writer=None):
    net.eval()
    test_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        pbar = tqdm(valloader, desc='Validating...', file=sys.stdout)
        for inputs, targets in pbar:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = net(inputs)
            loss = criterion(outputs, targets)

            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

        epoch_loss = test_loss / len(valloader)
        epoch_acc = 100. * correct / total

    if writer is not None:
        writer.add_scalar('Loss/validation', epoch_loss, epoch)
        writer.add_scalar('Accuracy/validation', epoch_acc, epoch)

    return epoch_loss, epoch_acc


def evaluate_test(net, testloader, device):
    """在测试集上推理。

    返回 (overall_acc, class_correct, class_total, all_preds, all_targets)，
    后两者供混淆矩阵使用。
    """
    net.eval()
    total = 0
    correct_total = 0
    class_correct = [0] * 10
    class_total = [0] * 10

    all_preds = []
    all_targets = []

    with torch.no_grad():
        for inputs, targets in testloader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = net(inputs)
            _, predicted = outputs.max(1)

            # 总体统计
            total += targets.size(0)
            correct_total += predicted.eq(targets).sum().item()

            # 分类统计
            for i in range(targets.size(0)):
                label = targets[i].item()
                class_total[label] += 1
                if predicted[i].item() == label:
                    class_correct[label] += 1

            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

    overall_acc = 100. * correct_total / total
    return overall_acc, class_correct, class_total, all_preds, all_targets


def print_class_accuracy(class_correct, class_total, classes=CLASSES):
    print(f"{'Class':<12} | {'准确率 (Accuracy)':<15}")
    for i in range(10):
        class_acc = 100. * class_correct[i] / class_total[i]
        print(f"{classes[i]:<12} | {class_acc:>6.2f}%  ({class_correct[i]}/{class_total[i]})")
