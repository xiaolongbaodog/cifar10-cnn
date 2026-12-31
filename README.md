# CIFAR-10 图像分类：VGG-19 与预训练 ResNet-18

基于 PyTorch 的 CIFAR-10 图像分类项目，包含两个实验脚本：

- **`main.py`**：从零训练带 BatchNorm 的 VGG-19（19 层 = 16 卷积 + 3 全连接），支持断点续训、最佳模型保存、TensorBoard 记录、混淆矩阵与预测样本可视化。
- **`pretrained_resnet18.py`**：使用 ImageNet 预训练的 ResNet-18 做迁移学习，适配 32×32 输入，作为对比实验。

## 项目结构

```
CNN/
├── main.py                  VGG-19 训练 / 验证 / 测试 / 可视化主入口
├── pretrained_resnet18.py   ResNet-18 迁移学习对比实验
├── VGG19.py                 VGG-19 模型定义（带 BatchNorm）
├── data.py                  数据预处理、数据集加载、验证集划分、DataLoader 构建
├── engine.py                训练 / 验证 / 测试的公共流程
├── requirements.txt         Python 依赖
├── LICENSE                  MIT License
└── .gitignore
```

- `data.py` 和 `engine.py` 为两个实验共用的数据与训练逻辑，保证数据划分、增强和评估口径一致。
- 运行生成的 `data/`、`runs/`、`mynet/` 均在 `.gitignore` 中，不会提交到仓库。

## 环境依赖

- Python 3.10+（Python 3.12 下测试通过）
- PyTorch 2.x、torchvision
- 其他依赖见 `requirements.txt`

安装：

```bash
pip install -r requirements.txt
```

> 有 NVIDIA GPU 时会自动使用 CUDA，否则使用 CPU。完整训练 VGG-19 建议使用 GPU。

## 数据

使用 `torchvision.datasets.CIFAR10`，首次运行会自动下载 CIFAR-10 到 `./data`（约 170 MB），无需手动准备。

- 训练集 50,000 张，测试集 10,000 张，32×32 RGB 图像，10 个类别。
- 标准化参数：均值 `(0.4914, 0.4822, 0.4465)`，标准差 `(0.2470, 0.2435, 0.2610)`。
- 训练增强：`RandomCrop(32, padding=4)` + `RandomHorizontalFlip`。
- 从训练集中按固定种子（2026）划出 10% 作为验证集（验证集不做增强），训练集与验证集划分在所有实验中保持一致。

## 使用方法

### 1. 训练 VGG-19

```bash
python main.py
```

流程：训练（最多 300 个 epoch，中断后可从 `mynet/latest.pth` 自动恢复）→ 最终测试 → 可视化。

- 优化器：SGD，`lr=0.01`，`momentum=0.9`，`weight_decay=5e-4`
- 学习率调度：`CosineAnnealingLR`（`T_max=300`）
- 损失函数：交叉熵
- 批大小：128

也可直接调用测试与可视化函数（需已有 `mynet/parameters.pth`）：

```python
import main
main.finaltest()              # 总体准确率 + 逐类准确率 + 混淆矩阵
main.visualize_predictions()  # 可视化预测正确 / 错误的样本
```

### 2. 训练预训练 ResNet-18

```bash
python pretrained_resnet18.py
```

- 加载 `torchvision.models.resnet18` 的 ImageNet 预训练权重（首次运行需联网下载）。
- 适配 32×32 输入：首层卷积改为 3×3、stride 1，移除 MaxPool；分类头替换为 10 类全连接层。
- 训练 20 个 epoch，批大小 128，优化器与调度策略同上。

### 3. 查看 TensorBoard

`main.py` 的训练/验证指标写入 `runs/vgg`：

```bash
tensorboard --logdir runs
```

## 输出文件

运行后在 `mynet/` 目录下生成（不纳入版本控制）：

| 文件 | 说明 |
| --- | --- |
| `latest.pth` | VGG-19 最新检查点（模型、优化器、调度器、epoch、best_acc），用于断点续训 |
| `parameters.pth` | VGG-19 验证集准确率最高时的权重 |
| `confusion_matrix.png` | 测试集混淆矩阵（未归一化） |
| `confusion_matrix_normalized.png` | 测试集混淆矩阵（按真实类别归一化） |
| `predictions_correct.png` | 预测正确样本示例 |
| `predictions_wrong.png` | 预测错误样本示例 |
| `resnet18_best.pth` | ResNet-18 验证集准确率最高时的权重 |

## 复现性说明

- `main.py` 固定随机种子（Python、NumPy、PyTorch，种子 2026），并开启 cuDNN 确定性模式。
- 验证集划分使用固定种子，两个脚本使用完全相同的划分。
- 不同 GPU / PyTorch 版本下数值仍可能有细微差异。

## License

本项目基于 [MIT License](LICENSE) 开源。
