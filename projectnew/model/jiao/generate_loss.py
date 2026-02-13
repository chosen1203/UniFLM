import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix
import seaborn as sns

# 1. 配置
BATCH_SIZE = 64
EPOCHS = 12  # 增加轮数确保收敛
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. 数据处理
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])
train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST('./data', train=False, transform=transform)
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1000, shuffle=False)

# 3. 网络架构 (保持不变)
class ConvNet(nn.Module):
    def __init__(self):
        super(ConvNet, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        return x

# 4. 训练与绘图辅助
model = ConvNet().to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=0.001)
loss_history = []

def train(epoch):
    model.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(DEVICE), target.to(DEVICE)
        optimizer.zero_grad()
        output = model(data)
        loss = F.cross_entropy(output, target)
        loss.backward()
        optimizer.step()
        if batch_idx % 100 == 0:
            loss_history.append(loss.item())
            print(f'Epoch {epoch}: Loss {loss.item():.4f}')

def get_all_preds(model, loader):
    all_preds = torch.tensor([]).to(DEVICE)
    all_targets = torch.tensor([]).to(DEVICE)
    model.eval()
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(DEVICE), target.to(DEVICE)
            output = model(data)
            all_preds = torch.cat((all_preds, output.argmax(dim=1)), dim=0)
            all_targets = torch.cat((all_targets, target), dim=0)
    return all_preds.cpu(), all_targets.cpu()

# --- 主流程 ---
print("开始训练...")
for epoch in range(1, EPOCHS + 1):
    train(epoch)

# 保存Loss图
plt.figure(figsize=(10, 5))
plt.plot(loss_history)
plt.title("Training Loss Curve (Empirical Risk)")
plt.xlabel("Iterations (x100)")
plt.ylabel("Cross Entropy Loss")
plt.grid(True)
plt.savefig("loss_curve.png")
print("保存 loss_curve.png")

# 计算精度和混淆矩阵
preds, targets = get_all_preds(model, test_loader)
correct = preds.eq(targets).sum().item()
acc = correct / len(targets)
print(f"最终测试集精度: {acc*100:.2f}%")

# 绘制混淆矩阵
cm = confusion_matrix(targets, preds)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title(f'Confusion Matrix (Accuracy: {acc*100:.2f}%)')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.savefig("confusion_matrix.png")
print("保存 confusion_matrix.png")