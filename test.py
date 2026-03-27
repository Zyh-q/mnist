import torch
import torch.nn as nn
from torchvision import datasets, transforms
import os
from torchvision.utils import save_image

class LeNet5(nn.Module):
    def __init__(self):
        super(LeNet5, self).__init__()
        self.conv1 = nn.Conv2d(1, 6, 5, padding=2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = torch.max_pool2d(torch.relu(self.conv1(x)), 2)
        x = torch.max_pool2d(torch.relu(self.conv2(x)), 2)
        x = x.view(-1, 16 * 5 * 5)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x

print("正在准备数据...")
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

model = LeNet5()
model.load_state_dict(torch.load('./model/my_lenet.pth'))
model.eval()

test_data = datasets.MNIST(root='./data', train=False, transform=transform)
img, label = test_data[77] 

with torch.no_grad():
    output = model(img.unsqueeze(0))
    print(output)
    prediction = torch.argmax(output, 1).item()

print(f"训练成果：AI 识别为 {prediction}，真实答案是 {label}")
if prediction == label:
    print("模型已经完全学会了。")
image_dir = './image'
if not os.path.exists(image_dir):
    os.makedirs(image_dir)
    print(f"已创建文件夹: {image_dir}")
save_path = os.path.join(image_dir, f"mnist_test_label_{label}.png")
save_image(img, save_path)
print(f"图片已保存至: {save_path}")
