import argparse
import os
import numpy as np
import torchvision.transforms as transforms
from torchvision.utils import save_image
from torch.utils.data import DataLoader
from torchvision import datasets
import torch.nn as nn
import torch

# 创建文件夹
os.makedirs("images", exist_ok=True)
os.makedirs("save", exist_ok=True)
os.makedirs("datasets/FashionMNIST", exist_ok=True)

# 超参数配置
parser = argparse.ArgumentParser()
parser.add_argument("--n_epochs", type=int, default=50, help="number of epochs of training")
parser.add_argument("--batch_size", type=int, default=256, help="size of the batches")
parser.add_argument("--lr", type=float, default=0.0016, help="adam: learning rate")
parser.add_argument("--b1", type=float, default=0.5, help="adam: decay of first order momentum of gradient")
parser.add_argument("--b2", type=float, default=0.999, help="adam: decay of first order momentum of gradient")
parser.add_argument("--n_cpu", type=int, default=2, help="number of cpu threads to use during batch generation")
parser.add_argument("--latent_dim", type=int, default=256, help="dimensionality of the latent space")
parser.add_argument("--img_size", type=int, default=28, help="size of each image dimension")
parser.add_argument("--channels", type=int, default=1, help="number of image channels")
parser.add_argument("--sample_interval", type=int, default=500, help="interval betwen image samples")
opt = parser.parse_args()

print(opt)

# 图像的尺寸:(1, 28, 28), 和图像的像素面积:(784)
img_shape = (opt.channels, opt.img_size, opt.img_size)
img_area = np.prod(img_shape)

# 设置设备（CPU或CUDA）
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# FashionMNIST数据集下载
mnist = datasets.FashionMNIST(
    root='./datasets/', train=True, download=True, transform=transforms.Compose(
        [transforms.Resize(opt.img_size), transforms.ToTensor(), transforms.Normalize([0.5], [0.5])]
    ),
)

# 配置数据加载器
dataloader = DataLoader(
    mnist,
    batch_size=opt.batch_size,
    shuffle=True,
)


# 定义判别器
class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(img_area, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def forward(self, img):
        img_flat = img.view(img.size(0), -1)
        validity = self.model(img_flat)
        return validity


# 定义生成器
class Generator(nn.Module):
    def __init__(self):
        super(Generator, self).__init__()

        def block(in_feat, out_feat, normalize=True):
            layers = [nn.Linear(in_feat, out_feat)]
            if normalize:
                layers.append(nn.BatchNorm1d(out_feat, 0.8))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *block(opt.latent_dim, 128, normalize=False),
            *block(128, 256),
            *block(256, 512),
            *block(512, 1024),
            nn.Linear(1024, img_area),
            nn.Tanh()
        )

    def forward(self, z):
        imgs = self.model(z)
        imgs = imgs.view(imgs.size(0), *img_shape)
        return imgs


# 创建生成器、判别器对象并移动到设备
generator = Generator().to(device)
discriminator = Discriminator().to(device)

# 定义损失函数
criterion = torch.nn.BCELoss()

# 定义优化函数
optimizer_G = torch.optim.Adam(generator.parameters(), lr=opt.lr, betas=(opt.b1, opt.b2))
optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=opt.lr, betas=(opt.b1, opt.b2))

# 训练
print("开始训练...")
for epoch in range(opt.n_epochs):
    for i, (imgs1, _) in enumerate(dataloader):

        # 准备数据
        imgs = imgs1.view(imgs1.size(0), -1).to(device)

        # 创建标签
        real_label = torch.ones(imgs.size(0), 1).to(device)
        fake_label = torch.zeros(imgs.size(0), 1).to(device)

        # ---------------------
        # 训练判别器
        # ---------------------
        # 真实图片损失
        real_out = discriminator(imgs)
        loss_real_D = criterion(real_out, real_label)
        real_scores = real_out

        # 假图片损失
        z = torch.randn(imgs.size(0), opt.latent_dim).to(device)
        fake_img = generator(z).detach()
        fake_out = discriminator(fake_img)
        loss_fake_D = criterion(fake_out, fake_label)
        fake_scores = fake_out

        # 总损失
        loss_D = loss_real_D + loss_fake_D
        optimizer_D.zero_grad()
        loss_D.backward()
        optimizer_D.step()

        # ---------------------
        # 训练生成器
        # ---------------------
        z = torch.randn(imgs.size(0), opt.latent_dim).to(device)
        fake_img = generator(z)
        output = discriminator(fake_img)
        loss_G = criterion(output, real_label)

        optimizer_G.zero_grad()
        loss_G.backward()
        optimizer_G.step()

        # 打印训练日志
        if (i + 1) % 200 == 0:
            print(
                "[Epoch %d/%d] [Batch %d/%d] [D loss: %.4f] [G loss: %.4f] [D real: %.4f] [D fake: %.4f]"
                % (epoch, opt.n_epochs, i, len(dataloader), loss_D.item(), loss_G.item(),
                   real_scores.data.mean(), fake_scores.data.mean())
            )

        # 保存训练过程中的图像
        batches_done = epoch * len(dataloader) + i
        if batches_done % opt.sample_interval == 0:
            save_image(fake_img.data[:36], "./images/%d.png" % batches_done, nrow=6, normalize=True)

    # 每个epoch保存一次真实图片示例
    save_image(imgs1[:36], "images/Real_img_epoch_%d.png" % epoch, nrow=6, normalize=True)

# 保存模型
torch.save(generator.state_dict(), 'save/generator.pth')
torch.save(discriminator.state_dict(), 'save/discriminator.pth')
print("训练完成！模型已保存到 save/ 目录")
print("生成的图像保存在 images/ 目录")