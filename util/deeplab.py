# Copyright (c) 2020, Roy Or-El. All rights reserved.
#
# This work is licensed under the Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# To view a copy of this license, visit
# http://creativecommons.org/licenses/by-nc-sa/4.0/ or send a letter to
# Creative Commons, PO Box 1866, Mountain View, CA 94042, USA.

# This file was taken as is from the https://github.com/chenxi116/DeepLabv3.pytorch repository.

import torch
import torch.nn as nn
import math
import torch.utils.model_zoo as model_zoo
from torch.nn import functional as F


__all__ = ['ResNet', 'resnet50', 'resnet101', 'resnet152']


model_urls = {
    'resnet50': 'https://download.pytorch.org/models/resnet50-19c8e357.pth',
    'resnet101': 'https://download.pytorch.org/models/resnet101-5d3b4d8f.pth',
    'resnet152': 'https://download.pytorch.org/models/resnet152-b121ed2d.pth',
}


# 实现一个自定义的卷积层和ASPP模块，以便于在训练模型时使用。
# Conv2d是一个卷积层的实现，它在正向传播时对权重进行了标准化。
# 自定义的卷积层，对权重进行标准化
class Conv2d(nn.Conv2d):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, dilation=1, groups=1, bias=True):
        super(Conv2d, self).__init__(in_channels, out_channels, kernel_size, stride,
                 padding, dilation, groups, bias)

    def forward(self, x):
        weight = self.weight  # 获取权重
        # 计算权重的均值
        weight_mean = weight.mean(dim=1, keepdim=True).mean(dim=2,
                                  keepdim=True).mean(dim=3, keepdim=True)
        weight = weight - weight_mean  # 减去均值
        # 计算标准差
        std = weight.view(weight.size(0), -1).std(dim=1).view(-1, 1, 1, 1) + 1e-5
        weight = weight / std.expand_as(weight)  # 除以标准差，进行标准化
        return F.conv2d(x, weight, self.bias, self.stride,
                        self.padding, self.dilation, self.groups)  # 进行卷积操作

# Atrous Spatial Pyramid Pooling (ASPP)模块。ASPP（Atrous Spatial Pyramid Pooling）是一种特殊的卷积网络结构，用于捕获多尺度的信息。
class ASPP(nn.Module):
    def __init__(self, C, depth, num_classes, conv=nn.Conv2d, norm=nn.BatchNorm2d, momentum=0.0003, mult=1):
        super(ASPP, self).__init__()
        self._C = C
        self._depth = depth
        self._num_classes = num_classes

        self.global_pooling = nn.AdaptiveAvgPool2d(1)  # 全局平均池化层
        self.relu = nn.ReLU(inplace=True)  # ReLU激活函数
        # 定义五个卷积层，其中四个具有不同的空洞率
        self.aspp1 = conv(C, depth, kernel_size=1, stride=1, bias=False)
        self.aspp2 = conv(C, depth, kernel_size=3, stride=1,
                               dilation=int(6*mult), padding=int(6*mult),
                               bias=False)
        self.aspp3 = conv(C, depth, kernel_size=3, stride=1,
                               dilation=int(12*mult), padding=int(12*mult),
                               bias=False)
        self.aspp4 = conv(C, depth, kernel_size=3, stride=1,
                               dilation=int(18*mult), padding=int(18*mult),
                               bias=False)
        self.aspp5 = conv(C, depth, kernel_size=1, stride=1, bias=False)
        # 定义五个批量归一化层
        self.aspp1_bn = norm(depth, momentum)
        self.aspp2_bn = norm(depth, momentum)
        self.aspp3_bn = norm(depth, momentum)
        self.aspp4_bn = norm(depth, momentum)
        self.aspp5_bn = norm(depth, momentum)
        # 定义两个卷积层
        self.conv2 = conv(depth * 5, depth, kernel_size=1, stride=1,
                               bias=False)
        self.bn2 = norm(depth, momentum)
        self.conv3 = nn.Conv2d(depth, num_classes, kernel_size=1, stride=1)

    def forward(self, x):
        # 对输入进行五种不同的卷积操作
        x1 = self.aspp1(x)
        x1 = self.aspp1_bn(x1)
        x1 = self.relu(x1)
        x2 = self.aspp2(x)
        x2 = self.aspp2_bn(x2)
        x2 = self.relu(x2)
        x3 = self.aspp3(x)
        x3 = self.aspp3_bn(x3)
        x3 = self.relu(x3)
        x4 = self.aspp4(x)
        x4 = self.aspp4_bn(x4)
        x4 = self.relu(x4)
        x5 = self.global_pooling(x)
        x5 = self.aspp5(x5)
        x5 = self.aspp5_bn(x5)
        x5 = self.relu(x5)
        # 上采样到原始尺寸
        x5 = nn.Upsample((x.shape[2], x.shape[3]), mode='bilinear',
                         align_corners=True)(x5)
        # 将五个卷积的结果沿通道维度拼接在一起
        x = torch.cat((x1, x2, x3, x4, x5), 1)
        # 通过卷积和激活函数处理
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.conv3(x)

        return x

# 定义了一个名为Bottleneck的类，它是ResNet（残差网络）的一个关键组成部分。主要用于实现一个Bottleneck模块。
# 定义Bottleneck类，继承自nn.Module
class Bottleneck(nn.Module):
    # 扩展系数，用于控制网络的宽度
    expansion = 4

    # 初始化函数
    def __init__(self, inplanes, planes, stride=1, downsample=None, dilation=1, conv=None, norm=None):
        super(Bottleneck, self).__init__()
        # 第一个卷积层，1x1卷积，用于降维
        self.conv1 = conv(inplanes, planes, kernel_size=1, bias=False)
        # 第一个批量归一化层
        self.bn1 = norm(planes)
        # 第二个卷积层，3x3卷积，用于提取特征
        self.conv2 = conv(planes, planes, kernel_size=3, stride=stride,
                               dilation=dilation, padding=dilation, bias=False)
        # 第二个批量归一化层
        self.bn2 = norm(planes)
        # 第三个卷积层，1x1卷积，用于升维
        self.conv3 = conv(planes, planes * self.expansion, kernel_size=1, bias=False)
        # 第三个批量归一化层
        self.bn3 = norm(planes * self.expansion)
        # ReLU激活函数
        self.relu = nn.ReLU(inplace=True)
        # 下采样操作，如果需要的话
        self.downsample = downsample
        # 步长，用于控制卷积的滑动步长
        self.stride = stride

    # 前向传播函数
    def forward(self, x):
        # 保存输入，用于后面的残差连接
        residual = x

        # 通过第一个卷积层、批量归一化层和ReLU激活函数
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        # 通过第二个卷积层、批量归一化层和ReLU激活函数
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        # 通过第三个卷积层和批量归一化层
        out = self.conv3(out)
        out = self.bn3(out)

        # 如果定义了下采样操作，对输入进行下采样
        if self.downsample is not None:
            residual = self.downsample(x)

        # 将输出和残差相加
        out += residual
        # 通过ReLU激活函数
        out = self.relu(out)

        # 返回输出
        return out

# 实现一个ResNet模型。
# 定义ResNet类，继承自nn.Module，它是ResNet（残差网络）的实现
class ResNet(nn.Module):
    # 初始化函数
    def __init__(self, block, layers, num_classes, num_groups=None, weight_std=False, beta=False):
        self.inplanes = 64  # 初始通道数
        # 根据是否使用组归一化来选择归一化层
        self.norm = lambda planes, momentum=0.05: nn.BatchNorm2d(planes, momentum=momentum) if num_groups is None else nn.GroupNorm(num_groups, planes)
        # 根据是否使用权重标准化来选择卷积层
        self.conv = Conv2d if weight_std else nn.Conv2d

        super(ResNet, self).__init__()
        # 根据beta参数选择不同的初始卷积层
        if not beta:
            self.conv1 = self.conv(3, 64, kernel_size=7, stride=2, padding=3,
                                   bias=False)
        else:
            self.conv1 = nn.Sequential(
                self.conv(3, 64, 3, stride=2, padding=1, bias=False),
                self.conv(64, 64, 3, stride=1, padding=1, bias=False),
                self.conv(64, 64, 3, stride=1, padding=1, bias=False))
        self.bn1 = self.norm(64)  # 归一化层
        self.relu = nn.ReLU(inplace=True)  # ReLU激活函数
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)  # 最大池化层
        # 构建四个残差层
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=1,
                                       dilation=2)
        # ASPP模块
        self.aspp = ASPP(512 * block.expansion, 256, num_classes, conv=self.conv, norm=self.norm)

        # 初始化权重
        for m in self.modules():
            if isinstance(m, self.conv):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.GroupNorm):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    # 构建残差层
    def _make_layer(self, block, planes, blocks, stride=1, dilation=1):
        downsample = None
        # 如果步长不为1，或者通道数有变化，则需要进行下采样
        if stride != 1 or dilation != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                self.conv(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, dilation=max(1, dilation/2), bias=False),
                self.norm(planes * block.expansion),
            )

        layers = []
        # 添加第一个残差块，可能包含下采样操作
        layers.append(block(self.inplanes, planes, stride, downsample, dilation=max(1, dilation/2), conv=self.conv, norm=self.norm))
        self.inplanes = planes * block.expansion
        # 添加其他的残差块
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes, dilation=dilation, conv=self.conv, norm=self.norm))

        return nn.Sequential(*layers)

    # 前向传播函数
    def forward(self, x):
        size = (x.shape[2], x.shape[3])  # 保存原始尺寸
        x = self.conv1(x)  # 通过初始卷积层
        x = self.bn1(x)  # 通过归一化层
        x = self.relu(x)  # 通过ReLU激活函数
        x = self.maxpool(x)  # 通过最大池化层

        x = self.layer1(x)  # 通过第一个残差层
        x = self.layer2(x)  # 通过第二个残差层
        x = self.layer3(x)  # 通过第三个残差层
        x = self.layer4(x)  # 通过第四个残差层

        x = self.aspp(x)  # 通过ASPP模块
        x = nn.Upsample(size, mode='bilinear', align_corners=True)(x)  # 上采样到原始尺寸
        return x  # 返回输出

# 构建ResNet-50、ResNet-101和ResNet-152模型。创建不同版本的ResNet模型。
# 构建ResNet-50模型的函数
def resnet50(pretrained=False, **kwargs):
    """
    Args:
        pretrained (bool): 如果为True，则返回在ImageNet上预训练的模型
    """
    # 创建ResNet模型，使用Bottleneck作为基本块，[3, 4, 6, 3]定义了每个层级的基本块数量
    model = ResNet(Bottleneck, [3, 4, 6, 3], **kwargs)
    # 如果需要预训练模型，则加载预训练权重
    if pretrained:
        model.load_state_dict(model_zoo.load_url(model_urls['resnet50']))
    return model  # 返回创建的模型

# 构建ResNet-101模型的函数
def resnet101(pretrained=False, num_groups=None, weight_std=False, **kwargs):
    """
    Args:
        pretrained (bool): 如果为True，则返回在ImageNet上预训练的模型
    """
    # 创建ResNet模型，使用Bottleneck作为基本块，[3, 4, 23, 3]定义了每个层级的基本块数量
    model = ResNet(Bottleneck, [3, 4, 23, 3], num_groups=num_groups, weight_std=weight_std, **kwargs)
    # 如果需要预训练模型，则加载预训练权重
    if pretrained:
        model_dict = model.state_dict()  # 获取模型的状态字典
        # 根据是否使用组归一化和权重标准化来加载不同的预训练权重
        if num_groups and weight_std:
            pretrained_dict = torch.load('deeplab_model/R-101-GN-WS.pth.tar')  # 加载预训练权重
            # 获取预训练权重和模型权重的交集
            overlap_dict = {k[7:]: v for k, v in pretrained_dict.items() if k[7:] in model_dict}
            assert len(overlap_dict) == 312  # 确保交集的长度为312
        elif not num_groups and not weight_std:
            pretrained_dict = model_zoo.load_url(model_urls['resnet101'])  # 加载预训练权重
            # 获取预训练权重和模型权重的交集
            overlap_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
        else:
            raise ValueError('Currently only support BN or GN+WS')  # 如果既不使用BN也不使用GN+WS，则抛出错误
        model_dict.update(overlap_dict)  # 更新模型的权重
        model.load_state_dict(model_dict)  # 加载更新后的权重
    return model  # 返回创建的模型

# 构建ResNet-152模型的函数
def resnet152(pretrained=False, **kwargs):
    """
    Args:
        pretrained (bool): 如果为True，则返回在ImageNet上预训练的模型
    """
    # 创建ResNet模型，使用Bottleneck作为基本块，[3, 8, 36, 3]定义了每个层级的基本块数量
    model = ResNet(Bottleneck, [3, 8, 36, 3], **kwargs)
    # 如果需要预训练模型，则加载预训练权重
    if pretrained:
        model.load_state_dict(model_zoo.load_url(model_urls['resnet152']))
    return model  # 返回创建的模型
