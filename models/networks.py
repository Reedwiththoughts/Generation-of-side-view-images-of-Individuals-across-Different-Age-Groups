### Copyright (C) 2020 Roy Or-El. All rights reserved.
### Licensed under the CC BY-NC-SA 4.0 license (https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode).
# 导入所需的库和模块
import torch
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F
import functools
from torch.autograd import grad as Grad
from torch.autograd import Function
import numpy as np
from math import sqrt
from pdb import set_trace as st

###############################################################################
# Functions
###############################################################################
# 定义权重初始化函数，创建和初始化生成器（G）和判别器（D）的函数。定义生成器和判别器的创建和初始化函数，以及一个用于打印网络结构和参数数量的函数。
def weights_init(init_type='gaussian'):
    def init_fun(m):
        classname = m.__class__.__name__
        # 如果是卷积层或线性层，并且有权重属性
        if (classname.find('Conv') == 0 or classname.find('Linear') == 0) and hasattr(m, 'weight'):
            # 根据初始化类型进行不同的初始化
            if init_type == 'gaussian':# 高斯初始化：使用均值为0，标准差为0.02的正态分布来初始化权重
                init.normal_(m.weight.data, 0.0, 0.02)
            elif init_type == 'xavier':# Xavier初始化：考虑到了前一层和后一层神经元的数量。它使用均值为0，方差为1/根号n的正态分布来初始化权重，其中n是前一层神经元的数量
                init.xavier_normal_(m.weight.data, gain=sqrt(2))
            elif init_type == 'kaiming':# Kaiming初始化：这种方法是为ReLU激活函数设计的。它使用均值为0，方差为2/n的正态分布来初始化权重，其中n是前一层神经元的数量
                init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
            elif init_type == 'orthogonal':# 正交初始化：这种方法使用一个随机的正交矩阵来初始化权重
                init.orthogonal_(m.weight.data, gain=sqrt(2))
            elif init_type == 'default':# 默认初始化（'default'）：这种方法没有进行任何初始化。在实际应用中，我们通常会使用一些特定的初始化方法
                pass
            else:
                assert 0, "Unsupported initialization: {}".format(init_type)
            # 如果有偏置属性，将偏置初始化为0
            if hasattr(m, 'bias') and m.bias is not None:
                init.constant_(m.bias.data, 0.0)
    return init_fun

# 定义获取标准化层的函数，用于获取不同类型的标准化层
def get_norm_layer(norm_type='instance'):
    # 如果标准化类型为'instance'
    if norm_type == 'instance':# 实例标准化，在每个观察中对每个通道的数据进行标准化，会计算每个实例的每个特征图的均值和方差，然后对特征图进行标准化
    #与批量标准化（在全连接层中表现良好）不同，实例标准化在卷积神经网络（CNN）中表现非常好。
    #实例标准化的一个主要应用是风格迁移，其中它可以去除内容图像的实例特定对比度信息，从而简化生成过程
        norm_layer = functools.partial(nn.InstanceNorm2d, affine=False)# 使用无仿射变换的实例标准化
    # 如果标准化类型为'pixel'
    elif norm_type == 'pixel':# 像素标准化是一种将数值数据转换为适合神经网络输入的图像的方法。
    #在图像处理中，标准化是一种改变像素强度值范围的过程。标准化有助于使损失函数更对称/球形。
        norm_layer = PixelNorm# 使用像素标准化
    else:
        # 如果输入的标准化类型不在已知的类型中，抛出异常
        raise NotImplementedError('normalization layer [%s] is not found' % norm_type)
    return norm_layer# 返回选择的标准化层

# 定义生成器
def define_G(input_nc, output_nc, ngf, n_downsample_global=2,
             id_enc_norm='pixel', gpu_ids=[], padding_type='reflect',
             style_dim=50, init_type='gaussian',
             conv_weight_norm=False, decoder_norm='pixel', activation='lrelu',
             adaptive_blocks=4, normalize_mlp=False, modulated_conv=False):

    id_enc_norm = get_norm_layer(norm_type=id_enc_norm) # 获取标准化层

    # 创建生成器网络
    netG = Generator(
        input_nc,  # 输入通道数
        output_nc,  # 输出通道数
        ngf,  # 生成器特征图的数量
        n_downsampling=n_downsample_global,  # 全局下采样的次数
        id_enc_norm=id_enc_norm,  # 标识编码器的标准化类型
        padding_type=padding_type,  # 填充类型
        style_dim=style_dim,  # 风格维度
        conv_weight_norm=conv_weight_norm,  # 卷积权重标准化
        decoder_norm=decoder_norm,  # 解码器的标准化类型
        actvn=activation,  # 激活函数类型
        adaptive_blocks=adaptive_blocks,  # 自适应块的数量
        normalize_mlp=normalize_mlp,  # 是否对多层感知机进行标准化
        modulated_conv=modulated_conv  # 是否使用调制卷积
    )

    print(netG)# 打印生成器网络的结构
    if len(gpu_ids) > 0:# 如果有可用的GPU，将生成器网络移动到GPU
        assert(torch.cuda.is_available())
        netG.cuda(gpu_ids[0])

    netG.apply(weights_init(init_type))# 应用权重初始化

    return netG# 返回生成器网络

# 定义判别器
# 定义判别器网络，目标是从输入的图像中区分出真实的和生成的图像。
def define_D(input_nc, ndf, n_layers=6, numClasses=2, gpu_ids=[],
             init_type='gaussian'):

    # 创建一个StyleGAN判别器网络实例
    netD = StyleGANDiscriminator(
        input_nc,  # 输入通道数
        ndf=ndf,  # 判别器特征图的数量
        n_layers=n_layers,  # 判别器的层数
        numClasses=numClasses  # 类别数
    )

    # 打印判别器网络的结构
    print(netD)

    # 如果有可用的GPU，将判别器网络移动到GPU
    if len(gpu_ids) > 0:
        assert(torch.cuda.is_available())
        netD.cuda(gpu_ids[0])

    # 应用高斯权重初始化
    netD.apply(weights_init('gaussian'))

    # 返回判别器网络
    return netD

# 打印网络结构和参数数量
def print_network(net):
    if isinstance(net, list):
        net = net[0]
    num_params = 0
    for param in net.parameters():
        num_params += param.numel()
    print(net)
    print('Total number of parameters: %d' % num_params)


### 定义了一些用于创建和初始化生成器（G）的函数，以及一些用于计算损失的类。
##############################################################################
# Data parallel wrapper
##############################################################################
# 定义一个自定义的数据并行类，继承自 PyTorch 的 DataParallel 类
class _CustomDataParallel(nn.DataParallel):
    def __init__(self, model):
        super(_CustomDataParallel, self).__init__(model)  # 调用父类的初始化方法

    def __getattr__(self, name):
        try:
            return super(_CustomDataParallel, self).__getattr__(name)  # 尝试获取属性
        except AttributeError:
            print(name)  # 打印属性名
            return getattr(self.module, name)  # 如果父类没有该属性，尝试从模块中获取


##############################################################################
# Losses
##############################################################################
# 定义特征一致性类，继承自 PyTorch 的 Module 类
class FeatureConsistency(nn.Module):
    def __init__(self):
        super(FeatureConsistency, self).__init__()  # 调用父类的初始化方法

    def __call__(self,input,target):
        return torch.mean(torch.abs(input - target))  # 计算输入和目标之间的绝对差的均值


# 定义 R1 正则化类，继承自 PyTorch 的 Module 类
class R1_reg(nn.Module):
    def __init__(self, lambda_r1=10.0):
        super(R1_reg, self).__init__()  # 调用父类的初始化方法
        self.lambda_r1 = lambda_r1  # 设置 R1 正则化的系数

    def __call__(self, d_out, d_in):
        """Compute gradient penalty: (L2_norm(dy/dx))**2."""
        b = d_in.shape[0]  # 获取批次大小
        dydx = torch.autograd.grad(outputs=d_out.mean(),
                                   inputs=d_in,
                                   retain_graph=True,
                                   create_graph=True,
                                   only_inputs=True)[0]  # 计算输出关于输入的梯度
        dydx_sq = dydx.pow(2)  # 计算梯度的平方
        assert (dydx_sq.size() == d_in.size())  # 确保梯度的平方和输入的尺寸相同
        r1_reg = dydx_sq.sum() / b  # 计算 R1 正则化

        return r1_reg * self.lambda_r1  # 返回 R1 正则化乘以系数


# 定义选择性类别非饱和 GAN 损失类，继承自 PyTorch 的 Module 类
class SelectiveClassesNonSatGANLoss(nn.Module):
    def __init__(self):
        super(SelectiveClassesNonSatGANLoss, self).__init__()  # 调用父类的初始化方法
        self.sofplus = nn.Softplus()  # 创建 Softplus 激活函数

    def __call__(self, input, target_classes, target_is_real, is_gen=False):
        bSize = input.shape[0]  # 获取批次大小
        b_ind = torch.arange(bSize).long()  # 创建一个从 0 到批次大小的整数序列
        relevant_inputs = input[b_ind, target_classes, :, :]  # 获取相关的输入
        if target_is_real:  # 如果目标是真实的
            loss = self.sofplus(-relevant_inputs).mean()  # 计算损失
        else:  # 如果目标是假的
            loss = self.sofplus(relevant_inputs).mean()  # 计算损失

        return loss  # 返回损失


##############################################################################
# Generator
##############################################################################
# 定义等价学习率类
class EqualLR:
    def __init__(self, name):
        self.name = name  # 设置名称

    def compute_weight(self, module):
        weight = getattr(module, self.name + '_orig')  # 获取原始权重
        fan_in = weight.data.size(1) * weight.data[0][0].numel()  # 计算输入的扇入

        return weight * sqrt(2 / fan_in)  # 返回权重乘以 sqrt(2 / fan_in)

    # @staticmethod是一个内置的装饰器，用于定义类的静态方法。静态方法是绑定到类而非类的实例的方法。这意味着，静态方法可以在不实例化类的情况下被调用。
    @staticmethod # @staticmethod装饰器被用于apply方法。这意味着apply方法可以通过类名直接调用，如EqualLR.apply()，而无需创建EqualLR的实例。
    def apply(module, name):
        fn = EqualLR(name)  # 创建 EqualLR 对象

        weight = getattr(module, name)  # 获取权重
        del module._parameters[name]  # 删除权重参数
        module.register_parameter(name + '_orig', nn.Parameter(weight.data))  # 注册原始权重参数
        module.register_forward_pre_hook(fn)  # 注册前向预钩子

        return fn  # 返回 EqualLR 对象

    def __call__(self, module, input):
        weight = self.compute_weight(module)  # 计算权重
        setattr(module, self.name, weight)  # 设置权重


# 定义等价学习率函数
def equal_lr(module, name='weight'):
    EqualLR.apply(module, name)  # 应用 EqualLR

    return module  # 返回模块

class PixelNorm(nn.Module): # PixelNorm 和 ModulatedConv2d都是 PyTorch 的 nn.Module 的子类，用于构建神经网络的组件
    # PixelNorm 类实现了像素级别的归一化，这是一种常见的图像处理操作，可以使得图像数据在数值上更稳定，有利于神经网络的训练。
    def __init__(self, num_channels=None):
        super().__init__()
        # num_channels is only used to match function signature with other normalization layers只用于与其他标准化层的函数签名匹配，实际上并未使用
        # it has no actual use

    def forward(self, input):
        # 对输入进行像素级别的归一化，这里使用了平均平方根作为归一化的基准
        return input / torch.sqrt(torch.mean(input ** 2, dim=1, keepdim=True) + 1e-5)

class ModulatedConv2d(nn.Module):
    # ModulatedConv2d 类实现了一个被调制的卷积操作，这是一种特殊的卷积操作，它可以根据输入的潜在变量（latent variable）动态地调整卷积核的权重。
    # 这种操作在生成模型中常常被用到，例如 StyleGAN 就使用了被调制的卷积。
    def __init__(self, fin, fout, kernel_size, padding_type='reflect', upsample=False, downsample=False, latent_dim=256, normalize_mlp=False):
        super(ModulatedConv2d, self).__init__()
        self.in_channels = fin  # 输入通道数
        self.out_channels = fout  # 输出通道数
        self.kernel_size = kernel_size  # 卷积核大小
        self.upsample = upsample  # 是否进行上采样
        self.downsample = downsample  # 是否进行下采样
        padding_size = kernel_size // 2  # 计算 padding 大小（填充大小？）
        if kernel_size == 1:
            self.demudulate = False  # 如果卷积核大小为1，则不进行解调
        else:
            self.demudulate = True  # 如果卷积核大小不为1，则进行解调

        self.weight = nn.Parameter(torch.Tensor(fout, fin, kernel_size, kernel_size))  # 卷积权重
        self.bias = nn.Parameter(torch.Tensor(1, fout, 1, 1))  # 初始化偏置，卷积偏置
        self.conv = F.conv2d  # 使用 PyTorch 的卷积函数，卷积操作

        # 根据是否需要归一化，选择不同的多层感知机（MLP）结构
        if normalize_mlp:
            self.mlp_class_std = nn.Sequential(EqualLinear(latent_dim, fin), PixelNorm())  # 如果需要对 MLP 进行归一化，则在 MLP 后添加 PixelNorm 层
        else:
            self.mlp_class_std = EqualLinear(latent_dim, fin)  # 否则，只使用 MLP

        self.blur = Blur(fout)  # 初始化模糊层

        # 根据 padding 类型，选择不同的 padding 层
        if padding_type == 'reflect':
            self.padding = nn.ReflectionPad2d(padding_size)  # 如果填充类型为 'reflect'，则使用反射填充
        else:
            self.padding = nn.ZeroPad2d(padding_size)  # 否则，使用零填充

        if self.upsample:
            self.upsampler = nn.Upsample(scale_factor=2, mode='nearest')  # 如果需要进行上采样，则定义上采样器

        if self.downsample:
            self.downsampler = nn.AvgPool2d(2)  # 如果需要进行下采样，则定义下采样器

        self.weight.data.normal_()  # 初始化权重
        self.bias.data.zero_()  # 初始化偏置

    def forward(self, input, latent): # 定义前向传播过程
        # forward 方法定义了模块的前向传播过程。在这个过程中，首先会根据输入的潜在变量计算出一个尺度因子，然后用这个尺度因子对卷积核的权重进行调制。
        # 然后，根据是否需要进行上采样和下采样，对输入进行相应的处理。最后，进行卷积操作，并加上偏置，得到输出。
        # 如果需要进行上采样或下采样，还会对输出进行相应的处理。这个过程中涉及到的所有操作都是为了使得模型能够更好地学习和生成图片。
        fan_in = self.weight.data.size(1) * self.weight.data[0][0].numel()  # 计算权重的 fan-in，用于权重的标准化。计算输入的扇入（fan-in）
        weight = self.weight * sqrt(2 / fan_in)  # 对权重进行标准化
        weight = weight.view(1, self.out_channels, self.in_channels, self.kernel_size, self.kernel_size)  # 调整权重的形状以便于计算

        s = 1 + self.mlp_class_std(latent).view(-1, 1, self.in_channels, 1, 1)  # 通过 MLP 得到缩放因子 s，通过 MLP 计算出的尺度因子
        weight = s * weight  # 对权重进行调制缩放
        if self.demudulate:  # 如果需要解调，计算解调因子 d，并对权重进行解调
            d = torch.rsqrt((weight ** 2).sum(4).sum(3).sum(2) + 1e-5).view(-1, self.out_channels, 1, 1, 1)  # 计算解调因子
            weight = (d * weight).view(-1, self.in_channels, self.kernel_size, self.kernel_size)  # 进行解调
        else:  # 否则，直接调整权重的形状
            weight = weight.view(-1, self.in_channels, self.kernel_size, self.kernel_size)  # 如果不需要解调，则直接调整权重的形状

        if self.upsample:
            input = self.upsampler(input)  # 如果需要进行上采样，则对输入进行上采样

        if self.downsample:
            input = self.blur(input)  # 如果需要进行下采样，则对输入进行模糊处理

        b,_,h,w = input.shape  # 获取输入的形状
        input = input.view(1,-1,h,w)  # 调整输入的形状以便于计算
        input = self.padding(input)  # 对输入进行padding填充
        out = self.conv(input, weight, groups=b).view(b, self.out_channels, h, w) + self.bias  # 进行卷积操作，并加上偏置

        if self.downsample:
            out = self.downsampler(out)  # 如果需要进行下采样，则对输出进行下采样

        if self.upsample:
            out = self.blur(out)  # 如果需要进行上采样，则对输出进行模糊处理

        return out  # 返回输出

# 定义了五个类，EqualConv2d、EqualLinear、BlurFunctionBackward、BlurFunction 和 Blur，它们都是 PyTorch 的 nn.Module 或 Function 的子类，用于构建神经网络的组件。
# 等价卷积层、等价线性层和模糊层
# 等价卷积和等价线性变换是一种特殊的卷积和线性变换，它们可以根据输入的特性动态地调整学习率，以保证每个特征的学习速度相同。
# 模糊操作则是一种图像处理技术，它可以帮助模型生成更平滑和自然的输出。在这个特定的应用中，这些操作被用来生成不同年龄的人脸图片
# 定义等价卷积层类，继承自 PyTorch 的 Module 类，用于进行等价卷积操作
class EqualConv2d(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__() # 调用父类的初始化方法
        # 创建一个卷积层，并对其权重和偏置进行初始化
        conv = nn.Conv2d(*args, **kwargs)  # 创建卷积层
        conv.weight.data.normal_()  # 将权重初始化为正态分布
        conv.bias.data.zero_()  # 将偏置初始化为零
        # 使用等价学习率的方法对卷积层进行封装
        self.conv = equal_lr(conv)  # 应用等价学习率

    def forward(self, input):
        # 前向传播过程就是进行卷积操作
        return self.conv(input)  # 前向传播


# 定义等价线性层类，继承自 PyTorch 的 Module 类，用于进行等价线性变换操作
class EqualLinear(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()  # 调用父类的初始化方法

        linear = nn.Linear(in_dim, out_dim)  # 创建线性层
        linear.weight.data.normal_()  # 将权重初始化为正态分布
        linear.bias.data.zero_()  # 将偏置初始化为零

        self.linear = equal_lr(linear)  # 应用等价学习率

    def forward(self, input):
        return self.linear(input)  # 前向传播

# 定义反向模糊函数类，继承自 PyTorch 的 Function 类，用于实现模糊操作的反向传播
class BlurFunctionBackward(Function):
    @staticmethod
    def forward(ctx, grad_output, kernel, kernel_flip):
        ctx.save_for_backward(kernel, kernel_flip)  # 保存核和翻转的核

        grad_input = F.conv2d(
            grad_output, kernel_flip, padding=1, groups=grad_output.shape[1]
        )  # 计算卷积

        return grad_input  # 返回梯度输入

    @staticmethod
    def backward(ctx, gradgrad_output):
        kernel, kernel_flip = ctx.saved_tensors  # 获取保存的核和翻转的核

        grad_input = F.conv2d(
            gradgrad_output, kernel, padding=1, groups=gradgrad_output.shape[1]
        )  # 计算卷积

        return grad_input, None, None  # 返回梯度输入和两个 None

# 定义模糊函数类，继承自 PyTorch 的 Function 类，用于实现模糊操作的前向传播和反向传播
class BlurFunction(Function):
    @staticmethod
    def forward(ctx, input, kernel, kernel_flip):
        ctx.save_for_backward(kernel, kernel_flip)  # 保存核和翻转的核

        output = F.conv2d(input, kernel, padding=1, groups=input.shape[1])  # 计算卷积

        return output  # 返回输出

    @staticmethod
    def backward(ctx, grad_output):
        kernel, kernel_flip = ctx.saved_tensors  # 获取保存的核和翻转的核

        grad_input = BlurFunctionBackward.apply(grad_output, kernel, kernel_flip)  # 应用反向模糊函数

        return grad_input, None, None  # 返回梯度输入

blur = BlurFunction.apply  # 创建模糊函数对象

# 定义模糊类，继承自 PyTorch 的 Module 类，用于进行模糊操作
class Blur(nn.Module):
    def __init__(self, channel):
        super().__init__()  # 调用父类的初始化方法

        weight = torch.tensor([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=torch.float32)  # 创建权重张量
        weight = weight.view(1, 1, 3, 3)  # 改变权重张量的形状
        weight = weight / weight.sum()  # 将权重张量除以其和
        weight_flip = torch.flip(weight, [2, 3])  # 翻转权重张量，创建翻转的模糊核

        self.register_buffer('weight', weight.repeat(channel, 1, 1, 1))  # 注册权重缓冲
        self.register_buffer('weight_flip', weight_flip.repeat(channel, 1, 1, 1))  # 注册翻转的权重缓冲

    def forward(self, input):  # 前向传播
        return blur(input, self.weight, self.weight_flip)  # 返回模糊操作的结果

#实现多层感知机（MLP）和风格化卷积块（Styled Convolution Block）。多层感知机是一种常见的神经网络结构，它由多个全连接层组成。
# MLP 是一个 PyTorch 模块，用于实现多层感知机（MLP），英文全称是Multilayer Perceptron。
# 它是一种前向结构的人工神经网络，映射一组输入向量到一组输出向量。MLP可以被看作是一个有向图，由多个的节点层所组成，每一层都全连接到下一层。
# 除了输入节点，每个节点都是一个带有非线性激活函数的神经元（或称处理单元）。一种被称为反向传播算法的监督学习方法常被用来训练MLP。

class MLP(nn.Module):
    def __init__(self, input_dim, out_dim, fc_dim, n_fc,
                 weight_norm=False, activation='relu', normalize_mlp=False):#, pixel_norm=False):
        super(MLP, self).__init__()
        if weight_norm:
            linear = EqualLinear  # 如果启用了权重归一化，则使用等价线性变换
        else:
            linear = nn.Linear  # 否则，使用普通的线性变换

        if activation == 'lrelu':
            actvn = nn.LeakyReLU(0.2,True)  # 如果激活函数为 'lrelu'，则使用 LeakyReLU 激活函数
        elif activation == 'blrelu':
            actvn = BidirectionalLeakyReLU()  # 如果激活函数为 'blrelu'，则使用 BidirectionalLeakyReLU 激活函数
        else:
            actvn = nn.ReLU(True)  # 否则，使用 ReLU 激活函数

        self.input_dim = input_dim  # 输入维度
        self.model = []  # 初始化模型列表

        # normalize input 对输入进行归一化
        if normalize_mlp:
            self.model += [PixelNorm()]

        # set the first layer 设置第一层
        self.model += [linear(input_dim, fc_dim),
                       actvn]
        if normalize_mlp:
            self.model += [PixelNorm()]

        # set the inner layers 设置内部层
        for i in range(n_fc - 2):
            self.model += [linear(fc_dim, fc_dim),
                           actvn]
            if normalize_mlp:
                self.model += [PixelNorm()]

        # set the last layer 设置最后一层
        self.model += [linear(fc_dim, out_dim)] # 没有输出激活

        # normalize output 对输出进行归一化
        if normalize_mlp:
            self.model += [PixelNorm()]

        self.model = nn.Sequential(*self.model)  # 将模型列表转换为 PyTorch 的 Sequential 模块

    def forward(self, input):
        out = self.model(input)  # 计算前向传播的输出
        return out  # 返回输出

# 风格化卷积块则是一种特殊的卷积块，它可以根据输入的潜在变量（latent variable）动态地调整卷积核的权重，以实现风格化的效果。在这个特定的应用中，这些操作被用来生成不同年龄的人脸图片。
# StyledConvBlock 是一个 PyTorch 模块，用于实现风格化卷积块
class StyledConvBlock(nn.Module):
    def __init__(self, fin, fout, latent_dim=256, padding='reflect', upsample=False, downsample=False,
                 actvn='lrelu', use_pixel_norm=False, normalize_affine_output=False, modulated_conv=False):
        super(StyledConvBlock, self).__init__()
        if not modulated_conv:
            if padding == 'reflect':
                padding_layer = nn.ReflectionPad2d  # 如果 padding 类型为 'reflect'，则使用反射 padding
            else:
                padding_layer = nn.ZeroPad2d  # 否则，使用零 padding

        if modulated_conv:
            conv2d = ModulatedConv2d  # 如果启用了调制卷积，则使用调制卷积2d
        else:
            conv2d = EqualConv2d  # 否则，使用等价卷积2d

        if modulated_conv:
            self.actvn_gain = sqrt(2)  # 如果启用了调制卷积，则设置激活函数的增益为 sqrt(2)
        else:
            self.actvn_gain = 1.0  # 否则，设置激活函数的增益为 1.0

        self.use_pixel_norm = use_pixel_norm  # 是否使用像素归一化
        self.upsample = upsample  # 是否进行上采样
        self.downsample = downsample  # 是否进行下采样
        self.modulated_conv = modulated_conv  # 是否进行调制卷积

        if actvn == 'relu':
            activation = nn.ReLU(True)  # 如果激活函数为 'relu'，则使用 ReLU 激活函数
        else:
            activation = nn.LeakyReLU(0.2,True)  # 否则，使用 LeakyReLU 激活函数

        if self.downsample:
            self.downsampler = nn.AvgPool2d(2)  # 如果需要下采样，初始化下采样层

        if self.modulated_conv:
            self.conv0 = conv2d(fin, fout, kernel_size=3, padding_type=padding, upsample=upsample,
                                latent_dim=latent_dim, normalize_mlp=normalize_affine_output)  # 初始化第一个调制卷积层
        else:
            conv0 = conv2d(fin, fout, kernel_size=3)  # 初始化第一个等价卷积层
            if self.upsample:
                seq0 = [self.upsampler, padding_layer(1), conv0, Blur(fout)]  # 如果需要上采样，设置卷积序列
            else:
                seq0 = [padding_layer(1), conv0]  # 否则，设置卷积序列
            self.conv0 = nn.Sequential(*seq0)  # 将卷积序列转换为 PyTorch 的 Sequential 模块

        if use_pixel_norm:
            self.pxl_norm0 = PixelNorm()  # 如果使用像素归一化，初始化像素归一化层

        self.actvn0 = activation  # 设置激活函数

        if self.modulated_conv:
            self.conv1 = conv2d(fout, fout, kernel_size=3, padding_type=padding, downsample=downsample,
                                latent_dim=latent_dim, normalize_mlp=normalize_affine_output)  # 初始化第二个调制卷积层
        else:
            conv1 = conv2d(fout, fout, kernel_size=3)  # 初始化第二个等价卷积层
            if self.downsample:
                seq1 = [Blur(fout), padding_layer(1), conv1, self.downsampler]  # 如果需要下采样，设置卷积序列
            else:
                seq1 = [padding_layer(1), conv1]  # 否则，设置卷积序列
            self.conv1 = nn.Sequential(*seq1)  # 将卷积序列转换为 PyTorch 的 Sequential 模块

        if use_pixel_norm:
            self.pxl_norm1 = PixelNorm()  # 如果使用像素归一化，初始化像素归一化层

        self.actvn1 = activation  # 设置激活函数

# 实现风格化卷积块的前向传播过程。输入首先通过两个卷积层进行处理，然后通过激活函数和像素归一化进行后处理。如果启用了调制卷积，那么潜在变量会被传入卷积层，以动态地调整卷积核的权重。
# 这种操作可以帮助模型生成更丰富和多样化的输出，从而实现不同年龄的人脸图片的生成。
    def forward(self, input, latent=None):
        # 如果启用了调制卷积，则将潜在变量传入第一个卷积层
        if self.modulated_conv:
            out = self.conv0(input,latent)
        # 否则，只传入输入
        else:
            out = self.conv0(input)

        # 对输出进行激活函数处理，并乘以激活函数的增益
        out = self.actvn0(out) * self.actvn_gain
        # 如果使用像素归一化，则对输出进行像素归一化
        if self.use_pixel_norm:
            out = self.pxl_norm0(out)

        # 如果启用了调制卷积，则将潜在变量传入第二个卷积层
        if self.modulated_conv:
            out = self.conv1(out,latent)
        else:
            # 否则，只传入输入
            out = self.conv1(out)

        # 对输出进行激活函数处理，并乘以激活函数的增益
        out = self.actvn1(out) * self.actvn_gain
        # 如果使用像素归一化，则对输出进行像素归一化
        if self.use_pixel_norm:
            out = self.pxl_norm1(out)

        return out  # 返回输出

#身份编码器（IdentityEncoder）和年龄编码器（AgeEncoder）。身份编码器用于提取输入图片的身份特征。
# IdentityEncoder 是一个 PyTorch 模块，用于实现身份编码器
class IdentityEncoder(nn.Module):
    def __init__(self, input_nc, ngf=64, n_downsampling=3, n_blocks=7,
                 norm_layer=PixelNorm, padding_type='reflect',
                 conv_weight_norm=False, actvn='relu'):
        assert(n_blocks >= 0)  # 确保卷积块的数量大于等于0
        super(IdentityEncoder, self).__init__()

        if padding_type == 'reflect':
            padding_layer = nn.ReflectionPad2d  # 如果 padding 类型为 'reflect'，则使用反射 padding
        else:
            padding_layer = nn.ZeroPad2d  # 否则，使用零 padding

        if conv_weight_norm:
            conv2d = EqualConv2d  # 如果启用了权重归一化，则使用等价卷积
        else:
            conv2d = nn.Conv2d  # 否则，使用普通的卷积

        if actvn == 'lrelu':
            activation = nn.LeakyReLU(0.2, True)  # 如果激活函数为 'lrelu'，则使用 LeakyReLU 激活函数
        else:
            activation = nn.ReLU(True)  # 否则，使用 ReLU 激活函数

        encoder = [padding_layer(3), conv2d(input_nc, ngf, kernel_size=7, padding=0), norm_layer(ngf), activation]
        # 初始化编码器，包括一个 padding 层，一个卷积层，一个归一化层和一个激活函数层

        ### downsample 下采样
        for i in range(n_downsampling):
            mult = 2**i
            encoder += [padding_layer(1),
                        conv2d(ngf * mult, ngf * mult * 2, kernel_size=3, stride=2, padding=0),
                        norm_layer(ngf * mult * 2), activation]
            # 对每个下采样层，添加一个 padding 层，一个卷积层，一个归一化层和一个激活函数层

        ### resnet blocks ResNet 块
        mult = 2**n_downsampling
        for i in range(n_blocks):
            encoder += [ResnetBlock(ngf * mult, padding_type=padding_type, activation=activation,
                                    norm_layer=norm_layer, conv_weight_norm=conv_weight_norm)]
            # 对每个 ResNet 块，添加一个 ResNet 块

        self.encoder = nn.Sequential(*encoder)  # 将编码器列表转换为 PyTorch 的 Sequential 模块

    def forward(self, input):
        return self.encoder(input)  # 返回编码器的输出

# AgeEncoder 是一个 PyTorch 模块，用于实现年龄编码器，年龄编码器则用于提取输入图片的年龄特征。
class AgeEncoder(nn.Module):
    def __init__(self, input_nc, ngf=64, n_downsampling=4, style_dim=50, padding_type='reflect',
                 conv_weight_norm=False, actvn='lrelu'):
        super(AgeEncoder, self).__init__()

        if padding_type == 'reflect':
            padding_layer = nn.ReflectionPad2d  # 如果 padding 类型为 'reflect'，则使用反射 padding
        else:
            padding_layer = nn.ZeroPad2d  # 否则，使用零 padding

        if conv_weight_norm:
            conv2d = EqualConv2d  # 如果启用了权重归一化，则使用等价卷积
        else:
            conv2d = nn.Conv2d  # 否则，使用普通的卷积

        if actvn == 'lrelu':
            activation = nn.LeakyReLU(0.2, True)  # 如果激活函数为 'lrelu'，则使用 LeakyReLU 激活函数
        else:
            activation = nn.ReLU(True)  # 否则，使用 ReLU 激活函数

        encoder = [padding_layer(3), conv2d(input_nc, ngf, kernel_size=7, padding=0), activation]
        # 初始化编码器，包括一个 padding 层，一个卷积层和一个激活函数层

        ### downsample 下采样
        for i in range(n_downsampling):
            mult = 2**i
            encoder += [padding_layer(1),
                        conv2d(ngf * mult, ngf * mult * 2, kernel_size=3, stride=2, padding=0),
                        activation]
            # 对每个下采样层，添加一个 padding 层，一个卷积层和一个激活函数层

        encoder += [conv2d(ngf * mult * 2, style_dim, kernel_size=1, stride=1, padding=0)]
        # 添加一个卷积层，用于将输出的通道数变为风格维度

        self.encoder = nn.Sequential(*encoder)  # 将编码器列表转换为 PyTorch 的 Sequential 模块

    def forward(self, input):
        features = self.encoder(input)  # 计算编码器的输出
        latent = features.mean(dim=3).mean(dim=2)  # 对输出进行平均池化，得到潜在变量
        return latent  # 返回潜在变量

# StyledDecoder 是一个 PyTorch 模块，用于实现风格化解码器
class StyledDecoder(nn.Module):
    def __init__(self, output_nc, ngf=64, style_dim=50, latent_dim=256, n_downsampling=2,
                 padding_type='reflect', actvn='lrelu', use_tanh=True, use_pixel_norm=False,
                 normalize_mlp=False, modulated_conv=False):
        super(StyledDecoder, self).__init__()

        if padding_type == 'reflect':
            padding_layer = nn.ReflectionPad2d  # 如果 padding 类型为 'reflect'，则使用反射 padding
        else:
            padding_layer = nn.ZeroPad2d  # 否则，使用零 padding

        mult = 2**n_downsampling  # 计算下采样的倍数
        last_upconv_out_layers = ngf * mult // 4  # 计算最后一个上采样卷积层的输出通道数

        # 初始化四个风格化卷积块
# 初始化一个 StyledConvBlock 对象
        self.StyledConvBlock_0 = StyledConvBlock(
            ngf * mult,  # 输入通道数，通常是生成器特征图的数量乘以一个倍数
            ngf * mult,  # 输出通道数，通常与输入通道数相同
            latent_dim=latent_dim,  # 潜在向量的维度，这是生成器的输入
            padding=padding_type,  # 填充类型，决定了卷积操作后特征图的大小
            actvn=actvn,  # 激活函数，用于在卷积层后增加非线性
            use_pixel_norm=use_pixel_norm,  # 是否使用像素归一化，这可以帮助模型的训练
            normalize_affine_output=normalize_mlp,  # 是否对仿射变换的输出进行归一化
            modulated_conv=modulated_conv  # 是否使用调制卷积，这是 StyleGAN 的一个关键特性
        )

        self.StyledConvBlock_1 = StyledConvBlock(ngf * mult, ngf * mult, latent_dim=latent_dim,
                                                 padding=padding_type, actvn=actvn,
                                                 use_pixel_norm=use_pixel_norm,
                                                 normalize_affine_output=normalize_mlp,
                                                 modulated_conv=modulated_conv)

        self.StyledConvBlock_2 = StyledConvBlock(ngf * mult, ngf * mult, latent_dim=latent_dim,
                                                 padding=padding_type, actvn=actvn,
                                                 use_pixel_norm=use_pixel_norm,
                                                 normalize_affine_output=normalize_mlp,
                                                 modulated_conv=modulated_conv)

        self.StyledConvBlock_3 = StyledConvBlock(ngf * mult, ngf * mult, latent_dim=latent_dim,
                                                 padding=padding_type, actvn=actvn,
                                                 use_pixel_norm=use_pixel_norm,
                                                 normalize_affine_output=normalize_mlp,
                                                 modulated_conv=modulated_conv)

        # 初始化两个上采样的风格化卷积块
        # 初始化一个具有上采样功能的 StyledConvBlock 对象
        self.StyledConvBlock_up0 = StyledConvBlock(
            ngf * mult,  # 输入通道数，通常是生成器特征图的数量乘以一个倍数
            ngf * mult // 2,  # 输出通道数，通常是输入通道数的一半
            latent_dim=latent_dim,  # 潜在向量的维度，这是生成器的输入
            padding=padding_type,  # 填充类型，决定了卷积操作后特征图的大小
            upsample=True,  # 是否进行上采样，这可以增加特征图的尺寸
            actvn=actvn,  # 激活函数，用于在卷积层后增加非线性
            use_pixel_norm=use_pixel_norm,  # 是否使用像素归一化，这可以帮助模型的训练
            normalize_affine_output=normalize_mlp,  # 是否对仿射变换的输出进行归一化
            modulated_conv=modulated_conv  # 是否使用调制卷积，这是 StyleGAN 的一个关键特性
        )
        # // 是 Python 中的整除运算符，它会返回商的整数部分
        self.StyledConvBlock_up1 = StyledConvBlock(ngf * mult // 2, last_upconv_out_layers, latent_dim=latent_dim,
                                                   padding=padding_type, upsample=True, actvn=actvn,
                                                   use_pixel_norm=use_pixel_norm,
                                                   normalize_affine_output=normalize_mlp,
                                                   modulated_conv=modulated_conv)

        # 初始化一个卷积层和一个 Tanh 激活函数，用于生成最终的图像
        self.conv_img = nn.Sequential(EqualConv2d(last_upconv_out_layers, output_nc, 1), nn.Tanh())
        # 初始化一个多层感知机（MLP），用于处理风格向量
        self.mlp = MLP(style_dim, latent_dim, 256, 8, weight_norm=True, activation=actvn, normalize_mlp=normalize_mlp)

    def forward(self, id_features, target_age=None, traverse=False, deploy=False, interp_step=0.5):
        # 如果目标年龄不为空
        if target_age is not None:
            # 如果需要遍历
            if traverse:
                # 创建一个从1到0的等差数列，步长为interp_step，然后将其转换为列向量并移动到GPU上
                alphas = torch.arange(1,0,step=-interp_step).view(-1,1).cuda()
                # 计算等差数列的长度
                interps = len(alphas)
                # 获取目标年龄的类别数量
                orig_class_num = target_age.shape[0]
                # 计算输出类别的数量
                output_classes = interps * (orig_class_num - 1) + 1
                # 使用多层感知机（MLP）处理目标年龄，得到临时的潜在变量
                temp_latent = self.mlp(target_age)
                # 创建一个全零的潜在变量，形状为(output_classes, temp_latent.shape[1])
                latent = temp_latent.new_zeros((output_classes, temp_latent.shape[1]))
            else:
                # 如果不需要遍历，直接使用多层感知机（MLP）处理目标年龄，得到潜在变量
                latent = self.mlp(target_age)
        else:
            # 如果目标年龄为空，潜在变量也为空
            latent = None

        # 如果需要遍历
        if traverse:
            # 将身份特征重复output_classes次
            id_features = id_features.repeat(output_classes,1,1,1)
            # 对每个原始类别
            for i in range(orig_class_num-1):
                # 使用等差数列对临时的潜在变量进行插值，得到潜在变量
                latent[interps*i:interps*(i+1), :] = alphas * temp_latent[i,:] + (1 - alphas) * temp_latent[i+1,:]
            # 设置最后一个潜在变量为临时的潜在变量的最后一个元素
            latent[-1,:] = temp_latent[-1,:]
        elif deploy:
            # 如果处于部署模式，获取目标年龄的类别数量，并将身份特征重复该数量次
            output_classes = target_age.shape[0]
            id_features = id_features.repeat(output_classes,1,1,1)

        # 使用风格化卷积块处理身份特征和潜在变量，得到输出
        out = self.StyledConvBlock_0(id_features, latent)
        out = self.StyledConvBlock_1(out, latent)
        out = self.StyledConvBlock_2(out, latent)
        out = self.StyledConvBlock_3(out, latent)
        out = self.StyledConvBlock_up0(out, latent)
        out = self.StyledConvBlock_up1(out, latent)
        out = self.conv_img(out)

        return out  # 返回输出

# Generator 是一个 PyTorch 模块，用于实现生成器
class Generator(nn.Module):
    def __init__(self, input_nc, output_nc, ngf=64, style_dim=50, n_downsampling=2,
                 n_blocks=4, adaptive_blocks=4, id_enc_norm=PixelNorm,
                 padding_type='reflect', conv_weight_norm=False,
                 decoder_norm='pixel', actvn='lrelu', normalize_mlp=False,
                 modulated_conv=False):
        super(Generator, self).__init__()
        # 初始化身份编码器
        self.id_encoder = IdentityEncoder(input_nc, ngf, n_downsampling, n_blocks, id_enc_norm,
                                          padding_type, conv_weight_norm=conv_weight_norm,
                                          actvn='relu') # replacing relu with leaky relu here causes nans and the entire training to collapse immediately
        # 注意：这里将 relu 替换为 leaky relu 会导致训练立即崩溃
        # 初始化年龄编码器
        self.age_encoder = AgeEncoder(input_nc, ngf=ngf, n_downsampling=4, style_dim=style_dim,
                                      padding_type=padding_type, actvn=actvn,
                                      conv_weight_norm=conv_weight_norm)

        # 判断是否使用像素归一化
        use_pixel_norm = decoder_norm == 'pixel'
        # 初始化风格化解码器
        self.decoder = StyledDecoder(output_nc, ngf=ngf, style_dim=style_dim,
                                     n_downsampling=n_downsampling, actvn=actvn,
                                     use_pixel_norm=use_pixel_norm,
                                     normalize_mlp=normalize_mlp,
                                     modulated_conv=modulated_conv)

    # 定义编码函数
    def encode(self, input):
        if torch.is_tensor(input):
            id_features = self.id_encoder(input)  # 使用身份编码器对输入进行编码，得到身份特征
            age_features = self.age_encoder(input)  # 使用年龄编码器对输入进行编码，得到年龄特征
            return id_features, age_features
        else:
            return None, None

    # 定义解码函数
    def decode(self, id_features, target_age_features, traverse=False, deploy=False, interp_step=0.5):
        # 检查 id_features 是否是一个张量
        if torch.is_tensor(id_features):
            # 如果 id_features 是一个张量，那么就使用解码器将其解码
            # id_features: 身份特征
            # target_age_features: 目标年龄特征
            # traverse: 是否进行遍历，这通常用于生成不同风格的图像
            # deploy: 是否在部署模式下运行，这会影响某些操作的行为
            # interp_step: 插值步长，用于控制遍历的步长
            return self.decoder(id_features, target_age_features, traverse=traverse, deploy=deploy, interp_step=interp_step)
        else:
            # 如果 id_features 不是一个张量，那么就返回 None
            return None

    # 定义前向传播函数
    def forward(self, input, target_age_code, cyc_age_code, source_age_code, disc_pass=False):
        orig_id_features = self.id_encoder(input)  # 使用身份编码器对输入进行编码，得到原始的身份特征
        orig_age_features = self.age_encoder(input)  # 使用年龄编码器对输入进行编码，得到原始的年龄特征
        if disc_pass:
            rec_out = None
        else:
            rec_out = self.decode(orig_id_features, source_age_code)  # 使用解码器对原始的身份特征和源年龄代码进行解码，得到重建的输出

        gen_out = self.decode(orig_id_features, target_age_code)  # 使用解码器对原始的身份特征和目标年龄代码进行解码，得到生成的输出
        if disc_pass:
            fake_id_features = None
            fake_age_features = None
            cyc_out = None
        else:
            fake_id_features = self.id_encoder(gen_out)  # 使用身份编码器对生成的输出进行编码，得到伪造的身份特征
            fake_age_features = self.age_encoder(gen_out)  # 使用年龄编码器对生成的输出进行编码，得到伪造的年龄特征
            cyc_out = self.decode(fake_id_features, cyc_age_code)  # 使用解码器对伪造的身份特征和循环年龄代码进行解码，得到循环的输出
        return rec_out, gen_out, cyc_out, orig_id_features, orig_age_features, fake_id_features, fake_age_features

    # 定义推理函数
    def infer(self, input, target_age_features, traverse=False, deploy=False, interp_step=0.5):
        id_features = self.id_encoder(input)  # 使用身份编码器对输入进行编码，得到身份特征
        out = self.decode(id_features, target_age_features, traverse=traverse, deploy=deploy, interp_step=interp_step)  # 使用解码器对身份特征和目标年龄特征进行解码，得到输出
        return out  # 返回输出


# ResnetBlock 是一个 PyTorch 模块，用于实现 ResNet 块
# 定义一个名为 ResnetBlock 的类，它继承自 nn.Module
class ResnetBlock(nn.Module):
    # 初始化方法
    def __init__(self, dim, padding_type, norm_layer, activation=nn.ReLU(True),
                 conv_weight_norm=False, use_pixel_norm=False):
        # 调用父类的初始化方法
        super(ResnetBlock, self).__init__()
        # 构建卷积块
        # dim: 输入和输出的维度
        # padding_type: 填充类型
        # norm_layer: 归一化层
        # activation: 激活函数，默认为 ReLU
        # conv_weight_norm: 是否使用卷积权重归一化
        # use_pixel_norm: 是否使用像素归一化
        self.conv_block = self.build_conv_block(dim, padding_type, norm_layer, activation,
                                                conv_weight_norm, use_pixel_norm)

    # 定义一个方法用于构建卷积块
    def build_conv_block(self, dim, padding_type, norm_layer, activation, conv_weight_norm, use_pixel_norm):
        # 初始化一个空列表用于存储卷积块的组件
        conv_block = []
        p = 0
        # 根据 padding 类型选择 padding 层
        # 'reflect': 反射填充
        # 'replicate': 复制填充
        # 'zero': 零填充
        if padding_type == 'reflect':
            conv_block += [nn.ReflectionPad2d(1)]
        elif padding_type == 'replicate':
            conv_block += [nn.ReplicationPad2d(1)]
        elif padding_type == 'zero':
            p = 1
        else:
            # 如果 padding 类型不是上述三种之一，则抛出一个错误
            raise NotImplementedError('padding [%s] is not implemented' % padding_type)

        # 根据是否使用权重归一化选择卷积层
        if conv_weight_norm:
            conv2d = EqualConv2d
        else:
            conv2d = nn.Conv2d

        self.use_pixel_norm = use_pixel_norm
        # 如果使用像素归一化，则初始化像素归一化层
        if self.use_pixel_norm:
            self.pixel_norm = PixelNorm()

        # 添加卷积层、归一化层和激活函数层
        conv_block += [conv2d(dim, dim, kernel_size=3, padding=p),
                       norm_layer(dim),
                       activation]

        p = 0
        # 根据 padding 类型选择 padding 层
        if padding_type == 'reflect':
            conv_block += [nn.ReflectionPad2d(1)]
        elif padding_type == 'replicate':
            conv_block += [nn.ReplicationPad2d(1)]
        elif padding_type == 'zero':
            p = 1
        else:
            raise NotImplementedError('padding [%s] is not implemented' % padding_type)
        # 添加卷积层和归一化层
        conv_block += [conv2d(dim, dim, kernel_size=3, padding=p),
                       norm_layer(dim)]

        return nn.Sequential(*conv_block)  # 将卷积块列表转换为 PyTorch 的 Sequential 模块

    def forward(self, x):
        out = x + self.conv_block(x)  # 计算前向传播的输出
        return out  # 返回输出

##############################################################################
# Discriminator
##############################################################################
# StyleGANDiscriminator 是一个 PyTorch 模块，用于实现 StyleGAN 的判别器
class StyleGANDiscriminator(nn.Module):
    def __init__(self, input_nc, ndf=64, n_layers=6, numClasses=2, padding_type='reflect'):
        super(StyleGANDiscriminator, self).__init__()
        self.n_layers = n_layers  # 判别器的层数
        # 根据 padding 类型选择 padding 层
        if padding_type == 'reflect':
            padding_layer = nn.ReflectionPad2d
        else:
            padding_layer = nn.ZeroPad2d

        activation = nn.LeakyReLU(0.2,True)  # 使用 LeakyReLU 作为激活函数

        sequence = [padding_layer(0), EqualConv2d(input_nc, ndf, kernel_size=1), activation]
        # 初始化序列，包括一个 padding 层，一个卷积层和一个激活函数层

        nf = ndf
        for n in range(n_layers):
            nf_prev = nf
            nf = min(nf * 2, 512)
            sequence += [StyledConvBlock(nf_prev, nf, downsample=True, actvn=activation)]
            # 对每一层，添加一个风格化卷积块

        self.model = nn.Sequential(*sequence)  # 将序列转换为 PyTorch 的 Sequential 模块

        output_nc = numClasses
        self.gan_head = nn.Sequential(padding_layer(1), EqualConv2d(nf+1, nf, kernel_size=3), activation,
                                      EqualConv2d(nf, output_nc, kernel_size=4), activation)
        # 初始化 GAN 的头部，包括一个 padding 层，两个卷积层和两个激活函数层

    def minibatch_stdev(self, input):
        out_std = torch.sqrt(input.var(0, unbiased=False) + 1e-8)  # 计算输入的标准差
        mean_std = out_std.mean()  # 计算标准差的均值
        mean_std = mean_std.expand(input.size(0), 1, input.size(2), input.size(3))  # 将均值扩展到输入的形状
        out = torch.cat((input, mean_std), 1)  # 将输入和均值拼接在一起
        return out  # 返回输出

    def forward(self, input):
        features = self.model(input)  # 使用模型对输入进行处理，得到特征
        gan_out = self.gan_head(self.minibatch_stdev(features))  # 使用 GAN 的头部对特征进行处理，得到 GAN 的输出
        return gan_out  # 返回 GAN 的输出
