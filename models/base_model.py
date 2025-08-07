### Copyright (C) 2020 Roy Or-El. All rights reserved.
### Licensed under the CC BY-NC-SA 4.0 license (https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode).
import os
import torch
import torch.nn as nn
import sys

# 定义 BaseModel 类，继承自 PyTorch 的 Module 类
class BaseModel(torch.nn.Module):
    # 返回模型的名称
    def name(self):
        return 'BaseModel'

    # 初始化模型
    def initialize(self, opt):
        self.opt = opt  # 选项参数
        self.gpu_ids = opt.gpu_ids  # GPU ID
        self.isTrain = opt.isTrain  # 是否为训练模式
        self.Tensor = torch.cuda.FloatTensor if torch.cuda.is_available() else torch.Tensor  # 使用 CUDA 张量如果 CUDA 可用，否则使用普通张量
        self.save_dir = os.path.join(opt.checkpoints_dir, opt.name)  # 模型保存路径

    # 设置输入
    def set_input(self, input):
        self.input = input

    # 前向传播，待子类实现
    def forward(self):
        pass

    # used in test time, no backprop 测试模式，无反向传播，待子类实现
    def test(self):
        pass

    # 获取图像路径，待子类实现
    def get_image_paths(self):
        pass

    # 优化参数，待子类实现
    def optimize_parameters(self):
        pass

    # 获取当前可视化结果，返回输入
    def get_current_visuals(self):
        return self.input

    # 获取当前错误，待子类实现
    def get_current_errors(self):
        return {}

    # 保存模型，待子类实现
    def save(self, label):
        pass

    # 保存网络，可供子类使用
    def save_network(self, network, network_label, epoch_label, gpu_ids):
        save_filename = '%s_net_%s.pth' % (epoch_label, network_label)  # 保存文件名
        save_path = os.path.join(self.save_dir, save_filename)  # 保存路径
        if isinstance(network,nn.DataParallel):  # 如果网络是 DataParallel
            torch.save(network.module.state_dict(), save_path)  # 保存网络的状态字典
        else:
            torch.save(network.state_dict(), save_path)  # 保存网络的状态字典

    # 加载网络，可供子类使用
    def load_network(self, network, network_label, epoch_label, save_dir=''):
        save_filename = '%s_net_%s.pth' % (epoch_label, network_label)  # 保存文件名
        if not save_dir:  # 如果没有指定保存目录
            save_dir = self.save_dir  # 使用默认的保存目录
        save_path = os.path.join(save_dir, save_filename)  # 保存路径
        if not os.path.isfile(save_path):  # 如果文件不存在
            print('%s not exists yet!' % save_path)  # 打印错误信息
            if 'G' in network_label:  # 如果网络标签中包含 'G'
                raise('Generator must exist!')  # 抛出异常
        else:
            # 加载网络
            try:
                if isinstance(network,nn.DataParallel):  # 如果网络是 DataParallel
                    network.module.load_state_dict(torch.load(save_path))  # 加载网络的状态字典
                else:
                    network.load_state_dict(torch.load(save_path))  # 加载网络的状态字典
            except:
                pretrained_dict = torch.load(save_path)  # 加载预训练的状态字典
                if isinstance(network,nn.DataParallel):  # 如果网络是 DataParallel
                    model_dict = network.module.state_dict()  # 获取网络的状态字典
                else:
                    model_dict = network.state_dict()  # 获取网络的状态字典
                try:
                    pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}  # 获取预训练状态字典中存在于网络状态字典的部分
                    network.load_state_dict(pretrained_dict)  # 加载网络的状态字典
                    if self.opt.verbose:  # 如果处于详细模式
                        print('Pretrained network %s has excessive layers; Only loading layers that are used' % network_label)  # 打印信息
                except:
                    print('Pretrained network %s has fewer layers; The following are not initialized:' % network_label)  # 打印信息
                    if sys.version_info >= (3,0):  # 如果 Python 版本大于等于 3.0
                        not_initialized = set()  # 创建一个集合
                    else:
                        from sets import Set  # 导入 Set 类
                        not_initialized = Set()  # 创建一个集合
                    for k, v in pretrained_dict.items():  # 遍历预训练状态字典
                        if v.size() == model_dict[k].size():  # 如果尺寸相同
                            model_dict[k] = v  # 更新网络状态字典

                    for k, v in model_dict.items():  # 遍历网络状态字典
                        if k not in pretrained_dict or v.size() != pretrained_dict[k].size():  # 如果键不存在于预训练状态字典，或者尺寸不同
                            not_initialized.add(k.split('.')[0])  # 添加到未初始化的集合
                    if self.opt.verbose:  # 如果处于详细模式
                        print(sorted(not_initialized))  # 打印未初始化的集合
                    network.load_state_dict(model_dict)  # 加载网络的状态字典

    # 更新学习率，待子类实现
    def update_learning_rate():
        pass
