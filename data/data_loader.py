### Copyright (C) 2020 Roy Or-El. All rights reserved.
### Licensed under the CC BY-NC-SA 4.0 license (https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode).
# 导入PyTorch的数据工具
import torch.utils.data
# 导入自定义的数据集类
from data.multiclass_unaligned_dataset import MulticlassUnalignedDataset
# 导入调试工具
from pdb import set_trace as st

# 定义了一个名为AgingDataLoader的数据加载器类，以及两个函数CreateDataset和CreateDataLoader，创建和初始化数据集和数据加载器，以便于在训练模型时加载和处理数据。
# 定义数据加载器类
class AgingDataLoader():
    # 返回数据加载器的名称
    def name(self):
        return 'AgingDataLoader'

    # 初始化数据加载器
    def initialize(self, opt):
        self.opt = opt  # 保存选项
        self.dataset = CreateDataset(opt)  # 创建数据集
        # 创建数据加载器，设置批量大小、是否打乱数据、是否丢弃最后一个不完整的批次、工作进程数等参数
        self.dataloader = torch.utils.data.DataLoader(
            self.dataset,
            batch_size=opt.batchSize,
            shuffle=not opt.serial_batches,
            drop_last=True,
            num_workers=int(opt.nThreads))

    # 加载数据
    def load_data(self):
        return self.dataloader

    # 返回数据集的大小，但不超过设定的最大值
    def __len__(self):
        return min(len(self.dataset), self.opt.max_dataset_size)

# 创建数据集的函数
def CreateDataset(opt):
    dataset = MulticlassUnalignedDataset()  # 创建数据集
    print("dataset [%s] was created" % (dataset.name()))  # 打印创建成功的消息
    dataset.initialize(opt)  # 初始化数据集
    return dataset

# 创建数据加载器的函数
def CreateDataLoader(opt):
    data_loader = AgingDataLoader()  # 创建数据加载器
    print(data_loader.name())  # 打印数据加载器的名称
    data_loader.initialize(opt)  # 初始化数据加载器
    return data_loader
