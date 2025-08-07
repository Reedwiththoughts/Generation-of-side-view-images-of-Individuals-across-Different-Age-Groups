### Copyright (C) 2020 Roy Or-El. All rights reserved.
### Licensed under the CC BY-NC-SA 4.0 license (https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode).
import torch.utils.data as data

# 该BaseDataset类可以作为创建具体数据集类的基础，可能会创建FaceAgeDataset类处理人脸年龄数据，该FaceAgeDataset类可以继承BaseDataset类，并重写initialize函数来实现数据的加载和预处理。
# 定义基础数据集类
class BaseDataset(data.Dataset):
    # 初始化函数
    def __init__(self):
        # 调用父类的初始化函数
        super(BaseDataset, self).__init__()

    # 返回数据集的名称
    def name(self):
        return 'BaseDataset'

    # 初始化数据集，此处为空函数，具体的数据集类可以根据需要重写此函数
    def initialize(self, opt):
        pass
