### Copyright (C) 2020 Roy Or-El. All rights reserved.
### Licensed under the CC BY-NC-SA 4.0 license (https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode).
import torch

# 定义create_model函数，该函数用于创建模型
def create_model(opt):
    # 从LATS_model模块导入LATS和InferenceModel类
    from .LATS_model import LATS, InferenceModel
    # 如果处于训练模式，创建LATS模型
    if opt.isTrain:
        model = LATS()
    # 否则，创建InferenceModel模型
    else:
        model = InferenceModel()

    # 初始化模型
    model.initialize(opt)
    # 如果处于详细模式，打印创建的模型的名称
    if opt.verbose:
        print("model [%s] was created" % (model.name()))

    # 返回创建的模型
    return model