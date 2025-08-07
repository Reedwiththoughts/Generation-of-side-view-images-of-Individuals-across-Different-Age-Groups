### Copyright (C) 2020 Roy Or-El. All rights reserved.
### Licensed under the CC BY-NC-SA 4.0 license (https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode).
import time
import scipy # 导入scipy库，防止在导入torch之前导入scipy导致的错误（由于torch和scipy版本不兼容导致）
from collections import OrderedDict
from options.train_options import TrainOptions # 导入训练选项
from data.data_loader import CreateDataLoader # 导入数据加载器
from models.models import create_model # 导入模型创建函数
import util.util as util
from util.visualizer import Visualizer # 导入可视化工具
import os
import numpy as np
import torch
from pdb import set_trace as st

def train(opt): # 定义训练函数，opt为训练选项
    iter_path = os.path.join(opt.checkpoints_dir, opt.name, 'iter.txt') # 定义迭代路径

    if opt.continue_train: # 如果选择继续训练
        if opt.which_epoch == 'latest': # 如果选择最新的epoch
            try:
                start_epoch, epoch_iter = np.loadtxt(iter_path , delimiter=',', dtype=int) # 尝试加载最新的epoch和迭代次数
            except:
                start_epoch, epoch_iter = 1, 0 # 如果加载失败，则从第一次epoch和第0次迭代开始
        else:
            start_epoch, epoch_iter = int(opt.which_epoch), 0 # 否则，从指定的epoch和第0次迭代开始

        print('Resuming from epoch %d at iteration %d' % (start_epoch, epoch_iter)) # 打印恢复训练的epoch和迭代次数
        for update_point in opt.decay_epochs: # 对于每一个衰减点
            if start_epoch < update_point: # 如果开始的epoch小于衰减点
                break # 则跳出循环

            opt.lr *= opt.decay_gamma # 否则，学习率乘以衰减因子
    else:
        start_epoch, epoch_iter = 0, 0 # 如果不继续训练，则从第0次epoch和第0次迭代开始

    data_loader = CreateDataLoader(opt) # 创建数据加载器
    dataset = data_loader.load_data() # 加载数据
    dataset_size = len(data_loader) # 获取数据集大小
    print('#training images = %d' % dataset_size) # 打印训练图像数量

    model = create_model(opt) # 创建模型
    visualizer = Visualizer(opt) # 创建可视化工具

    total_steps = (start_epoch) * dataset_size + epoch_iter # 计算总步数

    display_delta = total_steps % opt.display_freq # 计算显示频率的余数
    print_delta = total_steps % opt.print_freq # 计算打印频率的余数
    save_delta = total_steps % opt.save_latest_freq # 计算保存频率的余数
    bSize = opt.batchSize # 获取批大小

    #in case there's no display sample one image from each class to test after every epoch 如果没有显示，则在每个epoch后测试每个类的一个图像
    if opt.display_id == 0:
        dataset.dataset.set_sample_mode(True) # 设置采样模式
        dataset.num_workers = 1 # 设置工作线程数为1
        for i, data in enumerate(dataset): # 对于数据集中的每一项
            if i*opt.batchSize >= opt.numClasses: # 如果批大小乘以项数大于等于类数
                break # 则跳出循环
            if i == 0: # 如果是第一项
                sample_data = data # 则将数据保存为样本数据
            else:
                for key, value in data.items(): # 否则，对于数据中的每一项
                    if torch.is_tensor(data[key]): # 如果数据是张量
                        sample_data[key] = torch.cat((sample_data[key], data[key]), 0) # 则将数据连接到样本数据
                    else:
                        sample_data[key] = sample_data[key] + data[key] # 否则，将数据添加到样本数据
        dataset.num_workers = opt.nThreads # 设置工作线程数为nThreads
        dataset.dataset.set_sample_mode(False) # 取消采样模式

    for epoch in range(start_epoch, opt.epochs): # 对于每一个epoch
        epoch_start_time = time.time() # 记录epoch开始的时间
        if epoch != start_epoch: # 如果当前epoch不等于开始的epoch
            epoch_iter = 0 # 则将epoch迭代次数设为0
        for i, data in enumerate(dataset, start=epoch_iter): # 对于数据集中的每一项
            iter_start_time = time.time() # 记录迭代开始的时间
            total_steps += opt.batchSize # 总步数加上批大小
            epoch_iter += opt.batchSize # epoch迭代次数加上批大小

            # whether to collect output images 是否收集输出图像
            save_fake = (total_steps % opt.display_freq == display_delta) and (opt.display_id > 0)

            ############## Network Pass网络传递 ########################
            model.set_inputs(data) # 设置模型输入
            disc_losses = model.update_D() # 更新判别器的损失
            gen_losses, gen_in, gen_out, rec_out, cyc_out = model.update_G(infer=save_fake) # 更新生成器的损失
            loss_dict = dict(gen_losses, **disc_losses) # 合并生成器和判别器的损失
            ##################################################

            ############## Display results and errors显示结果和错误 ##########
            ### print out errors 打印错误
            if total_steps % opt.print_freq == print_delta: # 如果总步数除以打印频率的余数等于打印余数
                errors = {k: v.item() if not (isinstance(v, float) or isinstance(v, int)) else v for k, v in loss_dict.items()} # 获取错误
                t = (time.time() - iter_start_time) / opt.batchSize # 计算时间
                visualizer.print_current_errors(epoch+1, epoch_iter, errors, t) # 打印当前的错误
                if opt.display_id > 0: # 如果显示ID大于0
                    visualizer.plot_current_errors(epoch, float(epoch_iter)/dataset_size, opt, errors) # 绘制当前的错误

            ### display output images 显示输出图像
            if save_fake and opt.display_id > 0: # 如果保存假图像并且显示ID大于0
                class_a_suffix = ' class {}'.format(data['A_class'][0]) # 获取A类的后缀
                class_b_suffix = ' class {}'.format(data['B_class'][0]) # 获取B类的后缀
                classes = None

                visuals = OrderedDict() # 创建有序字典
                visuals_A = OrderedDict([('real image' + class_a_suffix, util.tensor2im(gen_in.data[0]))]) # 获取A类的真实图像
                visuals_B = OrderedDict([('real image' + class_b_suffix, util.tensor2im(gen_in.data[bSize]))]) # 获取B类的真实图像

                A_out_vis = OrderedDict([('synthesized image' + class_b_suffix, util.tensor2im(gen_out.data[0]))]) # 获取A类的合成图像
                B_out_vis = OrderedDict([('synthesized image' + class_a_suffix, util.tensor2im(gen_out.data[bSize]))]) # 获取B类的合成图像
                if opt.lambda_rec > 0: # 如果重构权重大于0
                    A_out_vis.update([('reconstructed image' + class_a_suffix, util.tensor2im(rec_out.data[0]))]) # 获取A类的重构图像
                    B_out_vis.update([('reconstructed image' + class_b_suffix, util.tensor2im(rec_out.data[bSize]))]) # 获取B类的重构图像
                if opt.lambda_cyc > 0: # 如果循环权重大于0
                    A_out_vis.update([('cycled image' + class_a_suffix, util.tensor2im(cyc_out.data[0]))]) # 获取A类的循环图像
                    B_out_vis.update([('cycled image' + class_b_suffix, util.tensor2im(cyc_out.data[bSize]))]) # 获取B类的循环图像

                visuals_A.update(A_out_vis) # 更新A类的可视化
                visuals_B.update(B_out_vis) # 更新B类的可视化
                visuals.update(visuals_A) # 更新可视化
                visuals.update(visuals_B) # 更新可视化

                ncols = len(visuals_A) # 获取列数
                visualizer.display_current_results(visuals, epoch, classes, ncols) # 显示当前的结果

            ### save latest model 保存最新的模型
            if total_steps % opt.save_latest_freq == save_delta: # 如果总步数除以保存最新频率的余数等于保存余数
                print('saving the latest model (epoch %d, total_steps %d)' % (epoch+1, total_steps)) # 打印保存最新模型的信息
                model.save('latest') # 保存最新的模型
                np.savetxt(iter_path, (epoch, epoch_iter), delimiter=',', fmt='%d') # 保存epoch和迭代次数
                if opt.display_id == 0: # 如果显示ID等于0
                    model.eval() # 设置模型为评估模式
                    visuals = model.inference(sample_data) # 进行推理
                    visualizer.save_matrix_image(visuals, 'latest') # 保存矩阵图像
                    model.train() # 设置模型为训练模式

        # end of epoch epoch结束
        iter_end_time = time.time() # 记录迭代结束的时间
        print('End of epoch %d / %d \t Time Taken: %d sec' %
            (epoch+1, opt.epochs, time.time() - epoch_start_time)) # 打印epoch结束的信息


        ### save model for this epoch 保存这个epoch的模型
        if (epoch+1) % opt.save_epoch_freq == 0: # 如果当前epoch加1除以保存频率的余数等于0
            print('saving the model at the end of epoch %d, iters %d' % (epoch+1, total_steps)) # 打印保存模型的信息
            model.save('latest') # 保存最新的模型
            model.save(epoch+1) # 保存当前epoch的模型
            np.savetxt(iter_path, (epoch+1, 0), delimiter=',', fmt='%d') # 保存当前epoch和0的迭代次数
            if opt.display_id == 0: # 如果显示ID等于0
                model.eval() # 设置模型为评估模式
                visuals = model.inference(sample_data) # 进行推理
                visualizer.save_matrix_image(visuals, epoch+1) # 保存矩阵图像
                model.train() # 设置模型为训练模式

        ### multiply learning rate by opt.decay_gamma after certain iterations在某些迭代后，将学习率乘以opt.decay_gamma
        if (epoch+1) in opt.decay_epochs: # 如果当前epoch加1在衰减epoch中
            model.update_learning_rate() # 更新学习率

if __name__ == "__main__": # 如果当前模块是主模块
    opt = TrainOptions().parse() # 解析训练选项
    train(opt) # 训练模型
