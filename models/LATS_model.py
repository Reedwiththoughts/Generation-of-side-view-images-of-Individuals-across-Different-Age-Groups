### Copyright (C) 2020 Roy Or-El. All rights reserved.
### Licensed under the CC BY-NC-SA 4.0 license (https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode).
import numpy as np
import torch
import torch.nn as nn
import re
import functools
from collections import OrderedDict
from .base_model import BaseModel
import util.util as util
from . import networks
from pdb import set_trace as st

#初始化模型的参数，并设置一些运行模式。其中，opt是一个包含所有选项的对象，这些选项可能在命令行中设置或在配置文件中定义。
#这个类的实例化对象可以用于训练模式、遍历模式、比较模式和部署模式。在训练模式下，模型会学习如何生成图片；在遍历模式下，模型会在潜在空间中进行插值以生成一系列的图片；
#在比较模式下，模型会生成图片并与训练过的输出进行比较；在部署模式下，模型会被用来生成新的图片。
class LATS(BaseModel): #生命周期年龄转换合成Lifetime Age Transformation Synthesis定义一个名为LATS的类，继承自BaseModel
    def name(self):
        return 'LATS'  # 返回模型的名称

    def initialize(self, opt):
        BaseModel.initialize(self, opt)  # 调用父类的initialize方法来初始化基础模型

        # if opt.resize_or_crop != 'none': # when training at full res this causes OOM当在全分辨率训练时，这导致OOM
        torch.backends.cudnn.benchmark = True  # 使用cudnn的自动优化

        # determine mode of operation确定操作方式 [train, test, deploy, traverse (latent interpolation)]
        self.isTrain = opt.isTrain  # 判断是否为训练模式
        self.traverse = (not self.isTrain) and opt.traverse  # 判断是否为遍历模式

        # mode to generate Fig. 15 in the paper
        #self.isTrain是一个布尔值，表示是否为训练模式。opt是一个包含所有选项的对象，这些选项可能在命令行中设置或在配置文件中定义。
        # compare_to_trained_outputs、compare_to_trained_class、trained_class_jump、deploy和random_seed都是opt的属性。
        self.compare_to_trained_outputs = (not self.isTrain) and opt.compare_to_trained_outputs  # 判断是否为比较模式
        # 如果不是训练模式且opt.compare_to_trained_outputs为True，则进入比较模式
        if self.compare_to_trained_outputs:
            self.compare_to_trained_class = opt.compare_to_trained_class  # 设置要比较的训练过的类别
            self.trained_class_jump = opt.trained_class_jump  # 设置训练过的类别的跳跃

        self.deploy = (not self.isTrain) and opt.deploy  # 判断是否为部署模式
        # 如果不是训练模式且opt.deploy为True，则进入部署模式
        if not self.isTrain and opt.random_seed != -1:
            torch.manual_seed(opt.random_seed)  # 设置PyTorch的随机种子
            torch.cuda.manual_seed_all(opt.random_seed)  # 设置PyTorch的CUDA随机种子
            np.random.seed(opt.random_seed)  # 设置NumPy的随机种子

        # network architecture parameters
        #初始化模型的参数，并设置一些运行模式。其中，opt是一个包含所有选项的对象，这些选项可能在命令行中设置或在配置文件中定义。
        self.nb = opt.batchSize  # 设置批处理大小，即每次训练的样本数量
        self.size = opt.fineSize  # 设置图片尺寸，即输入到模型的图片的大小
        self.ngf = opt.ngf  # 设置生成器的特征图数量
        self.ngf_global = self.ngf  # 设置全局生成器的特征图数量

        self.numClasses = opt.numClasses  # 设置类别数量，即模型需要区分的类别数量
        self.use_moving_avg = not opt.no_moving_avg  # 设置是否使用移动平均，移动平均可以平滑模型的训练过程

        self.no_cond_noise = opt.no_cond_noise  # 设置是否不使用条件噪声，条件噪声可以增加模型的多样性
        style_dim = opt.gen_dim_per_style * self.numClasses  # 计算风格维度，即每个类别的风格维度乘以类别数量
        self.duplicate = opt.gen_dim_per_style  # 设置每个类别的风格维度

        self.cond_length = style_dim  # 设置条件长度，即风格维度

        # self.active_classes_mapping = opt.active_classes_mapping

        if not self.isTrain:
            self.debug_mode = opt.debug_mode  # 如果不是训练模式，设置调试模式，调试模式可以帮助开发者找到代码的问题
        else:
            self.debug_mode = False  # 如果是训练模式，关闭调试模式

        ##### define networks
        # 生成器、判别器网络的定义、网络的加载、损失函数和优化器的设置，以及积累等辅助函数
        # Generators
        #这是生成不同年龄的人脸图片的代码的一部分，请解释这部分代码并给这部分代码加上注释，谢谢！
        self.netG = self.parallelize(networks.define_G(
            opt.input_nc,  # 输入通道数
            opt.output_nc,  # 输出通道数
            opt.ngf,  # 生成器的特征图数量
            opt.n_downsample,  # 下采样次数
            id_enc_norm=opt.id_enc_norm,  # 身份编码器的归一化类型
            gpu_ids=self.gpu_ids,  # 使用的GPU的ID
            padding_type='reflect',  # 填充类型
            style_dim=style_dim,  # 风格维度
            init_type='kaiming',  # 初始化类型
            conv_weight_norm=opt.conv_weight_norm,  # 卷积权重归一化
            decoder_norm=opt.decoder_norm,  # 解码器的归一化类型
            activation=opt.activation,  # 激活函数类型
            adaptive_blocks=opt.n_adaptive_blocks,  # 自适应块的数量
            normalize_mlp=opt.normalize_mlp,  # 是否对多层感知机进行归一化
            modulated_conv=opt.use_modulated_conv  # 是否使用调制卷积
        ))  # 定义生成器网络
        if self.isTrain and self.use_moving_avg:
            self.g_running = networks.define_G(opt.input_nc, opt.output_nc, opt.ngf, opt.n_downsample,
                                               id_enc_norm=opt.id_enc_norm, gpu_ids=self.gpu_ids, padding_type='reflect', style_dim=style_dim,
                                               init_type='kaiming', conv_weight_norm=opt.conv_weight_norm,
                                               decoder_norm=opt.decoder_norm, activation=opt.activation,
                                               adaptive_blocks=opt.n_adaptive_blocks, normalize_mlp=opt.normalize_mlp,
                                               modulated_conv=opt.use_modulated_conv)  # 定义训练过程中的生成器网络
            self.g_running.train(False)
            self.requires_grad(self.g_running, flag=False)
            self.accumulate(self.g_running, self.netG, decay=0)  # 累积生成器网络的参数
        #self.g_running是生成器网络的一个实例，self.netG是生成器网络的另一个实例，self.netD是判别器网络的实例。
        #self.requires_grad是一个方法，用于设置网络参数是否需要计算梯度。self.accumulate是一个方法，用于累积网络的参数。
            
        #networks.define_D是一个函数，用于定义判别器网络。self.parallelize是一个方法，用于将网络并行化以便在多个GPU上运行。希望这个解释对你有所帮助！
        # Discriminator network
        if self.isTrain:  # 如果是训练模式
            # 定义判别器网络
            self.netD = self.parallelize(networks.define_D(opt.output_nc, opt.ndf, n_layers=opt.n_layers_D,
                                         numClasses=self.numClasses, gpu_ids=self.gpu_ids,
                                         init_type='kaiming'))

        if self.opt.verbose:
                print('---------- Networks initialized -------------')  # 输出网络初始化的信息

        # load networks
        if (not self.isTrain) or opt.continue_train or opt.load_pretrain:  # 如果是测试模式，或者是继续训练，或者是加载预训练模型
            pretrained_path = '' if (not self.isTrain) or (self.isTrain and opt.continue_train) else opt.load_pretrain
            if self.isTrain:  # 如果是训练模式
                # 加载生成器和判别器的网络参数
                self.load_network(self.netG, 'G', opt.which_epoch, pretrained_path)
                self.load_network(self.netD, 'D', opt.which_epoch, pretrained_path)
                if self.use_moving_avg:  # 如果使用移动平均
                    # 加载移动平均后的生成器的网络参数
                    self.load_network(self.g_running, 'g_running', opt.which_epoch, pretrained_path)
            elif self.use_moving_avg:  # 如果使用移动平均
                # 加载移动平均后的生成器的网络参数
                self.load_network(self.netG, 'g_running', opt.which_epoch, pretrained_path)
            else:
                # 加载生成器的网络参数
                self.load_network(self.netG, 'G', opt.which_epoch, pretrained_path)


        # set loss functions and optimizers
        #self.isTrain是一个布尔值，表示是否为训练模式。opt是一个包含所有选项的对象，这些选项可能在命令行中设置或在配置文件中定义。
        #networks.SelectiveClassesNonSatGANLoss、networks.R1_reg和networks.FeatureConsistency都是损失函数的类，用于计算损失。
        #self.parallelize是一个方法，用于将网络并行化以便在多个GPU上运行。
        if self.isTrain:  # 如果是训练模式
            # 定义损失函数
            self.criterionGAN = self.parallelize(networks.SelectiveClassesNonSatGANLoss())  # 定义生成对抗损失函数，使用选择性类别的非饱和GAN损失
            self.R1_reg = networks.R1_reg()  # 定义R1正则化
            self.age_reconst_criterion = self.parallelize(networks.FeatureConsistency())  # 定义年龄重构损失函数，使用特征一致性损失
            self.identity_reconst_criterion = self.parallelize(networks.FeatureConsistency())  # 定义身份重构损失函数，使用特征一致性损失
            self.criterionCycle = self.parallelize(networks.FeatureConsistency()) #torch.nn.L1Loss()定义循环损失函数，使用特征一致性损失
            self.criterionRec = self.parallelize(networks.FeatureConsistency()) #torch.nn.L1Loss()定义重构损失函数，使用特征一致性损失

            # initialize optimizers初始化优化器
            self.old_lr = opt.lr  # 设置旧的学习率

            # set optimizer G设置生成器的优化器
            paramsG = []  # 初始化生成器的参数列表
            params_dict_G = dict(self.netG.named_parameters())  # 获取生成器的参数字典
            # set the MLP learning rate to 0.01 or the global learning rate设置多层感知机的学习率为0.01或全局学习率
            for key, value in params_dict_G.items():
                decay_cond = ('decoder.mlp' in key)  # 判断是否为解码器的多层感知机
                if opt.decay_adain_affine_layers:
                    decay_cond = decay_cond or ('class_std' in key) or ('class_mean' in key)  # 如果需要衰减Adain仿射层，则判断是否为类别标准差或类别均值
                if decay_cond:
                    paramsG += [{'params':[value],'lr':opt.lr * 0.01,'mult':0.01}]  # 如果满足条件，则将学习率设置为全局学习率的0.01
                else:
                    paramsG += [{'params':[value],'lr':opt.lr}]  # 否则，将学习率设置为全局学习率

            # 定义生成器的优化器
            self.optimizer_G = torch.optim.Adam(paramsG, lr=opt.lr, betas=(opt.beta1, opt.beta2))

            # set optimizer D
            paramsD = list(self.netD.parameters())
            # 定义判别器的优化器
            self.optimizer_D = torch.optim.Adam(paramsD, lr=opt.lr, betas=(opt.beta1, opt.beta2))


    def parallelize(self, model):
        # parallelize a network
        if self.isTrain and len(self.gpu_ids) > 0:  # 如果是训练模式并且有GPU可用
            return networks._CustomDataParallel(model)  # 使用数据并行
        else:
            return model  # 否则直接返回模型


    def requires_grad(self, model, flag=True):
        # freeze network weights
        for p in model.parameters():  # 对于模型的每一个参数
            p.requires_grad = flag  # 设置是否需要计算梯度


    def accumulate(self, model1, model2, decay=0.999):
        #model1和model2是两个模型，decay是衰减率，用于计算指数移动平均。params1和params2是两个模型的参数字典，k是参数的名称，k2是可能被修改的参数名称。
        # implements exponential moving average实现指数移动平均
        params1 = dict(model1.named_parameters())  # 获取模型1的参数字典
        params2 = dict(model2.named_parameters())  # 获取模型2的参数字典
        model1_parallel = isinstance(model1, nn.DataParallel)  # 判断模型1是否为并行模型
        model2_parallel = isinstance(model2, nn.DataParallel)  # 判断模型2是否为并行模型

        for k in params1.keys():  # 对于模型1的每一个参数
            if model2_parallel and not model1_parallel:
                k2 = 'module.' + k  # 如果模型2是并行模型而模型1不是，则在参数名前添加'module.'
            elif model1_parallel and not model2_parallel:
                k2 = re.sub('module.', '', k)  # 如果模型1是并行模型而模型2不是，则在参数名中去掉'module.'
            else:
                k2 = k  # 否则，参数名不变
            # 使用指数移动平均更新模型1的参数
            params1[k].data.mul_(decay).add_(1 - decay, params2[k2].data)
            #实现了指数移动平均，即用模型2的参数乘以(1 - decay)，然后加上模型1的参数乘以decay，从而更新模型1的参数。


    def set_inputs(self, data, mode='train'):
        # set input data to feed to the network 设置网络的输入数据
        if mode == 'train':  # 如果是训练模式
            real_A = data['A']  # 获取数据A
            real_B = data['B']  # 获取数据B

            self.class_A = data['A_class']  # 获取类别A
            self.class_B = data['B_class']  # 获取类别B

            self.reals = torch.cat((real_A, real_B), 0)  # 将数据A和数据B拼接在一起

            if len(self.gpu_ids) > 0:  # 如果有GPU可用
                self.reals = self.reals.cuda()  # 将数据移动到GPU上

        else:  # 如果是测试模式
            inputs = data['Imgs']  # 获取输入图片
            if inputs.dim() > 4:  # 如果输入图片的维度大于4
                inputs = inputs.squeeze(0)  # 去掉第一个维度

            self.class_A = data['Classes']  # 获取类别
            if self.class_A.dim() > 1:  # 如果类别的维度大于1
                self.class_A = self.class_A.squeeze(0)  # 去掉第一个维度

            if torch.is_tensor(data['Valid']):  # 如果Valid是一个张量
                self.valid = data['Valid'].bool()  # 将Valid转换为布尔类型
            else:  # 否则
                self.valid = torch.ones(1, dtype=torch.bool)  # 创建一个全为True的张量

            if self.valid.dim() > 1:  # 如果valid的维度大于1
                self.valid = self.valid.squeeze(0)  # 去掉第一个维度

            if isinstance(data['Paths'][0], tuple):  # 如果Paths的第一个元素是一个元组
                self.image_paths = [path[0] for path in data['Paths']]  # 获取图片的路径
            else:  # 否则
                self.image_paths = data['Paths']  # 直接获取图片的路径

            self.isEmpty = False if any(self.valid) else True  # 判断是否所有的valid都为False
            if not self.isEmpty:  # 如果不为空
                available_idx = torch.arange(len(self.class_A))  # 创建一个从0到class_A长度的序列
                select_idx = torch.masked_select(available_idx, self.valid).long()  # 选择valid为True的索引
                inputs = torch.index_select(inputs, 0, select_idx)  # 选择对应索引的输入图片

                self.class_A = torch.index_select(self.class_A, 0, select_idx)  # 选择对应索引的类别
                self.image_paths = [val for i, val in enumerate(self.image_paths) if self.valid[i] == 1]  # 选择对应索引的图片路径

            self.reals = inputs  # 设置真实的输入图片

            if len(self.gpu_ids) > 0:  # 如果有GPU可用
                self.reals = self.reals.cuda()  # 将数据移动到GPU上


    def get_conditions(self, mode='train'):
        # set conditional inputs to the network 设置网络的条件输入
        if mode == 'train':  # 如果是训练模式
            nb = self.reals.shape[0] // 2  # 计算批次大小的一半
        elif self.traverse or self.deploy:  # 如果是遍历模式或部署模式
            if self.traverse and self.compare_to_trained_outputs:  # 如果是遍历模式并且与训练输出进行比较
                nb = 2  # 批次大小设置为2
            else:
                nb = self.numClasses  # 批次大小设置为类别数量
        else:
            nb = self.numValid  # 批次大小设置为有效数量

        # tex condition mapping 条件映射
        condG_A_gen = self.Tensor(nb, self.cond_length)  # 生成A的条件
        condG_B_gen = self.Tensor(nb, self.cond_length)  # 生成B的条件
        condG_A_orig = self.Tensor(nb, self.cond_length)  # 原始A的条件
        condG_B_orig = self.Tensor(nb, self.cond_length)  # 原始B的条件

        if self.no_cond_noise:  # 如果不使用条件噪声
            noise_sigma = 0  # 噪声标准差设置为0
        else:
            noise_sigma = 0.2  # 噪声标准差设置为0.2

        for i in range(nb):  # 对于每一个批次
            condG_A_gen[i, :] = (noise_sigma * torch.randn(1, self.cond_length)).cuda()  # 生成A的条件添加噪声
            condG_A_gen[i, self.class_B[i]*self.duplicate:(self.class_B[i] + 1)*self.duplicate] += 1  # 根据类别B调整生成A的条件
            if not (self.traverse or self.deploy):  # 如果不是遍历模式或部署模式
                condG_B_gen[i, :] = (noise_sigma * torch.randn(1, self.cond_length)).cuda()  # 生成B的条件添加噪声
                condG_B_gen[i, self.class_A[i]*self.duplicate:(self.class_A[i] + 1)*self.duplicate] += 1  # 根据类别A调整生成B的条件

                condG_A_orig[i, :] = (noise_sigma * torch.randn(1, self.cond_length)).cuda()  # 原始A的条件添加噪声
                condG_A_orig[i, self.class_A[i]*self.duplicate:(self.class_A[i] + 1)*self.duplicate] += 1  # 根据类别A调整原始A的条件

                condG_B_orig[i, :] = (noise_sigma * torch.randn(1, self.cond_length)).cuda()  # 原始B的条件添加噪声
                condG_B_orig[i, self.class_B[i]*self.duplicate:(self.class_B[i] + 1)*self.duplicate] += 1  # 根据类别B调整原始B的条件

        if mode == 'train':  # 如果是训练模式
            self.gen_conditions =  torch.cat((condG_A_gen, condG_B_gen), 0)  # 将生成A和生成B的条件拼接在一起
             # if the results are not good this might be the issue!!!! uncomment and update code respectively如果结果不好，这可能就是问题所在，取消相应的注释和更新代码
            self.cyc_conditions = torch.cat((condG_B_gen, condG_A_gen), 0)  # 将生成B和生成A的条件拼接在一起
            self.orig_conditions = torch.cat((condG_A_orig, condG_B_orig),0)  # 将原始A和原始B的条件拼接在一起
        else:
            self.gen_conditions = condG_A_gen  # 设置生成条件为生成A的条件
            if not (self.traverse or self.deploy):  # 如果不是遍历模式或部署模式
                # if the results are not good this might be the issue!!!! uncomment and update code respectively
                self.cyc_conditions = condG_B_gen  # 设置循环条件为生成B的条件
                self.orig_conditions = condG_A_orig  # 设置原始条件为原始A的条件

### 更新生成器：包含了计算各种损失、反向传播和更新权重的步骤，以及生成用于可视化的图像的步骤。这些步骤都是训练生成器的关键部分。
    def update_G(self, infer=False):
        # Generator optimization setp 生成器优化步骤
        self.optimizer_G.zero_grad()  # 清零生成器的梯度
        self.get_conditions()  # 获取条件

        ############### 多GPU ###############
        # 在多GPU环境下，获取重建的图像、生成的图像、循环的图像以及原始和伪造的身份和年龄特征（\是续行符）
        rec_images, gen_images, cyc_images, orig_id_features, \
        orig_age_features, fake_id_features, fake_age_features = \
        self.netG(self.reals, self.gen_conditions, self.cyc_conditions, self.orig_conditions)

        # discriminator pass
        disc_out = self.netD(gen_images)

        # self-reconstruction loss 自我重构损失
        if self.opt.lambda_rec > 0:
            loss_G_Rec = self.criterionRec(rec_images, self.reals) * self.opt.lambda_rec  # 计算重构损失
        else:
            loss_G_Rec = torch.zeros(1).cuda()

        # cycle loss 循环损失
        if self.opt.lambda_cyc > 0:
            loss_G_Cycle = self.criterionCycle(cyc_images, self.reals) * self.opt.lambda_cyc  # 计算循环损失
        else:
            loss_G_Cycle = torch.zeros(1).cuda()

        # identity feature loss 身份特征损失
        loss_G_identity_reconst = self.identity_reconst_criterion(fake_id_features, orig_id_features) * self.opt.lambda_id  # 计算身份重构损失
        # age feature loss 年龄特征损失
        loss_G_age_reconst = self.age_reconst_criterion(fake_age_features, self.gen_conditions) * self.opt.lambda_age  # 计算年龄重构损失
        # orig age feature loss 原始年龄特征损失
        loss_G_age_reconst += self.age_reconst_criterion(orig_age_features, self.orig_conditions) * self.opt.lambda_age  # 计算原始年龄重构损失

        # adversarial loss 对抗损失
        target_classes = torch.cat((self.class_B,self.class_A),0)
        loss_G_GAN = self.criterionGAN(disc_out, target_classes, True, is_gen=True)  # 计算对抗损失

        # overall loss 总损失
        loss_G = (loss_G_GAN + loss_G_Rec + loss_G_Cycle + \
        loss_G_identity_reconst + loss_G_age_reconst).mean()  # 计算总损失

        loss_G.backward()  # 反向传播
        self.optimizer_G.step()  # 更新生成器的参数

        # update exponential moving average 更新指数移动平均
        if self.use_moving_avg:
            self.accumulate(self.g_running, self.netG)

        # self.g_running是生成器网络的一个实例，self.reals、self.gen_conditions、self.cyc_conditions和self.orig_conditions是输入到生成器网络的参数。
        # loss_G_GAN、loss_G_Cycle、loss_G_Rec、loss_G_identity_reconst和loss_G_age_reconst是计算得到的各种损失。
        # generate images for visdom 如果infer为True，则生成用于可视化的图像
        if infer:  # 如果是推断模式
            if self.use_moving_avg:  # 如果使用移动平均
                with torch.no_grad():  # 不计算梯度
                    orig_id_features_out, _ = self.g_running.encode(self.reals)  # 对真实图像进行编码，获取原始身份特征
                    # within domain decode 域内解码
                    if self.opt.lambda_rec > 0:  # 如果重构损失的权重大于0
                        rec_images_out = self.g_running.decode(orig_id_features_out, self.orig_conditions)  # 对原始身份特征进行解码，获取重构图像

                    #cross domain decode 跨域解码
                    gen_images_out = self.g_running.decode(orig_id_features_out, self.gen_conditions)  # 对原始身份特征进行解码，获取生成图像
                    #encode generated 编码生成的图像
                    fake_id_features_out, _ = self.g_running.encode(gen_images)  # 对生成图像进行编码，获取生成的身份特征
                    #decode generated 解码生成的图像
                    if self.opt.lambda_cyc > 0:  # 如果循环损失的权重大于0
                        cyc_images_out = self.g_running.decode(fake_id_features_out, self.cyc_conditions)  # 对生成的身份特征进行解码，获取循环重构图像
            else:  # 如果不使用移动平均
                gen_images_out = gen_images  # 直接使用生成图像
                if self.opt.lambda_rec > 0:  # 如果重构损失的权重大于0
                    rec_images_out = rec_images  # 直接使用重构图像
                if self.opt.lambda_cyc > 0:  # 如果循环损失的权重大于0
                    cyc_images_out = cyc_images  # 直接使用循环重构图像

        loss_dict = {'loss_G_Adv': loss_G_GAN.mean(), 'loss_G_Cycle': loss_G_Cycle.mean(),
                     'loss_G_Rec': loss_G_Rec.mean(), 'loss_G_identity_reconst': loss_G_identity_reconst.mean(),
                     'loss_G_age_reconst': loss_G_age_reconst.mean()}  # 创建一个字典，包含各种损失的均值

        return [loss_dict,
                None if not infer else self.reals,
                None if not infer else gen_images_out,
                None if not infer else rec_images_out,
                None if not infer else cyc_images_out]  # 返回损失字典和各种图像

### 更新判别器网络和进行推理
    def update_D(self):
        # Discriminator optimization setp判别器优化步骤
        self.optimizer_D.zero_grad()
        self.get_conditions()

        ############### multi GPU ###############通过生成器网络得到生成的图像
        _, gen_images, _, _, _, _, _ = self.netG(self.reals, self.gen_conditions, None, None, disc_pass=True)

        #fake discriminator pass判别器对生成的图像进行判断
        fake_disc_in = gen_images.detach()
        fake_disc_out = self.netD(fake_disc_in)

        #real discriminator pass判别器对真实的图像进行判断
        real_disc_in = self.reals

        # necessary for R1 regularization R1正则化必要性
        real_disc_in.requires_grad_()

        real_disc_out = self.netD(real_disc_in)

        #Fake GAN loss计算对生成的图像的GAN损失
        fake_target_classes = torch.cat((self.class_B,self.class_A),0)
        loss_D_fake = self.criterionGAN(fake_disc_out, fake_target_classes, False, is_gen=False)

        #Real GAN loss计算对真实图像的GAN损失
        real_target_classes = torch.cat((self.class_A,self.class_B),0)
        loss_D_real = self.criterionGAN(real_disc_out, real_target_classes, True, is_gen=False)

        # R1 regularization R1正则化
        loss_D_reg = self.R1_reg(real_disc_out, real_disc_in)

        # 总损失
        loss_D = (loss_D_fake + loss_D_real + loss_D_reg).mean()
        loss_D.backward()
        self.optimizer_D.step()

        return {'loss_D_real': loss_D_real.mean(), 'loss_D_fake': loss_D_fake.mean(), 'loss_D_reg': loss_D_reg.mean()}


    def inference(self, data):
        # 推理步骤
        self.set_inputs(data, mode='test')  # 设置输入数据
        if self.isEmpty:  # 如果没有有效的数据
            return

        self.numValid = self.valid.sum().item()  # 计算有效的数量
        sz = self.reals.size()  # 获取真实图像的大小
        self.fake_B = self.Tensor(self.numClasses, sz[0], sz[1], sz[2], sz[3])  # 初始化生成的B
        self.cyc_A = self.Tensor(self.numClasses, sz[0], sz[1], sz[2], sz[3])  # 初始化循环的A

        with torch.no_grad():  # 不需要计算梯度
            if self.traverse or self.deploy:  # 如果是遍历模式或部署模式
                if self.traverse and self.compare_to_trained_outputs:  # 如果是遍历模式并且与训练输出进行比较
                    start = self.compare_to_trained_class - self.trained_class_jump
                    end = start + (self.trained_class_jump * 2) * 2  # arange是在[start, end)之间，end总是被省略
                    self.class_B = torch.arange(start, end, step=self.trained_class_jump*2, dtype=self.class_A.dtype)
                else:
                    self.class_B = torch.arange(self.numClasses, dtype=self.class_A.dtype)  # 创建一个从0到类别数量的序列

                self.get_conditions(mode='test')  # 获取条件

                # 通过生成器网络进行推理
                self.fake_B = self.netG.infer(self.reals, self.gen_conditions, traverse=self.traverse, deploy=self.deploy, interp_step=self.opt.interp_step)
            else:
                for i in range(self.numClasses):  # 对于每一个类别
                    self.class_B = self.Tensor(self.numValid).long().fill_(i)  # 设置类别B为i
                    self.get_conditions(mode='test')  # 获取条件

                    if self.isTrain:  # 如果是训练模式
                        self.fake_B[i, :, :, :, :] = self.g_running.infer(self.reals, self.gen_conditions)  # 通过运行中的生成器进行推理
                    else:
                        self.fake_B[i, :, :, :, :] = self.netG.infer(self.reals, self.gen_conditions)  # 通过生成器进行推理

                    cyc_input = self.fake_B[i, :, :, :, :]  # 获取循环输入

                    if self.isTrain:  # 如果是训练模式
                        self.cyc_A[i, :, :, :, :] = self.g_running.infer(cyc_input, self.cyc_conditions)  # 通过运行中的生成器进行推理
                    else:
                        self.cyc_A[i, :, :, :, :] = self.netG.infer(cyc_input, self.cyc_conditions)  # 通过生成器进行推理

            visuals = self.get_visuals()  # 获取可视化结果

        return visuals  # 返回可视化结果


    def save(self, which_epoch):
        # 保存模型
        self.save_network(self.netG, 'G', which_epoch, self.gpu_ids)  # 保存生成器
        self.save_network(self.netD, 'D', which_epoch, self.gpu_ids)  # 保存判别器
        if self.use_moving_avg:  # 如果使用移动平均
            self.save_network(self.g_running, 'g_running', which_epoch, self.gpu_ids)  # 保存运行中的生成器


    def update_learning_rate(self):
        # 更新学习率
        lr = self.old_lr * self.opt.decay_gamma  # 计算新的学习率
        for param_group in self.optimizer_D.param_groups:  # 对于判别器的每一个参数组
            param_group['lr'] = lr  # 更新学习率
        for param_group in self.optimizer_G.param_groups:  # 对于生成器的每一个参数组
            mult = param_group.get('mult', 1.0)
            param_group['lr'] = lr * mult  # 更新学习率
        if self.opt.verbose:  # 如果是详细模式
            print('update learning rate: %f -> %f' % (self.old_lr, lr))  # 输出更新后的学习率
        self.old_lr = lr  # 更新旧的学习率


# 定义 get_visuals 方法，用于获取生成的图像
def get_visuals(self):
    # 初始化一个有序字典列表，用于存储生成的图像
    return_dicts = [OrderedDict() for i in range(self.numValid)]

    # 将真实图像和生成的图像从张量转换为图像
    real_A = util.tensor2im(self.reals.data)
    fake_B_tex = util.tensor2im(self.fake_B.data)

    # 如果处于调试模式，将循环生成的图像从张量转换为图像
    if self.debug_mode:
        rec_A_tex = util.tensor2im(self.cyc_A.data[:,:,:,:,:])

    # 如果只有一个有效样本，将真实图像扩展一个维度
    if self.numValid == 1:
        real_A = np.expand_dims(real_A, axis=0)

    # 遍历所有有效样本
    for i in range(self.numValid):  # 遍历验证集的每一个样本
        # get the original image and the results for the current samples 获取当前样本的原始图像和结果
        curr_real_A = real_A[i, :, :, :]  # 获取当前样本的原始图像
        real_A_img = curr_real_A[:, :, :3]  # 获取原始图像的RGB通道

        # start with age progression/regression images 从年龄增长/回归图像开始根据是否进行遍历或部署，获取生成的图像和原始图像的字典
        if self.traverse or self.deploy:  # 如果是遍历模式或部署模式
            curr_fake_B_tex = fake_B_tex  # 获取生成的图像
            orig_dict = OrderedDict([('orig_img', real_A_img)])  # 创建一个字典，包含原始图像
        else:  # 如果不是
            curr_fake_B_tex = fake_B_tex[:, i, :, :, :]  # 获取当前样本的生成图像
            orig_dict = OrderedDict([('orig_img_cls_' + str(self.class_A[i].item()), real_A_img)])  # 创建一个字典，包含原始图像和其类别

        # 更新返回的字典
        return_dicts[i].update(orig_dict)

        # set output classes numebr 设置输出类别的数量
        if self.traverse:  # 如果self.traverse为真，可能表示我们正在遍历不同的纹理或特征
            out_classes = curr_fake_B_tex.shape[0]  # 输出类别的数量等于当前生成的假人脸图片的纹理的数量
        else:  # 如果self.traverse为假，可能表示我们不需要遍历不同的纹理或特征
            out_classes = self.numClasses  # 输出类别的数量等于预设的类别数量

        # 遍历所有输出类别，获取生成的图像，并更新返回的字典
        # 生成一个包含所有类别的假人脸图片的纹理的字典。这对于生成不同年龄的人的人脸图片可能是必要的，因为不同的年龄可能需要不同的纹理。
        # 这段代码通过遍历所有的输出类别，并为每个类别生成一个假人脸图片的纹理，然后将这些纹理添加到返回的字典中，从而实现了这个功能。
        # 这样就可以根据需要选择不同的纹理来生成不同年龄的人的图片。这也是需要在前面的代码中决定输出类别数量的原因，因为这决定了我们需要生成多少种不同的纹理。
        for j in range(out_classes):  # 遍历所有的输出类别
            fake_res_tex = curr_fake_B_tex[j, :, :, :3]  # 获取当前生成的假人脸图片的纹理
            fake_dict_tex = OrderedDict([('tex_trans_to_class_' + str(j), fake_res_tex)])  # 创建一个有序字典，键为'tex_trans_to_class_'加上类别的编号，值为假人脸图片的纹理
            return_dicts[i].update(fake_dict_tex)  # 更新返回的字典，添加新的键值对

        # 如果不进行遍历或部署，并且处于调试模式，获取重构的图像，并更新返回的字典
        if not (self.traverse or self.deploy):
            if self.debug_mode:  # 如果处于调试模式
                # continue with tex reconstructions 继续进行Tex重构
                curr_rec_A_tex = rec_A_tex[:, i, :, :, :]  # 获取当前重构的A类图片的纹理
                orig_dict = OrderedDict([('orig_img2', real_A_img)])  # 创建一个有序字典，键为'orig_img2'，值为真实的A类图片
                return_dicts[i].update(orig_dict)  # 更新返回的字典，添加新的键值对
                # 遍历所有的类别
                for j in range(self.numClasses):
                    rec_res_tex = curr_rec_A_tex[j, :, :, :3]  # 获取当前重构的A类图片的纹理
                    rec_dict_tex = OrderedDict([('tex_rec_from_class_' + str(j), rec_res_tex)])  # 创建一个有序字典，键为'tex_rec_from_class_'加上类别的编号，值为重构的A类图片的纹理
                    return_dicts[i].update(rec_dict_tex)  # 更新返回的字典，添加新的键值对

    # 返回生成的图像的字典列表
    return return_dicts


# 定义了一个 InferenceModel 类，该类继承自 LATS 类，并重写了 forward 方法，用于进行前向传播
class InferenceModel(LATS):
    # 定义 forward 方法，用于进行前向传播
    def forward(self, data):
        # 调用 inference 方法，进行推理
        return self.inference(data)