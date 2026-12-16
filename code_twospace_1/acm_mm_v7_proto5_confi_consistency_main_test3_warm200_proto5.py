'''
### 只有dataset中弱增强，没有训练中伪标签强增强
下面针对我们的新增：
一个类一个原型 ——> 通过在线聚类原型来使得一个类产生多个原型
超参数：--num_prototype代表每个类原型的数量

监督部分加了对rep空间的监督：
unlabeled部分rep空间产生的预测，用mix后的伪标签算无监督损失（Lp_u）
目的：帮助rep空间形成更好的representation
'''

import argparse
import logging
import os
import random
import shutil
import sys
import time
import copy
import yaml
import pandas as pd  # 用于保存 DSC 指标

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.nn.modules.loss import CrossEntropyLoss
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import make_grid
from tqdm import tqdm

from config import get_config
from dataloaders import utils
from dataloaders.dataset_inverse import BaseDataSets, RandomGenerator, TwoStreamBatchSampler
from networks.net_factory import net_factory
from networks.vision_transformer import SwinUnet as ViT_seg
from utils import losses3_proto5, metrics, ramps
from val_2D import test_single_volume
from dataset_helpers.data_aug import (batch_transform, generate_cut_gather,
                                      batch_transform_2, batch_transform_3,
                                      generate_cut_gather_2, generate_cut_gather_3)
from einops import rearrange, repeat
# from torch.profiler import profile, record_function, ProfilerActivity
from ema_threshold_test1 import EMAThreshold



# 导入跨文件定义的 Model_mix 和 DSC
from model_mix import Model_mix
from dsc import DSC

# ------------------------- 参数设置 -------------------------
parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str, default='../data/ACDC', help='Name of Experiment')
parser.add_argument('--exp', type=str, default='ACDC/baseline_cts_right', help='experiment_name')
parser.add_argument('--model', type=str, default='unet', help='model_name')
parser.add_argument('--max_iterations', type=int, default=30000, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int, default=4, help='batch_size per gpu')
parser.add_argument('--deterministic', type=int, default=1, help='whether use deterministic training')
parser.add_argument('--base_lr', type=float, default=0.01, help='segmentation network learning rate')
parser.add_argument('--patch_size', type=list, default=[224, 224], help='patch size of network input')
parser.add_argument('--seed', type=int, default=1337, help='random seed')
parser.add_argument('--num_classes', type=int, default=4, help='output channel of network')
parser.add_argument('--cfg', type=str, default="../code_twospace_1/configs/swin_tiny_patch4_window7_224_lite.yaml",
                    help='path to config file')
parser.add_argument("--opts", help="Modify config options by adding 'KEY VALUE' pairs.", default=None, nargs='+')
parser.add_argument('--zip', action='store_true', help='use zipped dataset instead of folder dataset')
parser.add_argument('--cache-mode', type=str, default='part', choices=['no', 'full', 'part'],
                    help='no: no cache, full: cache all data, part: sharding the dataset into nonoverlapping pieces and only cache one piece')
parser.add_argument('--resume', help='resume from checkpoint')
parser.add_argument('--accumulation-steps', type=int, help="gradient accumulation steps")
parser.add_argument('--use-checkpoint', action='store_true',
                    help="whether to use gradient checkpointing to save memory")
parser.add_argument('--amp-opt-level', type=str, default='O1', choices=['O0', 'O1', 'O2'],
                    help='mixed precision opt level, if O0, no amp is used')
parser.add_argument('--tag', help='tag of experiment')
parser.add_argument('--eval', action='store_true', help='Perform evaluation only')
parser.add_argument('--throughput', action='store_true', help='Test throughput only')

# label and unlabel
parser.add_argument('--labeled_bs', type=int, default=2, help='labeled_batch_size per gpu')
parser.add_argument('--labeled_num', type=int, default=7, help='labeled data')
# costs
parser.add_argument('--ema_decay', type=float, default=0.99, help='ema_decay')
parser.add_argument('--consistency_type', type=str, default="mse", help='consistency_type')
parser.add_argument('--consistency', type=float, default=0.1, help='consistency')
parser.add_argument('--consistency_rampup', type=float, default=200.0, help='consistency_rampup')
parser.add_argument('--mix_mode', type=str, default='cutmix', help='Name of aug')
parser.add_argument('--temp', type=float, default=0.5, help='temp')
parser.add_argument('--alpha', type=float, default=0.99, help='momentum para')
parser.add_argument('--num_queries', type=int, default=256, help='for contrastive')
parser.add_argument('--num_negatives', type=int, default=512, help='for contrastive')
parser.add_argument('--strong_threshold', type=float, default=0.8)
parser.add_argument('--weak_threshold', type=float, default=0.7)
parser.add_argument('--un_threshold', type=float, default=0.97)
parser.add_argument('--sche', type=bool, default=True)
parser.add_argument('--num_prototype', type=int, default=5, help='number of prototype of each class')   # 这里根据原型数量需要修改
args = parser.parse_args()
config = get_config(args)


# ------------------------- 工具函数 -------------------------
def patients_to_slices(dataset, patiens_num):
    ref_dict = None
    if "ACDC" in dataset:
        ref_dict = {"1": 23, "3": 68, "7": 136, "14": 256, "21": 396, "28": 512, "35": 664, "140": 1312}
    elif "Synapse" in dataset:
        ref_dict = {"2": 219, "4": 476, "18": 2211}
    elif "Brats19" in dataset:
        ref_dict = {"13": 2015, "27": 4185, "40": 6200, "53": 8215, "267": 41385}
    else:
        print("Error")
    return ref_dict[str(patiens_num)]

class GCELoss(nn.Module):
    def __init__(self, num_classes, q=0.7):
        super(GCELoss, self).__init__()
        self.num_classes = num_classes
        self.q = q

    def forward(self, pred, labels, mask):
        pred = F.softmax(pred, dim=1)
        pred = torch.clamp(pred, min=1e-7, max=1.0)
        label_one_hot = torch.nn.functional.one_hot(labels, self.num_classes).float().to(pred.device)
        loss = (1. - torch.pow(torch.sum(label_one_hot.squeeze().permute(0,3,1,2) * pred, dim=1), self.q)) / self.q
        if mask is not None:
        # mask must not be boolean type
            loss = loss * mask
        return loss.mean()
    
def label_onehot(inputs, num_class):
    batch_size, image_h, image_w = inputs.shape
    inputs = torch.relu(inputs)
    outputs = torch.zeros([batch_size, num_class, image_h, image_w]).to(inputs.device)
    inputs = inputs.to(torch.int64)
    return outputs.scatter_(1, inputs.unsqueeze(1), 1.0)


def label_onehot_2(inputs, num_class):
    batch_size, image_h, image_w = inputs.shape
    inputs = inputs + 1
    outputs = torch.zeros([batch_size, (num_class + 1), image_h, image_w]).to(inputs.device)
    inputs = inputs.to(torch.int64)
    return outputs.scatter_(1, inputs.unsqueeze(1), 1.0)


def get_current_consistency_weight(epoch):
    # Consistency ramp-up from https://arxiv.org/abs/1610.02242
    return args.consistency * ramps.sigmoid_rampup(epoch, args.consistency_rampup)


def create_lr_scheduler(optimizer, num_step: int, epochs: int, warmup=True, warmup_epochs=15, warmup_factor=1e-3):
    assert num_step > 0 and epochs > 0
    if not warmup:
        warmup_epochs = 0

    def f(x):
        warmup_epochs_local = int(epochs / 20)
        if warmup and x <= (warmup_epochs_local * num_step):
            alpha = float(x) / (warmup_epochs_local * num_step)
            return warmup_factor * (1 - alpha) + alpha
        else:
            return (1 - (x - warmup_epochs_local * num_step) / ((epochs - warmup_epochs_local) * num_step)) ** 0.9

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=f)


# ------------------------- 训练过程 -------------------------
def worker_init_fn(worker_id):
    random.seed(args.seed + worker_id)


def train(args, snapshot_path):
    base_lr = args.base_lr
    num_classes = args.num_classes
    batch_size = args.batch_size
    max_iterations = args.max_iterations
    num_prototype = args.num_prototype
    warm_up = 200
    db_train = BaseDataSets(base_dir=args.root_path, split="train", num=None,
                            transform=transforms.Compose([RandomGenerator(args.patch_size)]))
    db_val = BaseDataSets(base_dir=args.root_path, split="val")

    total_slices = len(db_train)
    labeled_slice = patients_to_slices(args.root_path, args.labeled_num)
    print("Total slices is: {}, labeled slices is: {}".format(total_slices, labeled_slice))
    labeled_idxs = list(range(0, labeled_slice))
    unlabeled_idxs = list(range(labeled_slice, total_slices))

    batch_sampler = TwoStreamBatchSampler(labeled_idxs, unlabeled_idxs, batch_size, batch_size - args.labeled_bs)

    trainloader = DataLoader(db_train, batch_sampler=batch_sampler, num_workers=4,
                             pin_memory=True, worker_init_fn=worker_init_fn)

    valloader = DataLoader(db_val, batch_size=1, shuffle=False, num_workers=1)

    model = Model_mix(network=args.model, input_chns=1, num_classes=num_classes, config=config,
                      patch_size=args.patch_size).cuda()
    
    ema_threshold_1 = EMAThreshold(num_classes=num_classes,momentum=0.9)
    ema_threshold_2 = EMAThreshold(num_classes=num_classes,momentum=0.9)

    criterion = {
        'ce_loss': nn.CrossEntropyLoss(ignore_index=-1).cuda(),
        'dice_loss': losses3_proto5.DiceLoss_Label(num_classes),
        'unsup_loss': losses3_proto5.DiceLoss(num_classes),
        'unsup_amb_loss':GCELoss(num_classes=num_classes),
        'contrast_loss': losses3_proto5.Contrast_Loss(
            strong_threshold=args.strong_threshold,
            num_queries=args.num_queries,
            num_negatives=args.num_negatives,
            temp=args.temp,
            alpha=args.alpha
        ).cuda(), }

    global prototypes
    prototypes = torch.zeros(num_classes, num_prototype, 128).cuda()

    para1 = list(model.model1.parameters()) + list(model.classifier1.parameters())
    para2 = list(model.model2.parameters()) + list(model.classifier2.parameters())
    para3 = list(model.projector.parameters())
    proj_lr = 5e-4
    base_lr_swin = 1e-4
    optimizer1 = optim.AdamW(para1, lr=base_lr, weight_decay=0.0005)
    optimizer2 = optim.AdamW(para2, lr=base_lr_swin, weight_decay=0.0005)
    optimizer3 = optim.AdamW(para3, lr=proj_lr, weight_decay=0.0005)

    writer = SummaryWriter(os.path.join(snapshot_path, 'log'))
    logging.info("{} iterations per epoch".format(len(trainloader)))

    iter_num = 0
    max_epoch = max_iterations // len(trainloader) + 1
  
    height, width =  int(args.patch_size[0] * 0.5),  int(args.patch_size[0] * 0.5)
    # ======================初始化 DSC，用于记录未标注数据（queue_size设为max_epoch） ===========================================#
    num_unlabeled = len(unlabeled_idxs)
    dsc1 = DSC(num_data=num_unlabeled, height=height, width=width, queue_size=100,
              model_dir=snapshot_path)   # model1
    dsc2 = DSC(num_data=num_unlabeled,  height=height, width=width, queue_size=100,
              model_dir=snapshot_path)   # model2
    # ==========================================================================================================

    lr_scheduler2 = create_lr_scheduler(optimizer2, len(trainloader), max_epoch, warmup=True)

    best_performance1 = 0.0
    best_performance2 = 0.0
    iterator = tqdm(range(max_epoch), ncols=70)

    model.model1.train()
    model.model2.train()
    model.classifier1.train()
    model.classifier2.train()
    model.projector.train()

    # cg_threshold, dsc_threshold = 0.4, 0.4  # 初始值
    # smoothing_factor = 0.9  # 平滑因子

    # 每个 epoch 内累积 DSC 数据（用于未标注样本）
    for epoch_num in iterator:
        for i_batch, sampled_batch in enumerate(trainloader):
            volume_batch, label_batch, transform_batch, batch_indices = sampled_batch['image'], sampled_batch['label'], \
            sampled_batch["transform_params"], sampled_batch['idx']
            volume_batch, label_batch = volume_batch.cuda(), label_batch.cuda()

            transform_batch = transform_batch.cuda()
            unlabeled_transform_batch = transform_batch[args.labeled_bs:]
            labeled_volume_batch = volume_batch[:args.labeled_bs]
            train_l_label = label_batch[:args.labeled_bs]
            unlabeled_volume_batch = volume_batch[args.labeled_bs:]

            # ============= 这里需得到无标签数据索引==================================
            # 现在的unlabeled_indices就是无标签索引，需要  减去- labeled image数量，就形成了 0-unlabeled的数量 （在acdc 这里是 1312-136）
            unlabeled_indices = batch_indices[args.labeled_bs:]  
            unlabeled_indices = unlabeled_indices - labeled_slice

            (pred_l1, pred_u1, pred_l2, pred_u2, pred_rep1, pred_rep2, pred_soft_u_rep1, pred_soft_u_rep2,
             pseudo_labels1, pseudo_logits_cls1, pseudo_logits_rep1,
             pseudo_labels2, pseudo_logits_cls2, pseudo_logits_rep2,
             rep_all, prob_all, mul_proto_logits,
             pseudo_labels_cls1, pseudo_labels_rep1, pseudo_labels_cls2, pseudo_labels_rep2, consistency1, consistency2) = model(labeled_volume_batch, unlabeled_volume_batch,
                                                                          prototypes)
            '''
            pred_l1, pred_l2：有标签数据model1和model2 logits空间的预测概率分布；
            pred_u1, pred_u2：无标签数据model1和model2 logits空间的预测概率分布；
            pred_soft_u_rep1, pred_soft_u_rep2：无标签数据model1和model2特征空间的预测概率分布；
            pseudo_labels1, pseudo_labels2：无标签数据model1和model2两个空间相等的伪标签；
            pseudo_logits_cls1，pseudo_logits_rep1，pseudo_logits_cls2，pseudo_logits_rep2：无标签数据两个model和两个空间各自的最大预测概率；
            rep_all: 所有数据特征空间的特征；
            prob_all: 所有数据特征空间的概率分布；
            mul_proto_logits: 所有数据特征空间的概率分布；
            pseudo_labels_cls1, pseudo_labels_cls2: 无标签数据model1和model2 logits空间的伪标签；
            pseudo_labels_rep1，pseudo_labels_rep2: 无标签数据model1和model2特征空间的伪标签；
            consistency1，consistency2: 无标签数据model1和model2两个空间伪标签的一致性计数；
            '''
            
            # 统计0和1的数量
            num_zeros1 = torch.sum(consistency1 == 0).item()
            num_ones1 = torch.sum(consistency1 == 1).item()
            # 统计1占总数的百分比
            one_percentage1 = round(num_ones1 / (num_zeros1 + num_ones1) * 100, 2)
            num_zeros2 = torch.sum(consistency2 == 0).item()
            num_ones2 = torch.sum(consistency2 == 1).item()
            # 统计1占总数的百分比
            one_percentage2 = round(num_ones2 / (num_zeros2 + num_ones2) * 100, 2)
            
            # logging.info(f"iternum: {iter_num}, pseudo_logits_cls1_cls2_mean: {torch.mean(pseudo_logits_cls1)}, {torch.mean(pseudo_logits_cls2)}, origin consis: {one_percentage1:.2f}%, {one_percentage2:.2f}%")
            if iter_num> 100: 
                dsc1.update_pixel_bank(unlabeled_indices, unlabeled_transform_batch, pseudo_labels_cls1, pseudo_labels_rep1,
                                pseudo_logits_cls1, consistency1)   # model1
                dsc2.update_pixel_bank(unlabeled_indices, unlabeled_transform_batch, pseudo_labels_cls2, pseudo_labels_rep2,
                                    pseudo_logits_cls2, consistency2)  # model2
            # logging.info(f"iternum: {iter_num}, prob_mean1_2: {torch.mean(pseudo_logits_cls1).item():.2f}, {torch.mean(pseudo_logits_cls2).item():.2f}")
            logging.info(f"iternum: {iter_num}, prob_mean1_2: {torch.mean(pseudo_logits_cls1).item():.2f}, {torch.mean(pseudo_logits_cls2).item():.2f}, consis_one_percent1_2: {one_percentage1:.2f}%, {one_percentage2:.2f}%")
            
            if iter_num> warm_up:   # 开始计算各个指标+ 分组 + refine 伪标签   
                # ================================样本分组================================           
                # compute and update metrics
                # print('new part')

                count_gaps_lgt1, count_gaps_rep1, consistency_count1 = dsc1.compute_train_dy_metrics( num_classes, unlabeled_transform_batch,unlabeled_indices)
                count_gaps_lgt2, count_gaps_rep2, consistency_count2 = dsc2.compute_train_dy_metrics(num_classes, unlabeled_transform_batch, unlabeled_indices)
                
                # count_gaps_lgt2, count_gaps_rep2, consistency_count2 = count_gaps_lgt2.cuda(), count_gaps_rep2.cuda(), consistency_count2.cuda()
                # compute mask 分组
                # pseudo_logits_cls1 + pseudo_logits_cls2 来算 cg_threshold 1，2
                # count_gaps_lgt1 +count_gaps_lgt2 来算 cg_threshold 1，2
                # consistency_count1 + consistency_count2 的均值来算 dsc_threshold 1，2
                # cg_threshold, dsc_threshold = 0.4 + (0.8 - 0.4) * (iter_num / max_iterations) ** 0.9, 0.4 + (0.8 - 0.4) * (iter_num / max_iterations) ** 0.9   # 改为动态ema阈值
            
                ema_threshold_1.update(pseudo_logits_cls1, count_gaps_lgt1, consistency_count1)
                # print(ema_threshold_1.prob_max_mu_t.shape, ema_threshold_1.count_gap_mu_t.shape, ema_threshold_1.consistency_count_mu_t.shape)
                # easy_mask1 = (pseudo_logits_cls1 >= ema_threshold_1.prob_max_mu_t)  & (count_gaps_lgt1 >= ema_threshold_1.count_gaps_mu_t)  &(consistency_count1 >= ema_threshold_1.consistency_count_mu_t)
                easy_mask1 = (pseudo_logits_cls1 >= ema_threshold_1.prob_max_mu_t) 
                # hard_mask1 = (pseudo_logits_cls1 < ema
                # easy_mask1 = (pseudo_logits_cls1 >= ema_threshold_1.prob_max_mu_t)  & (count_gaps_lgt1 >= ema_threshold_1.count_gaps_mu_t)  
                hard_mask1 = (pseudo_logits_cls1 < ema_threshold_1.prob_max_mu_t)  &(consistency_count1 < ema_threshold_1.consistency_count_mu_t)
                ambiguous_mask1 = ~(easy_mask1 | hard_mask1)
                # logging.info(f"pseudo_logits_cls1_max: {torch.max(pseudo_logits_cls1)}, consistency_count1_max: {torch.max(consistency_count1)}")
                # logging.info(f"pseudo_logits_cls1_min: {torch.min(pseudo_logits_cls1)}, consistency_count1_min: {torch.min(consistency_count1)}")
                # logging.info(f"iternum: {iter_num}, pseudo_logits_cls1_mean: {torch.mean(pseudo_logits_cls1)}, consistency_count1_mean: {torch.mean(consistency_count1)}")
                # logging.info(f"iternum: {iter_num}, consistency_count1_mean: {torch.mean(consistency_count1).item():.2f}")
                
                ema_threshold_2.update(pseudo_logits_cls2, count_gaps_lgt2, consistency_count2)
                # easy_mask2 = (pseudo_logits_cls2 >= ema_threshold_2.prob_max_mu_t)  & (count_gaps_lgt2 >= ema_threshold_2.count_gaps_mu_t)  & (consistency_count2 >= ema_threshold_2.count_gaps_mu_t)
                easy_mask2 = (pseudo_logits_cls2 >= ema_threshold_2.prob_max_mu_t)
                hard_mask2 = (pseudo_logits_cls2 < ema_threshold_2.prob_max_mu_t)  &(consistency_count2 < ema_threshold_2.consistency_count_mu_t)
                # logging.info(f"pseudo_logits_cls2_max: {torch.max(pseudo_logits_cls2)}, consistency_count2_max: {torch.max(consistency_count2)}")
                # logging.info(f"pseudo_logits_cls2_min: {torch.min(pseudo_logits_cls2)}, consistency_count2_min: {torch.min(consistency_count2)}")
                # logging.info(f"iternum: {iter_num}, pseudo_logits_cls2_mean: {torch.mean(pseudo_logits_cls2)}, consistency_count2_mean: {torch.mean(consistency_count2)}")
                logging.info(f"iternum: {iter_num}, consistency_count_mean1_2: {torch.mean(consistency_count1).item():.2f}, {torch.mean(consistency_count2).item():.2f}")
                logging.info(f"iternum: {iter_num}, consistency_count_mu_t_1_2: {ema_threshold_1.consistency_count_mu_t:.4f}, {ema_threshold_2.consistency_count_mu_t:.4f}")
                logging.info(f"iternum: {iter_num}, prob_mean1_2: {torch.mean(pseudo_logits_cls1).item():.2f}, {torch.mean(pseudo_logits_cls2).item():.2f}")
                logging.info(f"iternum: {iter_num}, prob_t_1_2: {ema_threshold_1.prob_max_mu_t:.4f}, {ema_threshold_2.prob_max_mu_t:.4f}")
                # logging.info(f"iternum: {iter_num}, consistency_count2_mean: {torch.mean(consistency_count2).item():.2f}")
                # hard_mask2 = (pseudo_logits_cls2 < ema_threshold_2.prob_max_mu_t)  &(count_gaps_lgt2< ema_threshold_2.count_gaps_mu_t)  &(consistency_count2 < ema_threshold_2.count_gaps_mu_t)
                ambiguous_mask2 = ~(easy_mask2 | hard_mask2)

                # if ema_threshold_1.prob_max_mu_t>0.5:
                #     logging.info('count_gaps_mu_t', ema_threshold_1.count_gaps_mu_t, 'consistency_count_mu_t', ema_threshold_1.consistency_count_mu_t)
                # print('count_gaps_mu_t', ema_threshold_1.count_gaps_mu_t, 'consistency_count_mu_t', ema_threshold_1.consistency_count_mu_t)
                # logging.info(f"consistency_count_mu_t_1: {ema_threshold_1.consistency_count_mu_t:.4f}, consistency_count_mu_t_2: {ema_threshold_2.consistency_count_mu_t:.4f}")

                # 计算每个mask为True的百分比
                easy_mask1_percentage = easy_mask1.float().mean().item() * 100
                hard_mask1_percentage = hard_mask1.float().mean().item() * 100
                ambiguous_mask1_percentage = ambiguous_mask1.float().mean().item() * 100

                easy_mask2_percentage = easy_mask2.float().mean().item() * 100
                hard_mask2_percentage = hard_mask2.float().mean().item() * 100
                ambiguous_mask2_percentage = ambiguous_mask2.float().mean().item() * 100

              
                # ================================针对ambiguous组:refine 两个空间的伪标签================================
                score_lgt1, score_rep1 = count_gaps_lgt1 + pseudo_logits_cls1, count_gaps_rep1 + pseudo_logits_rep1
                # print(count_gaps_lgt1, pseudo_logits_cls1, count_gaps_rep1 , pseudo_logits_rep1)
                alpha1 = (score_lgt1 / (score_lgt1 + score_rep1 + 1e-6) ).unsqueeze(1)   
                # print('alpha1',alpha1)   
                # pred_rep1, pred_rep2      
                
                pred_fusion1 = alpha1 * pred_u1 + (1 - alpha1) * pred_rep1   # 得到两个空间加权后的预测概率分布
                _, pseudo_labels_refine1 = torch.max(torch.softmax(pred_fusion1, dim=1), dim=1) #  置信度map, 伪标签
                # pseudo_labels_ambigu_refine1 = pseudo_labels_fusion1 * ambiguous_mask1  #  仅保留ambigous伪标签

                score_lgt2, score_rep2 = count_gaps_lgt2 + pseudo_logits_cls2, count_gaps_rep2 + pseudo_logits_rep2
                alpha2 = (score_lgt2 / (score_lgt2+ score_rep2+ 1e-6) ).unsqueeze(1)   
                
                pred_fusion2 = alpha2 * pred_u2 + (1 - alpha2) * pred_rep2 
                _, pseudo_labels_refine2 = torch.max(torch.softmax(pred_fusion2, dim=1), dim=1)
                # pseudo_labels_ambigu_refine2 = pseudo_labels_fusion2 * ambiguous_mask2 

                # easy+ ambigu = final refine label

                pseudo_final_labels1 = pseudo_labels1.clone()
                pseudo_final_labels1[easy_mask1] = pseudo_labels1[easy_mask1]
                pseudo_final_labels1[ambiguous_mask1] = pseudo_labels_refine1[ambiguous_mask1].float()
                pseudo_final_labels1[hard_mask1] = -1

                pseudo_final_labels2 = pseudo_labels2.clone()
                pseudo_final_labels2[easy_mask2] = pseudo_labels2[easy_mask2]
                pseudo_final_labels2[ambiguous_mask2] = pseudo_labels_refine2[ambiguous_mask2].float()
                pseudo_final_labels2[hard_mask2] = -1

                # ================================loss 计算================================
                #  model1损失计算
                pred_l_large_soft1 = torch.softmax(pred_l1, dim=1)
                # sup loss
                supervised_loss1 = 0.5 * (criterion['ce_loss'](pred_l1, train_l_label) +
                                        criterion['dice_loss'](pred_l_large_soft1, train_l_label.unsqueeze(1)))
                
                # easy样本 loss现在还是分开记录，方便观察
                # 通过两个空间预测相等的伪标签进行交叉监督，pseudo_labels2表示model2两个空间预测相等的伪标签
                pred_u_large_soft1 = torch.softmax(pred_u1, dim=1)  # pred_u1表示model1，logits空间的预测
                unsup_easy_log_loss1 = criterion['unsup_loss'](pred_u_large_soft1, pseudo_labels2.unsqueeze(1),
                                                    ignore=~easy_mask2)
                unsup_easy_rep_loss1 = criterion['unsup_loss'](pred_soft_u_rep1, pseudo_labels2.unsqueeze(1),
                                                        ignore=~easy_mask2)
                #ambugious 样本_threshold_1.prob_max_mu_t)  &(count_gaps_lgt1 < ema_threshold_1.count_gaps_mu_t)  & (consistency_count1 < ema_threshold_1.consistency_count_mu_t)
                
                unsup_amb_log_loss1 = criterion['unsup_loss'](pred_u_large_soft1, pseudo_labels_refine2.unsqueeze(1),
                                                    ignore=~ambiguous_mask2)
                unsup_amb_rep_loss1 = criterion['unsup_loss'](pred_soft_u_rep1, pseudo_labels_refine2.unsqueeze(1),
                                                        ignore=~ambiguous_mask2)
                
                # model2损失计算
                pred_u_large_soft2 = torch.softmax(pred_u2, dim=1) 
                pred_l_large_soft2 = torch.softmax(pred_l2, dim=1)
                supervised_loss2 = 0.5 * (criterion['ce_loss'](pred_l2, train_l_label) +
                                        criterion['dice_loss'](pred_l_large_soft2, train_l_label.unsqueeze(1)))
                unsup_easy_log_loss2 = criterion['unsup_loss'](pred_u_large_soft2, pseudo_labels1.unsqueeze(1),
                                                    ignore=~easy_mask1)
                unsup_easy_rep_loss2 = criterion['unsup_loss'](pred_soft_u_rep2, pseudo_labels1.unsqueeze(1),
                                                        ignore=~easy_mask1)
                unsup_amb_log_loss2 = criterion['unsup_loss'](pred_u_large_soft2, pseudo_labels_refine1.unsqueeze(1),
                                                    ignore=~ambiguous_mask1)
                unsup_amb_rep_loss2 = criterion['unsup_loss'](pred_soft_u_rep2, pseudo_labels_refine1.unsqueeze(1),
                                                        ignore=~ambiguous_mask1)
                    

                consistency_weight = get_current_consistency_weight(iter_num // 150)

                ##### Contrastive learning #####
                with torch.no_grad():
                    train_u_aug_mask1 = pseudo_logits_cls1.ge(args.weak_threshold).float()  # > 0.7
                    train_u_aug_mask2 = pseudo_logits_cls2.ge(args.weak_threshold).float()  # > 0.7
                    train_u_aug_mask1_2 = pseudo_logits_cls1.ge(0.8).float()
                    train_u_aug_mask2_2 = pseudo_logits_cls2.ge(0.8).float()
                    train_u_aug_mask1_3 = pseudo_logits_cls1.ge(0.9).float()
                    train_u_aug_mask2_3 = pseudo_logits_cls2.ge(0.9).float()
                    train_u_aug_mask1_4 = pseudo_logits_cls1.ge(0.95).float()
                    train_u_aug_mask2_4 = pseudo_logits_cls2.ge(0.95).float()
                    train_u_aug_mask1_5 = pseudo_logits_cls1.ge(0.6).float()
                    train_u_aug_mask2_5 = pseudo_logits_cls2.ge(0.6).float()
                    mask_all = torch.cat(((train_l_label.unsqueeze(1) >= 0).float(), (train_l_label.unsqueeze(1) >= 0).float(), train_u_aug_mask1.unsqueeze(1), train_u_aug_mask2.unsqueeze(1)))
                    mask_all = F.interpolate(mask_all, size=prob_all.shape[2:], mode='nearest')  # (4,1,128,128)
                    mask_all2 = torch.cat(((train_l_label.unsqueeze(1) >= 0).float(),
                                        (train_l_label.unsqueeze(1) >= 0).float(), train_u_aug_mask1_2.unsqueeze(1),
                                        train_u_aug_mask2_2.unsqueeze(1)))
                    mask_all2 = F.interpolate(mask_all2, size=prob_all.shape[2:], mode='nearest')  # (4,1,128,128)
                    mask_all3 = torch.cat(((train_l_label.unsqueeze(1) >= 0).float(),
                                        (train_l_label.unsqueeze(1) >= 0).float(), train_u_aug_mask1_3.unsqueeze(1),
                                        train_u_aug_mask2_3.unsqueeze(1)))
                    mask_all3 = F.interpolate(mask_all3, size=prob_all.shape[2:], mode='nearest')  # (4,1,128,128)
                    mask_all4 = torch.cat(((train_l_label.unsqueeze(1) >= 0).float(),
                                        (train_l_label.unsqueeze(1) >= 0).float(), train_u_aug_mask1_4.unsqueeze(1),
                                        train_u_aug_mask2_4.unsqueeze(1)))
                    mask_all4 = F.interpolate(mask_all4, size=prob_all.shape[2:], mode='nearest')  # (4,1,128,128)
                    mask_all5 = torch.cat(((train_l_label.unsqueeze(1) >= 0).float(),
                                        (train_l_label.unsqueeze(1) >= 0).float(), train_u_aug_mask1_5.unsqueeze(1),
                                        train_u_aug_mask2_5.unsqueeze(1)))
                    mask_all5 = F.interpolate(mask_all5, size=prob_all.shape[2:], mode='nearest')  # (4,1,128,128)
                    label_l = F.interpolate(label_onehot(train_l_label, num_classes), size=prob_all.shape[2:],
                                        mode='nearest')  # 把-1 换成0 ，-1 0 1 2 3 变成 0-4
                    label_u1 = F.interpolate(label_onehot_2(pseudo_final_labels1, num_classes), size=prob_all.shape[2:],
                                            mode='nearest')  
                    label_u2 = F.interpolate(label_onehot_2(pseudo_final_labels2, num_classes), size=prob_all.shape[2:],
                                            mode='nearest')
                    label_u1 = label_u1[:, 1:, :, :]  #  将标签不相等的label 0 排除了
                    label_u2 = label_u2[:, 1:, :, :]
                    label_all = torch.cat((label_l, label_l, label_u1, label_u2))

                contrast_loss = criterion['contrast_loss'](rep_all, label_all, mask_all, mask_all2, mask_all3, mask_all4, mask_all5, prob_all,
                                                       prototypes)  # 这里label_all是混合标签，pred_all是由rep空间产生的概率
                model1_loss = supervised_loss1 + consistency_weight * (
                            unsup_easy_log_loss1 + unsup_easy_rep_loss1+ unsup_amb_log_loss1+ unsup_amb_rep_loss1) + 0.0001 * contrast_loss
                model2_loss = supervised_loss2 + consistency_weight * (
                            unsup_easy_log_loss2 + unsup_easy_rep_loss2+ unsup_amb_log_loss2+ unsup_amb_rep_loss2) + 0.0001 * contrast_loss
                loss = model1_loss + model2_loss
                if iter_num%500==0:
                    dsc1.save_train_dy_metrics('model1')
                    dsc2.save_train_dy_metrics('model2')
                

            else: ## warm up内，正常算
                pred_l_large_soft1 = torch.softmax(pred_l1, dim=1)
                supervised_loss1 = 0.5 * (criterion['ce_loss'](pred_l1, train_l_label) +
                                        criterion['dice_loss'](pred_l_large_soft1, train_l_label.unsqueeze(1)))
                pred_u_large_soft1 = torch.softmax(pred_u1, dim=1)
                unsup_loss1 = criterion['unsup_loss'](pred_u_large_soft1, pseudo_labels2.unsqueeze(1),
                                                    ignore=(pseudo_logits_cls2 < args.strong_threshold))
                unsup_loss_rep1 = criterion['unsup_loss'](pred_soft_u_rep1, pseudo_labels2.unsqueeze(1),
                                                        ignore=(pseudo_logits_cls2 < args.strong_threshold))

                pred_l_large_soft2 = torch.softmax(pred_l2, dim=1)
                supervised_loss2 = 0.5 * (criterion['ce_loss'](pred_l2, train_l_label) +
                                        criterion['dice_loss'](pred_l_large_soft2, train_l_label.unsqueeze(1)))
                pred_u_large_soft2 = torch.softmax(pred_u2, dim=1)
                unsup_loss2 = criterion['unsup_loss'](pred_u_large_soft2, pseudo_labels1.unsqueeze(1),
                                                    ignore=(pseudo_logits_cls1 < args.strong_threshold))
                unsup_loss_rep2 = criterion['unsup_loss'](pred_soft_u_rep2, pseudo_labels1.unsqueeze(1),
                                                        ignore=(pseudo_logits_cls1 < args.strong_threshold))
                consistency_weight = get_current_consistency_weight(iter_num // 150)

                ##### Contrastive learning #####
                with torch.no_grad():
                    train_u_aug_mask1 = pseudo_logits_cls1.ge(args.weak_threshold).float()  # > 0.7
                    train_u_aug_mask2 = pseudo_logits_cls2.ge(args.weak_threshold).float()  # > 0.7
                    train_u_aug_mask1_2 = pseudo_logits_cls1.ge(0.8).float()
                    train_u_aug_mask2_2 = pseudo_logits_cls2.ge(0.8).float()
                    train_u_aug_mask1_3 = pseudo_logits_cls1.ge(0.9).float()
                    train_u_aug_mask2_3 = pseudo_logits_cls2.ge(0.9).float()
                    train_u_aug_mask1_4 = pseudo_logits_cls1.ge(0.95).float()
                    train_u_aug_mask2_4 = pseudo_logits_cls2.ge(0.95).float()
                    train_u_aug_mask1_5 = pseudo_logits_cls1.ge(0.6).float()
                    train_u_aug_mask2_5 = pseudo_logits_cls2.ge(0.6).float()
                    mask_all = torch.cat(((train_l_label.unsqueeze(1) >= 0).float(), (train_l_label.unsqueeze(1) >= 0).float(), train_u_aug_mask1.unsqueeze(1), train_u_aug_mask2.unsqueeze(1)))
                    mask_all = F.interpolate(mask_all, size=prob_all.shape[2:], mode='nearest')  # (4,1,128,128)
                    mask_all2 = torch.cat(((train_l_label.unsqueeze(1) >= 0).float(),
                                        (train_l_label.unsqueeze(1) >= 0).float(), train_u_aug_mask1_2.unsqueeze(1),
                                        train_u_aug_mask2_2.unsqueeze(1)))
                    mask_all2 = F.interpolate(mask_all2, size=prob_all.shape[2:], mode='nearest')  # (4,1,128,128)
                    mask_all3 = torch.cat(((train_l_label.unsqueeze(1) >= 0).float(),
                                        (train_l_label.unsqueeze(1) >= 0).float(), train_u_aug_mask1_3.unsqueeze(1),
                                        train_u_aug_mask2_3.unsqueeze(1)))
                    mask_all3 = F.interpolate(mask_all3, size=prob_all.shape[2:], mode='nearest')  # (4,1,128,128)
                    mask_all4 = torch.cat(((train_l_label.unsqueeze(1) >= 0).float(),
                                        (train_l_label.unsqueeze(1) >= 0).float(), train_u_aug_mask1_4.unsqueeze(1),
                                        train_u_aug_mask2_4.unsqueeze(1)))
                    mask_all4 = F.interpolate(mask_all4, size=prob_all.shape[2:], mode='nearest')  # (4,1,128,128)
                    mask_all5 = torch.cat(((train_l_label.unsqueeze(1) >= 0).float(),
                                        (train_l_label.unsqueeze(1) >= 0).float(), train_u_aug_mask1_5.unsqueeze(1),
                                        train_u_aug_mask2_5.unsqueeze(1)))
                    mask_all5 = F.interpolate(mask_all5, size=prob_all.shape[2:], mode='nearest')  # (4,1,128,128)

                    label_l = F.interpolate(label_onehot(train_l_label, num_classes), size=prob_all.shape[2:],
                                            mode='nearest')  # (2,21,128,128)
                    label_u1 = F.interpolate(label_onehot_2(pseudo_labels1, num_classes), size=prob_all.shape[2:],
                                            mode='nearest')  # (2,22,128,128)： -1+1=0->21+1=22
                    label_u2 = F.interpolate(label_onehot_2(pseudo_labels2, num_classes), size=prob_all.shape[2:],
                                            mode='nearest')
                    label_u1 = label_u1[:, 1:, :, :]  # (2,21,128,128)  将标签不相等的label排除了
                    label_u2 = label_u2[:, 1:, :, :]
                    label_all = torch.cat((label_l, label_l, label_u1, label_u2))

                contrast_loss = criterion['contrast_loss'](rep_all, label_all, mask_all, mask_all2, mask_all3, mask_all4, mask_all5, prob_all,
                                                        prototypes)  # 这里label_all是混合标签，pred_all是由rep空间产生的概率

                model1_loss = supervised_loss1 + consistency_weight * (unsup_loss1 + unsup_loss_rep1) + 0.0001 * contrast_loss
                model2_loss = supervised_loss2 + consistency_weight * (unsup_loss2 + unsup_loss_rep2) + 0.0001 * contrast_loss
                loss = model1_loss + model2_loss
            
            optimizer1.zero_grad()
            optimizer2.zero_grad()
            optimizer3.zero_grad()
            loss.backward()
            optimizer1.step()
            optimizer2.step()
            optimizer3.step()
            lr_scheduler2.step()
            

            lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9
            proj_lr_ = proj_lr * (1.0 - iter_num / max_iterations) ** 0.9
            for param_group in optimizer1.param_groups:
                param_group['lr'] = lr_
            for param_group in optimizer3.param_groups:
                param_group['lr'] = proj_lr_

            writer.add_scalar('train_loss/model1_loss', model1_loss, iter_num)
            writer.add_scalar('train_loss/model1_supervised_loss', supervised_loss1, iter_num)
            
            writer.add_scalar('train_loss/model2_loss', model2_loss, iter_num)
            writer.add_scalar('train_loss/model2_supervised_loss', supervised_loss2, iter_num)
            
            writer.add_scalar('train_loss/contrast_loss', contrast_loss, iter_num)
            if iter_num>warm_up and iter_num % 100 == 0:

                writer.add_scalar('train_loss/model1_unsup_easy_loss', unsup_easy_log_loss1, iter_num)
                writer.add_scalar('train_loss/model1_unsup_amb_loss', unsup_amb_log_loss1, iter_num)
                writer.add_scalar('train_loss/model2_unsup_easy_loss', unsup_easy_log_loss2, iter_num)
                writer.add_scalar('train_loss/model2_unsup_amb_loss', unsup_amb_log_loss2, iter_num)
                writer.add_scalar('train_loss/model2_unsupervised_loss', unsup_loss2, iter_num)
                writer.add_scalar('train_loss/model1_unsupervised_loss', unsup_loss1, iter_num)
                logging.info(
                'iteration %d : model1_suploss: %f, model1_unsup_easy_loss: %f, model1_unsup_amb_loss: %f, unsup_loss_rep1: %f, contrast_loss: %f' %
                (iter_num, supervised_loss1.item(), consistency_weight * unsup_easy_log_loss1.item(),consistency_weight * unsup_amb_log_loss1.item(),
                 consistency_weight *  (unsup_easy_rep_loss1+ unsup_amb_rep_loss1).item(), 0.0001 * contrast_loss.item()))
                logging.info(
                'iteration %d : model2_suploss: %f, model2_unsup_easy_loss: %f, model2_unsup_amb_loss: %f, unsup_loss_rep2: %f, contrast_loss: %f' %
                (iter_num, supervised_loss2.item(), consistency_weight * unsup_easy_log_loss2.item(),consistency_weight * unsup_amb_log_loss2.item(),
                 consistency_weight *  (unsup_easy_rep_loss2+ unsup_amb_rep_loss2).item(), 0.0001 * contrast_loss.item()))
                # logging.info(f"consistency_count_mu_t_1: {ema_threshold_1.consistency_count_mu_t:.4f}, consistency_count_mu_t_2: {ema_threshold_2.consistency_count_mu_t:.4f}")
                # logging.info(f"count_gaps_mu_t_1: {ema_threshold_1.count_gaps_mu_t:.4f}, count_gaps_mu_t_2: {ema_threshold_2.count_gaps_mu_t:.4f}")
                # logging.info(f"conf_1: {ema_threshold_1.prob_max_mu_t:.4f}, conf_2: {ema_threshold_2.prob_max_mu_t:.4f}")
                
                logging.info(f"easy_mask1: {easy_mask1_percentage:.2f}%")
                logging.info(f"hard_mask1: {hard_mask1_percentage:.2f}%")
                logging.info(f"ambiguous_mask1: {ambiguous_mask1_percentage:.2f}%")

                logging.info(f"easy_mask2: {easy_mask2_percentage:.2f}%")
                logging.info(f"hard_mask2: {hard_mask2_percentage:.2f}%")
                logging.info(f"ambiguous_mask2: {ambiguous_mask2_percentage:.2f}%")
            elif iter_num<warm_up:
                writer.add_scalar('train_loss/model2_unsupervised_loss', unsup_loss2, iter_num)
                writer.add_scalar('train_loss/model1_unsupervised_loss', unsup_loss1, iter_num)
                # logging.info(
                # 'iteration %d : model1_suploss: %f, model1_unsup_loss: %f, unsup_loss_rep1: %f, contrast_loss: %f' %
                # (iter_num, supervised_loss1.item(), consistency_weight * unsup_loss1.item(),
                #  consistency_weight * unsup_loss_rep1.item(), 0.0001 * contrast_loss.item()))
                # logging.info(
                # 'iteration %d : model2_suploss: %f, model2_unsup_loss: %f, unsup_loss_rep2: %f, contrast_loss: %f' %
                # (iter_num, supervised_loss2.item(), consistency_weight * unsup_loss2.item(),
                #  consistency_weight * unsup_loss_rep2.item(), 0.0001 * contrast_loss.item()))
                
            iter_num += 1

            # ======================这里更新队列，存储每次迭代的统计指标值================================
            # 这里ulb_idxs存的是图像的信息以及unlabeled_transform_batch是增强的参数
            # 感觉以后可以合并，因为逆增强每张图是一样的


            if iter_num >= max_iterations:
                break

        if iter_num >= 10000 and iter_num % 200 == 0:
            model.model1.eval()
            model.classifier1.eval()
            metric_list = 0.0
            for i_batch, sampled_batch in enumerate(valloader):
                metric_i = test_single_volume(
                    sampled_batch["image"], sampled_batch["label"],
                    model.model1, model.classifier1,
                    classes=num_classes, patch_size=args.patch_size)
                metric_list += np.array(metric_i)
            metric_list = metric_list / len(db_val)
            for class_i in range(num_classes - 1):
                writer.add_scalar('info/model1_val_{}_dice'.format(class_i + 1),
                                  metric_list[class_i, 0], iter_num)
                writer.add_scalar('info/model1_val_{}_hd95'.format(class_i + 1),
                                  metric_list[class_i, 1], iter_num)
            performance1 = np.mean(metric_list, axis=0)[0]
            mean_hd951 = np.mean(metric_list, axis=0)[1]
            writer.add_scalar('info/model1_val_mean_dice', performance1, iter_num)
            writer.add_scalar('info/model1_val_mean_hd95', mean_hd951, iter_num)
            if performance1 > best_performance1:
                best_performance1 = performance1
                save_mode_path = os.path.join(snapshot_path,
                                              'model1_iter_{}_dice_{}.pth'.format(iter_num,
                                                                                  round(best_performance1, 4)))
                save_best = os.path.join(snapshot_path, '{}_best_model1.pth'.format(args.model))
                torch.save(model.model1.state_dict(), save_mode_path)
                torch.save(model.model1.state_dict(), save_best)
                save_mode_path = os.path.join(snapshot_path,
                                              'classifier1_iter_{}_dice_{}.pth'.format(iter_num,
                                                                                       round(best_performance1, 4)))
                save_best = os.path.join(snapshot_path, '{}_best_classifier1.pth'.format(args.model))
                torch.save(model.classifier1.state_dict(), save_mode_path)
                torch.save(model.classifier1.state_dict(), save_best)
                save_mode_path = os.path.join(snapshot_path,
                                              'projector_iter_{}_dice_{}.pth'.format(iter_num,
                                                                                     round(best_performance1, 4)))
                save_best = os.path.join(snapshot_path, '{}_best_projector.pth'.format(args.model))
                torch.save(model.projector.state_dict(), save_mode_path)
                torch.save(model.projector.state_dict(), save_best)
            logging.info(
                'iteration %d : vali_model1_mean_dice : %f vali_model1_mean_hd95 : %f' % (iter_num, performance1,
                                                                                          mean_hd951))
            model.model1.train()
            model.classifier1.train()

            model.model2.eval()
            model.classifier2.eval()
            metric_list = 0.0
            for i_batch, sampled_batch in enumerate(valloader):
                metric_i = test_single_volume(
                    sampled_batch["image"], sampled_batch["label"],
                    model.model2, model.classifier2,
                    classes=num_classes, patch_size=args.patch_size)
                metric_list += np.array(metric_i)
            metric_list = metric_list / len(db_val)
            for class_i in range(num_classes - 1):
                writer.add_scalar('info/model2_val_{}_dice'.format(class_i + 1),
                                  metric_list[class_i, 0], iter_num)
                writer.add_scalar('info/model2_val_{}_hd95'.format(class_i + 1),
                                  metric_list[class_i, 1], iter_num)
            performance2 = np.mean(metric_list, axis=0)[0]
            mean_hd952 = np.mean(metric_list, axis=0)[1]
            writer.add_scalar('info/model2_val_mean_dice', performance2, iter_num)
            writer.add_scalar('info/model2_val_mean_hd95', mean_hd952, iter_num)
            if performance2 > best_performance2:
                best_performance2 = performance2
                save_mode_path = os.path.join(snapshot_path,
                                              'model2_iter_{}_dice_{}.pth'.format(iter_num,
                                                                                  round(best_performance2, 4)))
                save_best = os.path.join(snapshot_path, '{}_best_model2.pth'.format(args.model))
                torch.save(model.model2.state_dict(), save_mode_path)
                torch.save(model.model2.state_dict(), save_best)
                save_mode_path = os.path.join(snapshot_path,
                                              'classifier2_iter_{}_dice_{}.pth'.format(iter_num,
                                                                                       round(best_performance2, 4)))
                save_best = os.path.join(snapshot_path, '{}_best_classifier2.pth'.format(args.model))
                torch.save(model.classifier2.state_dict(), save_mode_path)
                torch.save(model.classifier2.state_dict(), save_best)
            logging.info(
                'iteration %d : vali_model2_mean_dice : %f vali_model2_mean_hd95 : %f' % (iter_num, performance2,
                                                                                          mean_hd952))
            model.model2.train()
            model.classifier2.train()

            if iter_num >= max_iterations:
                break
        if iter_num >= max_iterations:
            iterator.close()
            break
    writer.close()
    dsc1.save_train_dy_metrics('model1')
    dsc2.save_train_dy_metrics('model2')
    return "Training Finished!"


if __name__ == "__main__":
    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    snapshot_path = "../model/{}_{}_labeled/{}".format(args.exp, args.labeled_num, args.model)
    if not os.path.exists(snapshot_path):
        os.makedirs(snapshot_path)
    logging.basicConfig(filename=os.path.join(snapshot_path, "log.txt"),
                        level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s',
                        datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    train(args, snapshot_path)
