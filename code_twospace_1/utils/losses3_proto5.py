"""
单原型，原型更新方式是通过：取类中大于某个阈值像素特征值的平均
多原型：
这里有个想法：换成多原型，这里的阈值就可以取多个，每个对应一个原型。
比如分别大于0.6, 0.7, 0.8, 0.9, 0.95，这里就对应5个原型
后面可以根据自定义的原型数量来修改
"""

import torch
from torch.nn import functional as F
import numpy as np
import torch.nn as nn
from torch.autograd import Variable


class Attention_Threshold_Loss(nn.Module):
    def __init__(self, strong_threshold):
        super(Attention_Threshold_Loss, self).__init__()
        self.strong_threshold = strong_threshold

    def forward(self, pred: torch.Tensor, pseudo_label: torch.Tensor, logits: torch.Tensor):
        batch_size = pred.shape[0]
        valid_mask = (pseudo_label >= 0).float()  # only count valid pixels (class)   # 跑的时候查看下weighting维度
        weighting = logits.view(batch_size, -1).ge(self.strong_threshold).sum(-1) / (
            valid_mask.view(batch_size, -1).sum(-1))  # May be nan if the whole target is masked in cutout
        # self.tmp_valid_num = logits.ge(self.strong_threshold).view(logits.shape[0], -1).float().sum(-1).mean(0)
        # weight represent the proportion of valid pixels in this batch
        loss = F.cross_entropy(pred, pseudo_label, reduction='none', ignore_index=-1)  # pixel-wise   # 这里重点看一下为负数情况
        weighted_loss = torch.mean(torch.masked_select(weighting[:, None, None] * loss, loss > 0))
        # weight torch.size([4]) -> weight[:, None, None] torch.size([4, 1, 1]) for broadcast to multiply the weight to the corresponding class
        # torch.masked_select to select loss > 0 only leaved

        return weighted_loss


class Contrast_Loss(nn.Module):
    def __init__(self, num_queries, num_negatives, temp=0.5, mean=False, strong_threshold=0.97, alpha=0.99):
        super(Contrast_Loss, self).__init__()
        self.temp = temp
        self.mean = mean
        self.num_queries = num_queries  # 256
        self.num_negatives = num_negatives  # 512
        self.strong_threshold = strong_threshold
        self.alpha = alpha

    def forward(self, rep, label, mask, mask2, mask3, mask4, mask5, prob, prototypes):
        # we gather all representations (mu and sigma) cross mutiple GPUs during this progress
        # rep_prt = concat_all_gather(rep)  # For protoype computing on all cards (w/o gradients)   # (4,256,128,128)
        batch_size, num_feat, rep_w, rep_h = rep.shape  # 4, 256, 128, 128
        num_segments = label.shape[1]  # 21
        valid_pixel_all = label * mask  # (4,21,128,128)  only high confidence
        valid_pixel_all2 = label * mask2
        valid_pixel_all3 = label * mask3
        valid_pixel_all4 = label * mask4
        valid_pixel_all5 = label * mask5
        # valid_pixel_all_prt = concat_all_gather(valid_pixel_all)  # For protoype computing on all cards

        # Permute representation for indexing" [batch, rep_h, rep_w, feat_num]

        rep = rep.permute(0, 2, 3, 1)  # (4,128,128,256)
        # rep_prt = rep_prt.permute(0, 2, 3, 1)  # (4,128,128,256)

        rep_all_list = []
        rep_hard_list = []
        num_list = []  # the valid pixels nums of every class
        proto_rep_list = []

        for i in range(num_segments):  # 21
            valid_pixel = valid_pixel_all[:, i]  # (4,128,128)   the valid pixels of current class
            valid_pixel2 = valid_pixel_all2[:, i]
            valid_pixel3 = valid_pixel_all3[:, i]
            valid_pixel4 = valid_pixel_all4[:, i]
            valid_pixel5 = valid_pixel_all5[:, i]
            # valid_pixel_gather = valid_pixel_all_prt[:, i]  # (4,128,128)
            if valid_pixel.sum() == 0 or valid_pixel2.sum() == 0 or valid_pixel3.sum() == 0 or valid_pixel4.sum() == 0 or valid_pixel5.sum() == 0:
                continue
            prob_seg = prob[:, i, :, :]  # (4,128,128)  the probability of current class  # rep. prob
            # ------------------------------------ prob_seg：student rep prob;   valid_pixel: teacher classifier prob  ------------------------------
            rep_mask_hard = (prob_seg < self.strong_threshold) * valid_pixel.bool()  # Only on single card  # (4,128,128)
            #  (prob_seg < self.strong_threshold) 这一步是为了取离原型较远的anchor，有助于hard样本学习
            # Prototype computing on all cards
            with torch.no_grad():
                proto_rep_ = torch.mean((rep[valid_pixel.bool()]), dim=0,
                                        keepdim=True)  # (4*128*128,256) -> (8056,256) -> (1,256)
                proto_rep_2 = torch.mean((rep[valid_pixel2.bool()]), dim=0, keepdim=True)
                proto_rep_3 = torch.mean((rep[valid_pixel3.bool()]), dim=0, keepdim=True)
                proto_rep_4 = torch.mean((rep[valid_pixel4.bool()]), dim=0, keepdim=True)
                proto_rep_5 = torch.mean((rep[valid_pixel5.bool()]), dim=0, keepdim=True)
                proto_rep_ = torch.cat((proto_rep_, proto_rep_2, proto_rep_3, proto_rep_4, proto_rep_5), dim=0)
                # if (prototypes[i].sum() == torch.tensor(0.0)):  # initializing the prototype
                #     proto_rep_list.append(proto_rep_)
                #     prototypes[i] = proto_rep_
                # else:
                #     # Update gloal prototype
                #     prototypes[i] = self.alpha * prototypes[i] + (1 - self.alpha) * proto_rep_
                #     proto_rep_list.append(prototypes[i].unsqueeze(0))
                if (prototypes[i].sum() == torch.tensor(0.0)):  # initializing the prototype   # prototypes: (c,k,dim)
                    proto_rep_list.append(proto_rep_.unsqueeze(0))   # (k,256)
                    # proto_rep_list.append(proto_rep_)
                    prototypes[i, ...] = proto_rep_
                else:
                    # Update gloal prototype
                    prototypes[i, ...] = self.alpha * prototypes[i, ...] + (1 - self.alpha) * proto_rep_
                    proto_rep_list.append(prototypes[i].unsqueeze(0))

            rep_all_list.append(rep[valid_pixel.bool()])
            rep_hard_list.append(rep[rep_mask_hard])
            num_list.append(int(valid_pixel.sum().item()))

        # Compute Probabilistic Representation Contrastive Loss
        if (len(num_list) <= 1):  # in some rare cases, a small mini-batch only contain 1 or no semantic class
            return torch.tensor(0.0) + 0 * rep.sum()  # A trick for avoiding data leakage in DDP training
        else:
            contrast_loss = torch.tensor(0.0)
            proto_rep = torch.cat(proto_rep_list)  # [c]
            proto_rep = torch.mean(proto_rep, dim=1).squeeze(1)   # 这里多原型变为单原型用于后面算每个类原型之间的相似性
            valid_num = len(num_list)
            seg_len = torch.arange(valid_num)

            for i in range(valid_num):
                if len(rep_hard_list[i]) > 0:
                    # Random Sampling anchor representations
                    sample_idx = torch.randint(len(rep_hard_list[i]), size=(self.num_queries,))
                    anchor_rep = rep_hard_list[i][sample_idx]
                else:
                    continue
                with torch.no_grad():
                    # Select negatives
                    id_mask = torch.cat(([seg_len[i:], seg_len[: i]]))   # [i, not i]
                    proto_sim = torch.cosine_similarity(proto_rep[id_mask[0]].unsqueeze(0), proto_rep[id_mask[1:]],
                                                        dim=1)  # 当前类原型与其他类原型的相似性
                    proto_prob = torch.softmax(proto_sim / self.temp, dim=0)
                    negative_dist = torch.distributions.categorical.Categorical(probs=proto_prob)
                    samp_class = negative_dist.sample(sample_shape=[self.num_queries, self.num_negatives])  # 依当前类与其他类原型的概率采样，其它类与当前类越相似采样越多
                    samp_num = torch.stack([(samp_class == c).sum(1) for c in range(len(proto_prob))],
                                           dim=1)  # (256, len(valid_num)-1) # 计算每个类别在采样结果中出现的次数
                    negative_num_list = num_list[i + 1:] + num_list[: i]  # the valid pixel nums of not current class
                    negative_index = negative_index_sampler(samp_num, negative_num_list)
                    negative_rep_all = torch.cat(
                        rep_all_list[i + 1:] + rep_all_list[: i])  # the valid pixel rep of not current class
                    negative_rep = negative_rep_all[negative_index].reshape(self.num_queries, self.num_negatives,
                                                                            num_feat)  # (256,512,256)
                    positive_rep = proto_rep[i].unsqueeze(0).unsqueeze(0).repeat(self.num_queries, 1, 1)  # (256,1,256)
                    all_rep = torch.cat((positive_rep, negative_rep), dim=1)

                logits = torch.cosine_similarity(anchor_rep.unsqueeze(1), all_rep, dim=2)
                contrast_loss = contrast_loss + F.cross_entropy(logits / self.temp,
                                                                torch.zeros(self.num_queries).long().cuda())

            return contrast_loss / valid_num


def negative_index_sampler(samp_num, seg_num_list):
    negative_index = []
    for i in range(samp_num.shape[0]):
        for j in range(samp_num.shape[1]):
            negative_index += np.random.randint(low=sum(seg_num_list[: j]),
                                                high=sum(seg_num_list[: j + 1]),
                                                size=int(samp_num[i, j])).tolist()

    return negative_index


class DiceLoss(nn.Module):
    def __init__(self, n_classes):
        super(DiceLoss, self).__init__()
        self.n_classes = n_classes

    # def _one_hot_encoder(self, input_tensor):
    #     tensor_list = []
    #     for i in range(self.n_classes):
    #         temp_prob = input_tensor == i * torch.ones_like(input_tensor)
    #         tensor_list.append(temp_prob)
    #     output_tensor = torch.cat(tensor_list, dim=1)
    #     return output_tensor.float()

    def _label_onehot_2(self, input_tensor):   # ignore -1
        '''
        inputs is class label
        return one_hot label
        dim will be increasee
        '''
        input_tensor = input_tensor.squeeze(1)
        batch_size, image_h, image_w = input_tensor.shape
        inputs = input_tensor + 1
        outputs = torch.zeros([batch_size, (self.n_classes + 1), image_h, image_w]).to(inputs.device)
        inputs = inputs.to(torch.int64)
        return outputs.scatter_(1, inputs.unsqueeze(1), 1.0)
    def _dice_loss(self, score, target, ignore):
        target = target.float()
        smooth = 1e-5
        intersect = torch.sum(score[ignore != 1] * target[ignore != 1])   # 大于阈值部分
        y_sum = torch.sum(target[ignore != 1] * target[ignore != 1])
        z_sum = torch.sum(score[ignore != 1] * score[ignore != 1])
        loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
        loss = 1 - loss
        return loss

    def forward(self, inputs, target, weight=None, softmax=False, ignore=None):
        if softmax:
            inputs = torch.softmax(inputs, dim=1)
        target = self._label_onehot_2(target)
        target = target[:, 1:, :, :]
        if weight is None:
            weight = [1] * self.n_classes
        assert inputs.size() == target.size(), 'predict & target shape do not match'
        class_wise_dice = []
        loss = 0.0
        for i in range(0, self.n_classes):
            dice = self._dice_loss(inputs[:, i], target[:, i], ignore)
            class_wise_dice.append(1.0 - dice.item())
            loss += dice * weight[i]
        return loss / self.n_classes


# no ignore -1
class DiceLoss_Label(nn.Module):
    def __init__(self, n_classes):
        super(DiceLoss_Label, self).__init__()
        self.n_classes = n_classes

    def _one_hot_encoder(self, input_tensor):
        tensor_list = []
        for i in range(self.n_classes):
            temp_prob = input_tensor == i * torch.ones_like(input_tensor)
            tensor_list.append(temp_prob)
        output_tensor = torch.cat(tensor_list, dim=1)
        return output_tensor.float()

    def _dice_loss(self, score, target, ignore):
        target = target.float()
        smooth = 1e-5
        intersect = torch.sum(score[ignore != 1] * target[ignore != 1])
        y_sum = torch.sum(target[ignore != 1] * target[ignore != 1])
        z_sum = torch.sum(score[ignore != 1] * score[ignore != 1])
        loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
        loss = 1 - loss
        return loss

    def forward(self, inputs, target, weight=None, softmax=False, ignore=None):
        if softmax:
            inputs = torch.softmax(inputs, dim=1)
        target = self._one_hot_encoder(target)
        if weight is None:
            weight = [1] * self.n_classes
        assert inputs.size() == target.size(), 'predict & target shape do not match'
        class_wise_dice = []
        loss = 0.0
        for i in range(0, self.n_classes):
            dice = self._dice_loss(inputs[:, i], target[:, i], ignore)
            class_wise_dice.append(1.0 - dice.item())
            loss += dice * weight[i]
        return loss / self.n_classes

### no ignore
# class DiceLoss(nn.Module):
#     def __init__(self, n_classes):
#         super(DiceLoss, self).__init__()
#         self.n_classes = n_classes
#
#     def _one_hot_encoder(self, input_tensor):
#         tensor_list = []
#         for i in range(self.n_classes):
#             temp_prob = input_tensor == i * torch.ones_like(input_tensor)
#             tensor_list.append(temp_prob)
#         output_tensor = torch.cat(tensor_list, dim=1)
#         return output_tensor.float()
#
#     def _dice_loss(self, score, target):
#         target = target.float()
#         smooth = 1e-5
#         intersect = torch.sum(score * target)
#         y_sum = torch.sum(target * target)
#         z_sum = torch.sum(score * score)
#         loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
#         loss = 1 - loss
#         return loss
#
#     def forward(self, inputs, target, weight=None, softmax=False):
#         if softmax:
#             inputs = torch.softmax(inputs, dim=1)
#         target = self._one_hot_encoder(target)
#         if weight is None:
#             weight = [1] * self.n_classes
#         assert inputs.size() == target.size(), 'predict & target shape do not match'
#         class_wise_dice = []
#         loss = 0.0
#         for i in range(0, self.n_classes):
#             dice = self._dice_loss(inputs[:, i], target[:, i])
#             class_wise_dice.append(1.0 - dice.item())
#             loss += dice * weight[i]
#         return loss / self.n_classes