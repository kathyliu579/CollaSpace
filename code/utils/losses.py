"""Segmentation and contrastive losses with confidence-based prototypes."""

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F


class Attention_Threshold_Loss(nn.Module):
    def __init__(self, strong_threshold):
        super(Attention_Threshold_Loss, self).__init__()
        self.strong_threshold = strong_threshold

    def forward(self, pred: torch.Tensor, pseudo_label: torch.Tensor, logits: torch.Tensor):
        batch_size = pred.shape[0]
        valid_mask = (pseudo_label >= 0).float()
        weighting = logits.view(batch_size, -1).ge(self.strong_threshold).sum(-1) / (
            valid_mask.view(batch_size, -1).sum(-1)
        )
        loss = F.cross_entropy(pred, pseudo_label, reduction='none', ignore_index=-1)
        weighted_loss = torch.mean(torch.masked_select(weighting[:, None, None] * loss, loss > 0))

        return weighted_loss


class Contrast_Loss(nn.Module):
    def __init__(
        self, num_queries, num_negatives, temp=0.5, mean=False, strong_threshold=0.97, alpha=0.99
    ):
        super(Contrast_Loss, self).__init__()
        self.temp = temp
        self.mean = mean
        self.num_queries = num_queries
        self.num_negatives = num_negatives
        self.strong_threshold = strong_threshold
        self.alpha = alpha

    def forward(self, rep, label, mask, mask2, mask3, mask4, mask5, prob, prototypes):
        batch_size, num_feat, rep_w, rep_h = rep.shape
        num_segments = label.shape[1]
        valid_pixel_all = label * mask
        valid_pixel_all2 = label * mask2
        valid_pixel_all3 = label * mask3
        valid_pixel_all4 = label * mask4
        valid_pixel_all5 = label * mask5

        rep = rep.permute(0, 2, 3, 1)

        rep_all_list = []
        rep_hard_list = []
        num_list = []
        proto_rep_list = []

        for i in range(num_segments):
            valid_pixel = valid_pixel_all[:, i]
            valid_pixel2 = valid_pixel_all2[:, i]
            valid_pixel3 = valid_pixel_all3[:, i]
            valid_pixel4 = valid_pixel_all4[:, i]
            valid_pixel5 = valid_pixel_all5[:, i]
            if (
                valid_pixel.sum() == 0
                or valid_pixel2.sum() == 0
                or valid_pixel3.sum() == 0
                or valid_pixel4.sum() == 0
                or valid_pixel5.sum() == 0
            ):
                continue
            prob_seg = prob[:, i, :, :]
            rep_mask_hard = (prob_seg < self.strong_threshold) * valid_pixel.bool()
            # Each confidence group contributes one prototype for the current class.
            with torch.no_grad():
                proto_rep_ = torch.mean((rep[valid_pixel.bool()]), dim=0, keepdim=True)
                proto_rep_2 = torch.mean((rep[valid_pixel2.bool()]), dim=0, keepdim=True)
                proto_rep_3 = torch.mean((rep[valid_pixel3.bool()]), dim=0, keepdim=True)
                proto_rep_4 = torch.mean((rep[valid_pixel4.bool()]), dim=0, keepdim=True)
                proto_rep_5 = torch.mean((rep[valid_pixel5.bool()]), dim=0, keepdim=True)
                proto_rep_ = torch.cat(
                    (proto_rep_, proto_rep_2, proto_rep_3, proto_rep_4, proto_rep_5), dim=0
                )
                if prototypes[i].sum() == torch.tensor(0.0):
                    proto_rep_list.append(proto_rep_.unsqueeze(0))
                    prototypes[i, ...] = proto_rep_
                else:
                    # Update the global prototypes with exponential moving averages.
                    prototypes[i, ...] = (
                        self.alpha * prototypes[i, ...] + (1 - self.alpha) * proto_rep_
                    )
                    proto_rep_list.append(prototypes[i].unsqueeze(0))

            rep_all_list.append(rep[valid_pixel.bool()])
            rep_hard_list.append(rep[rep_mask_hard])
            num_list.append(int(valid_pixel.sum().item()))

        if len(num_list) <= 1:
            return torch.tensor(0.0) + 0 * rep.sum()
        else:
            contrast_loss = torch.tensor(0.0)
            proto_rep = torch.cat(proto_rep_list)
            proto_rep = torch.mean(proto_rep, dim=1).squeeze(1)
            valid_num = len(num_list)
            seg_len = torch.arange(valid_num)

            for i in range(valid_num):
                if len(rep_hard_list[i]) > 0:
                    sample_idx = torch.randint(len(rep_hard_list[i]), size=(self.num_queries,))
                    anchor_rep = rep_hard_list[i][sample_idx]
                else:
                    continue
                with torch.no_grad():
                    id_mask = torch.cat(([seg_len[i:], seg_len[:i]]))
                    proto_sim = torch.cosine_similarity(
                        proto_rep[id_mask[0]].unsqueeze(0), proto_rep[id_mask[1:]], dim=1
                    )
                    proto_prob = torch.softmax(proto_sim / self.temp, dim=0)
                    # Sample more negatives from classes with similar prototypes.
                    negative_dist = torch.distributions.categorical.Categorical(probs=proto_prob)
                    samp_class = negative_dist.sample(
                        sample_shape=[self.num_queries, self.num_negatives]
                    )
                    samp_num = torch.stack(
                        [(samp_class == c).sum(1) for c in range(len(proto_prob))], dim=1
                    )
                    negative_num_list = num_list[i + 1 :] + num_list[:i]
                    negative_index = negative_index_sampler(samp_num, negative_num_list)
                    negative_rep_all = torch.cat(rep_all_list[i + 1 :] + rep_all_list[:i])
                    negative_rep = negative_rep_all[negative_index].reshape(
                        self.num_queries, self.num_negatives, num_feat
                    )
                    positive_rep = (
                        proto_rep[i].unsqueeze(0).unsqueeze(0).repeat(self.num_queries, 1, 1)
                    )
                    all_rep = torch.cat((positive_rep, negative_rep), dim=1)

                logits = torch.cosine_similarity(anchor_rep.unsqueeze(1), all_rep, dim=2)
                contrast_loss = contrast_loss + F.cross_entropy(
                    logits / self.temp, torch.zeros(self.num_queries).long().cuda()
                )

            return contrast_loss / valid_num


def negative_index_sampler(samp_num, seg_num_list):
    negative_index = []
    for i in range(samp_num.shape[0]):
        for j in range(samp_num.shape[1]):
            negative_index += np.random.randint(
                low=sum(seg_num_list[:j]),
                high=sum(seg_num_list[: j + 1]),
                size=int(samp_num[i, j]),
            ).tolist()

    return negative_index


class DiceLoss(nn.Module):
    def __init__(self, n_classes):
        super(DiceLoss, self).__init__()
        self.n_classes = n_classes

    def _label_onehot_2(self, input_tensor):
        """Encode labels with an extra channel for the ignored label -1."""
        input_tensor = input_tensor.squeeze(1)
        batch_size, image_h, image_w = input_tensor.shape
        inputs = input_tensor + 1
        outputs = torch.zeros([batch_size, (self.n_classes + 1), image_h, image_w]).to(
            inputs.device
        )
        inputs = inputs.to(torch.int64)
        return outputs.scatter_(1, inputs.unsqueeze(1), 1.0)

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
