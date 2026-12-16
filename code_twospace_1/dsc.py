import torch
import torch.nn.functional as F
import argparse
from config import get_config
import os
from scipy import ndimage
import numpy as np
import torchvision.transforms.functional as tvf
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
parser.add_argument('--num_prototype', type=int, default=2, help='number of prototype of each class')
args = parser.parse_args()
config = get_config(args)



@torch.no_grad()
def inverse_transform_4maps_gpu(
    transform_batch,         # (B,4) => [dummy_scale, angle_deg, flip_axis, rot90_val]
    pseudo_labels_cls1,      # (B,H,W)
    pseudo_labels_rep1,      # (B,H,W)
    pseudo_logits_cls1,      # (B,H,W)
    consistency              # (B,H,W)
):
    """
    目标: 与 CPU ndimage.rotate(..., order=0, reshape=False, angle=+angle) 对齐
    翻转 & rot90 顺序与 CPU 版保持: 先旋转 -> 再翻转 -> 最后 rot90(-k).
    """
    device = pseudo_labels_cls1.device
    B, H, W = pseudo_labels_cls1.shape
    all_maps_rot = torch.empty((B, 3, H, W), dtype=torch.float16, device=device)
    # 直接赋值，避免 cat 的内存重分配
    all_maps_rot[:, 0] = pseudo_labels_cls1
    all_maps_rot[:, 1] = pseudo_labels_rep1
    all_maps_rot[:, 2] = consistency
    # 1) angles_deg, flip_axes, rot90_vals
    angles_deg  = transform_batch[:, 1].int() 
    flip_axes   = transform_batch[:, 2].long()
    rot90_vals  = transform_batch[:, 3].long()
    
    all_maps_rot = F.interpolate(all_maps_rot, scale_factor=0.5, mode='nearest')
    pseudo_logits_cls1 = pseudo_logits_cls1.unsqueeze(1)
    pseudo_logits_cls1 = F.interpolate(pseudo_logits_cls1, scale_factor=0.5, mode='bilinear', align_corners=False)
    
    for i in range(B):
        all_maps_rot[i] = tvf.rotate(all_maps_rot[i], -angles_deg[i].item())
        pseudo_logits_cls1[i] = tvf.rotate(pseudo_logits_cls1[i], -angles_deg[i].item())
         
        a_val = flip_axes[i].item()
        if a_val == 0:  # vertical => flip dim=1
            all_maps_rot[i] = torch.flip(all_maps_rot[i], dims=[1])
            pseudo_logits_cls1[i] = torch.flip(pseudo_logits_cls1[i], dims=[1])
        elif a_val == 1: # horizontal => flip dim=2
            all_maps_rot[i] = torch.flip(all_maps_rot[i], dims=[2])
            pseudo_logits_cls1[i] = torch.flip(pseudo_logits_cls1[i], dims=[2])
            # 255 => pass
        k_val = rot90_vals[i].item()
        if k_val != 0:
            all_maps_rot[i] = torch.rot90(all_maps_rot[i],
                                          k=(4 - k_val),
                                          dims=[1,2])
            pseudo_logits_cls1[i]= torch.rot90(pseudo_logits_cls1[i],
                                          k=(4 - k_val),
                                          dims=[1,2])
    all_maps_rot =  all_maps_rot.round().to(torch.uint8).to('cpu', non_blocking=True)
    out_cls1   = all_maps_rot[:,0].clamp_(0,255)
    out_rep1   = all_maps_rot[:,1].clamp_(0,255)
    out_logit  = pseudo_logits_cls1.squeeze(1).to(torch.float16).to('cpu', non_blocking=True)
    out_consis = all_maps_rot[:,2].clamp_(0,1)
    #     all_maps_rot =  all_maps_rot.round().to(torch.uint8)
    # out_cls1   = all_maps_rot[:,0].clamp_(0,255)
    # out_rep1   = all_maps_rot[:,1].clamp_(0,255)
    # out_logit  = pseudo_logits_cls1.squeeze(1).to(torch.float16)
    # out_consis = all_maps_rot[:,2].clamp_(0,1)

    return out_cls1, out_rep1, out_logit, out_consis


@torch.no_grad()
def transform_3maps_gpu(
    transform_batch,         # (B,4) => [dummy_scale, angle_deg, flip_axis, rot90_val]
    count_gaps_lgt, count_gaps_rep, consistency_count 
):
    """
    目标: 与 CPU ndimage.rotate(..., order=0, reshape=False, angle=+angle) 对齐
    翻转 & rot90 顺序与 CPU 版保持: 先旋转 -> 再翻转 -> 最后 rot90(-k).
    """
    device = count_gaps_lgt.device
    B, H, W = count_gaps_lgt.shape
    all_maps_rot = torch.empty((B, 3, H, W), dtype=count_gaps_lgt.dtype, device=device)
    # 直接赋值，避免 cat 的内存重分配
    all_maps_rot[:, 0] = count_gaps_lgt
    all_maps_rot[:, 1] = count_gaps_rep
    all_maps_rot[:, 2] = consistency_count
    # 1) angles_deg, flip_axes, rot90_vals
    angles_deg  = transform_batch[:, 1].int() 
    flip_axes   = transform_batch[:, 2].long()
    rot90_vals  = transform_batch[:, 3].long()

    for i in range(B):
        # 先进行 90 度旋转
        k_val = rot90_vals[i].item()
        if k_val != 0:
            all_maps_rot[i] = torch.rot90(all_maps_rot[i],
                                        k=k_val,
                                        dims=[1, 2])
        # 然后恢复翻转操作
        a_val = flip_axes[i].item()
        if a_val == 0:  # vertical => flip dim=1
            all_maps_rot[i] = torch.flip(all_maps_rot[i], dims=[1])
        elif a_val == 1: # horizontal => flip dim=2
            all_maps_rot[i] = torch.flip(all_maps_rot[i], dims=[2])
        
        # 最后进行旋转操作
        all_maps_rot[i] = tvf.rotate(all_maps_rot[i], angles_deg[i].item())
            
        all_maps_rot =  all_maps_rot.round().clamp_(0,1).to(torch.float16)
    return all_maps_rot[:, 0], all_maps_rot[:, 1], all_maps_rot[:,2]


# ------------------------- DSC 类 -------------------------
class DSC:
    def __init__(self, num_data, height, width, queue_size, model_dir):
        self.num_data = num_data  # 未标注样本数
        self.image_height = height
        self.image_width = width
        self.queue_size = queue_size
        self.model_dir = model_dir

        # 初始化队列：存储每个像素的最大预测概率、伪标签以及一致性（二值）
        # num_data表示整个训练集中无标签图片的总数，queue_size记录像素在每个epoch的值
        # 初始化num_data数，每个epoch新增一次列的值，这里要check下不同epoch下像素的索引位置是否会被shuffle，检查dataset那里
        # check后发现，数据增强那里存在对图片的随机翻转和旋转，这样像素的索引位置可能会随着epoch而变化

         # **修改：所有张量存放到 CPU**
        self.queue_max_probs_lgt = torch.zeros((num_data, height, width, queue_size), dtype=torch.float16).cpu()
        self.queue_pseudo_labels_lgt = torch.zeros((num_data, height, width, queue_size), dtype=torch.float16).cpu()
        self.queue_pseudo_labels_rep = torch.zeros((num_data, height, width, queue_size), dtype=torch.float16).cpu()
        self.queue_consistency = torch.zeros((num_data, height, width, queue_size), dtype=torch.float16).cpu()
        self.queue_ptr = torch.zeros((num_data), dtype=torch.long).cpu()

        # self.queue_max_probs_lgt = torch.zeros((num_data, height, width, queue_size)).cuda()
        # self.queue_pseudo_labels_lgt = torch.zeros((num_data, height, width, queue_size), dtype=torch.long).cuda()
        # self.queue_pseudo_labels_rep = torch.zeros((num_data, height, width, queue_size), dtype=torch.long).cuda()
        # self.queue_consistency = torch.zeros((num_data, height, width, queue_size)).cuda()   # 先存着，但也可以通过上面两行计算得到
        # # 初始化用于跟踪每个样本在队列中的当前写入位置的指针
        # self.queue_ptr = torch.zeros((num_data, height, width), dtype=torch.long).cuda()#04526326.0.

        # 下面是存放每个图 的 均值
        self.confidence_lgt = {}
        self.variability_lgt = {}
        self.count_gap_lgt = {}
        self.count_gap_rep = {}
        self.consistency_count = {}

    @torch.no_grad()
    def update_pixel_bank(self, ulb_idxs, unlabeled_transform_batch, pseudo_label_lgt, pseudo_label_rep, y_max_probs, consistency):
        """
        更新指定未标注样本中每个像素的队列。
        """
        # 这里要反增强，像素要回到原图的坐标系。方案：计算逆变换索引（和wacv一样，以免错误），然后直接索引增强后的 max_probs map 等四个参数
        # 改了名字，逆增强后的， 
        
        out_cls1, out_rep1, out_logit, out_consis = inverse_transform_4maps_gpu(unlabeled_transform_batch,pseudo_label_lgt, pseudo_label_rep, y_max_probs, consistency)
        
        # out_cls1, out_rep1, out_logit, out_consis = pseudo_label_lgt.to(torch.uint8).cpu(), pseudo_label_rep.to(torch.uint8).cpu(), y_max_probs.to(torch.float16).cpu(), consistency.to(torch.uint8).cpu()

        # 更新队列
        ulb_idxs = ulb_idxs.long()  # [tensor(951), tensor(832), tensor(191), tensor(219)]
        
        self.queue_pseudo_labels_lgt[ulb_idxs, :, :, self.queue_ptr[ulb_idxs]] = out_cls1.to(torch.float16)
        self.queue_pseudo_labels_rep[ulb_idxs, :, :, self.queue_ptr[ulb_idxs]] = out_rep1.to(torch.float16)
        self.queue_max_probs_lgt[ulb_idxs, :, :, self.queue_ptr[ulb_idxs]] = out_logit
        self.queue_consistency[ulb_idxs, :, :, self.queue_ptr[ulb_idxs]] = out_consis.to(torch.float16)
        # 更新指针
        self.queue_ptr[ulb_idxs] = (self.queue_ptr[ulb_idxs] + 1) % self.queue_size
        

    @torch.no_grad()
    def compute_pixel_count_gap(self, valid_counts, valid_mask, num_classes, ulb_idxs=None):  
        if ulb_idxs is not None:
            pseudo_labels_queue_lgt = self.queue_pseudo_labels_lgt[ulb_idxs].to("cuda")
            pseudo_labels_queue_rep = self.queue_pseudo_labels_rep[ulb_idxs].to("cuda")
            
        else:
            pseudo_labels_queue_lgt = self.queue_pseudo_labels_lgt.to("cuda")
            pseudo_labels_queue_rep = self.queue_pseudo_labels_rep.to("cuda")

       
        B, H, W, Q = pseudo_labels_queue_lgt.shape

        counts_lgt = torch.zeros((B, H, W, num_classes), dtype=torch.float16, device="cuda")
        counts_rep = torch.zeros((B, H, W, num_classes), dtype=torch.float16, device="cuda")

        for c in range(num_classes):
            counts_lgt[..., c] = ((pseudo_labels_queue_lgt == c) & valid_mask).sum(dim=3)
            counts_rep[..., c] = ((pseudo_labels_queue_rep == c) & valid_mask).sum(dim=3)

        top2_counts_lgt, _ = counts_lgt.topk(2, dim=-1)
        count_gaps_lgt = top2_counts_lgt[..., 0] - top2_counts_lgt[..., 1]

        top2_counts_rep, _ = counts_rep.topk(2, dim=-1)
        count_gaps_rep = top2_counts_rep[..., 0] - top2_counts_rep[..., 1]

        valid_counts_safe = valid_counts.clamp(min=1)
        gap_ratio_lgt = count_gaps_lgt.float() / valid_counts_safe
        gap_ratio_rep = count_gaps_rep.float() / valid_counts_safe

        gap_ratio_lgt[valid_counts == 0] = 0
        gap_ratio_rep[valid_counts == 0] = 0

        return gap_ratio_lgt, gap_ratio_rep


    @torch.no_grad()
    def compute_consistency_count(self, valid_counts, ulb_idxs=None):
        if ulb_idxs is not None:
            consistency_queue = self.queue_consistency[ulb_idxs].to("cuda")
        else:
            consistency_queue = self.queue_consistency.to("cuda")

        valid_counts_safe = valid_counts.clamp(min=1)
        sum_consistency = torch.sum(consistency_queue, dim=3)
        consistency = sum_consistency / valid_counts_safe
        consistency[valid_counts == 0] = 0
        return consistency
    


    @torch.no_grad()
    def compute_train_dy_metrics(self, num_classes,transform_batch =None, ulb_idxs=None):
        if ulb_idxs is not None:
            max_probs_queue = self.queue_max_probs_lgt[ulb_idxs].to("cuda")
            ulb_idxs_list = ulb_idxs.to('cpu', non_blocking=True).tolist()
        else:
            max_probs_queue = self.queue_max_probs_lgt.to("cuda")
            ulb_idxs_list = list(range(self.num_data))

        
        valid_mask = max_probs_queue > 0
        valid_counts = valid_mask.sum(dim=3).float()

        masked_probs = max_probs_queue * valid_mask.float()
        conf = masked_probs.sum(dim=3) / valid_counts.clamp(min=1)
        mean_sq = (masked_probs ** 2).sum(dim=3) / valid_counts.clamp(min=1)
        var = (mean_sq - conf ** 2).clamp(min=0).sqrt()

        count_gaps_lgt, count_gaps_rep = self.compute_pixel_count_gap(valid_counts, valid_mask, num_classes, ulb_idxs)
        consistency_count = self.compute_consistency_count(valid_counts, ulb_idxs)
        has_nan = torch.isnan(consistency_count).any()

        for i, guid in enumerate(ulb_idxs_list):  # 到目前为止，都是回到坐标系的，点
            for i, guid in enumerate(ulb_idxs_list):
                # 将每个对应的张量移动到 CPU
                self.confidence_lgt[guid] = conf[i].to('cpu', non_blocking=True)
                self.variability_lgt[guid] = var[i].to('cpu', non_blocking=True)
                self.count_gap_lgt[guid] = count_gaps_lgt[i].to('cpu', non_blocking=True)
                self.count_gap_rep[guid] = count_gaps_rep[i].to('cpu', non_blocking=True)
                self.consistency_count[guid] = consistency_count[i].to('cpu', non_blocking=True)

                # print(f"confidence_lgt device: {self.confidence_lgt[guid].device}")
                # quit()
                # self.variability_lgt[guid] = var[i]
                # self.count_gap_lgt[guid] = count_gaps_lgt[i]
                # self.count_gap_rep[guid] = count_gaps_rep[i]
                # self.consistency_count[guid] = consistency_count[i]
        # has_nan = torch.isnan(consistency_count).any()

        # if has_nan:
        #     print("consistency_count contains NaN values.")
        # else:
        #     print("consistency_count does not contain NaN values.")
        # 这里要返回当前的batch了，要做顺增强回去 （这三个已经是0-1的分数了）
        if ulb_idxs is not None:
            count_gaps_lgt, count_gaps_rep, consistency_count  = transform_3maps_gpu(transform_batch, count_gaps_lgt, count_gaps_rep, consistency_count )
        # 假设 consistency_count 是你的 tensor
        
        count_gaps_lgt = F.interpolate(count_gaps_lgt.unsqueeze(1), scale_factor=2, mode='bilinear', align_corners=False)  
        count_gaps_rep =  F.interpolate(consistency_count.unsqueeze(1), scale_factor=2, mode='nearest')
        consistency_count =  F.interpolate(consistency_count.unsqueeze(1), scale_factor=2, mode='nearest')


        
        return count_gaps_lgt.squeeze(1), count_gaps_rep.squeeze(1), consistency_count.squeeze(1)

    @torch.no_grad()
    def save_train_dy_metrics(self, name):
        # _ = self.compute_train_dy_metrics(num_classes,ulb_idxs)  # 确保指标是最新的
        train_dy_metrics = []

        # def tensor2list(t): return t.detach().cpu().tolist()
        def tensor2list(t): return t.tolist()

        for idx, guid in enumerate(self.confidence_lgt):
            if idx == 50:
                break  # 跳出循环，只存前30个guid

            train_dy_metrics.append({
                'guid': guid,
                'confidence': tensor2list(self.confidence_lgt[guid]),
                'variability': tensor2list(self.variability_lgt[guid]),
                'count_gap_lgt': tensor2list(self.count_gap_lgt[guid]),
                'count_gap_rep': tensor2list(self.count_gap_rep[guid]),
                'consistency_count': tensor2list(self.consistency_count[guid])
            })

        train_dy_filename = os.path.join(self.model_dir, name+"dsc_metrics.jsonl")
        with open(train_dy_filename, 'w') as f:
            for item in train_dy_metrics:
                f.write(str(item) + "\n")
