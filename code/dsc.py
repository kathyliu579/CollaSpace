"""Per-pixel history queues and temporal reliability statistics."""

import argparse
import os

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as tvf
from config import get_config

parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str, default='../data/ACDC', help='Name of Experiment')
parser.add_argument('--exp', type=str, default='ACDC/baseline_cts_right', help='experiment_name')
parser.add_argument('--model', type=str, default='unet', help='model_name')
parser.add_argument(
    '--max_iterations', type=int, default=30000, help='maximum epoch number to train'
)
parser.add_argument('--batch_size', type=int, default=4, help='batch_size per gpu')
parser.add_argument(
    '--deterministic', type=int, default=1, help='whether use deterministic training'
)
parser.add_argument(
    '--base_lr', type=float, default=0.01, help='segmentation network learning rate'
)
parser.add_argument(
    '--patch_size', type=list, default=[224, 224], help='patch size of network input'
)
parser.add_argument('--seed', type=int, default=1337, help='random seed')
parser.add_argument('--num_classes', type=int, default=4, help='output channel of network')
parser.add_argument(
    '--cfg',
    type=str,
    default="../code/configs/swin_tiny_patch4_window7_224_lite.yaml",
    help='path to config file',
)
parser.add_argument(
    "--opts", help="Modify config options by adding 'KEY VALUE' pairs.", default=None, nargs='+'
)
parser.add_argument(
    '--zip', action='store_true', help='use zipped dataset instead of folder dataset'
)
parser.add_argument(
    '--cache-mode',
    type=str,
    default='part',
    choices=['no', 'full', 'part'],
    help='no: no cache, full: cache all data, part: sharding the dataset into nonoverlapping pieces and only cache one piece',
)
parser.add_argument('--resume', help='resume from checkpoint')
parser.add_argument('--accumulation-steps', type=int, help="gradient accumulation steps")
parser.add_argument(
    '--use-checkpoint',
    action='store_true',
    help="whether to use gradient checkpointing to save memory",
)
parser.add_argument(
    '--amp-opt-level',
    type=str,
    default='O1',
    choices=['O0', 'O1', 'O2'],
    help='mixed precision opt level, if O0, no amp is used',
)
parser.add_argument('--tag', help='tag of experiment')
parser.add_argument('--eval', action='store_true', help='Perform evaluation only')
parser.add_argument('--throughput', action='store_true', help='Test throughput only')

parser.add_argument('--labeled_bs', type=int, default=2, help='labeled_batch_size per gpu')
parser.add_argument('--labeled_num', type=int, default=7, help='labeled data')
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
parser.add_argument(
    '--num_prototype', type=int, default=2, help='number of prototype of each class'
)
args = parser.parse_args()
config = get_config(args)


@torch.no_grad()
def inverse_transform_4maps_gpu(
    transform_batch, pseudo_labels_cls1, pseudo_labels_rep1, pseudo_logits_cls1, consistency
):
    """Undo spatial augmentation before storing maps at half resolution."""
    device = pseudo_labels_cls1.device
    B, H, W = pseudo_labels_cls1.shape
    all_maps_rot = torch.empty((B, 3, H, W), dtype=torch.float16, device=device)
    all_maps_rot[:, 0] = pseudo_labels_cls1
    all_maps_rot[:, 1] = pseudo_labels_rep1
    all_maps_rot[:, 2] = consistency
    angles_deg = transform_batch[:, 1].int()
    flip_axes = transform_batch[:, 2].long()
    rot90_vals = transform_batch[:, 3].long()

    all_maps_rot = F.interpolate(all_maps_rot, scale_factor=0.5, mode='nearest')
    pseudo_logits_cls1 = pseudo_logits_cls1.unsqueeze(1)
    pseudo_logits_cls1 = F.interpolate(
        pseudo_logits_cls1, scale_factor=0.5, mode='bilinear', align_corners=False
    )

    for i in range(B):
        all_maps_rot[i] = tvf.rotate(all_maps_rot[i], -angles_deg[i].item())
        pseudo_logits_cls1[i] = tvf.rotate(pseudo_logits_cls1[i], -angles_deg[i].item())

        a_val = flip_axes[i].item()
        if a_val == 0:
            all_maps_rot[i] = torch.flip(all_maps_rot[i], dims=[1])
            pseudo_logits_cls1[i] = torch.flip(pseudo_logits_cls1[i], dims=[1])
        elif a_val == 1:
            all_maps_rot[i] = torch.flip(all_maps_rot[i], dims=[2])
            pseudo_logits_cls1[i] = torch.flip(pseudo_logits_cls1[i], dims=[2])
        k_val = rot90_vals[i].item()
        if k_val != 0:
            all_maps_rot[i] = torch.rot90(all_maps_rot[i], k=(4 - k_val), dims=[1, 2])
            pseudo_logits_cls1[i] = torch.rot90(pseudo_logits_cls1[i], k=(4 - k_val), dims=[1, 2])
    all_maps_rot = all_maps_rot.round().to(torch.uint8).to('cpu', non_blocking=True)
    out_cls1 = all_maps_rot[:, 0].clamp_(0, 255)
    out_rep1 = all_maps_rot[:, 1].clamp_(0, 255)
    out_logit = pseudo_logits_cls1.squeeze(1).to(torch.float16).to('cpu', non_blocking=True)
    out_consis = all_maps_rot[:, 2].clamp_(0, 1)

    return out_cls1, out_rep1, out_logit, out_consis


@torch.no_grad()
def transform_3maps_gpu(transform_batch, count_gaps_lgt, count_gaps_rep, consistency_count):
    """Apply the current spatial augmentation to the stored reliability maps."""
    device = count_gaps_lgt.device
    B, H, W = count_gaps_lgt.shape
    all_maps_rot = torch.empty((B, 3, H, W), dtype=count_gaps_lgt.dtype, device=device)
    all_maps_rot[:, 0] = count_gaps_lgt
    all_maps_rot[:, 1] = count_gaps_rep
    all_maps_rot[:, 2] = consistency_count
    angles_deg = transform_batch[:, 1].int()
    flip_axes = transform_batch[:, 2].long()
    rot90_vals = transform_batch[:, 3].long()

    for i in range(B):
        k_val = rot90_vals[i].item()
        if k_val != 0:
            all_maps_rot[i] = torch.rot90(all_maps_rot[i], k=k_val, dims=[1, 2])
        a_val = flip_axes[i].item()
        if a_val == 0:
            all_maps_rot[i] = torch.flip(all_maps_rot[i], dims=[1])
        elif a_val == 1:
            all_maps_rot[i] = torch.flip(all_maps_rot[i], dims=[2])

        all_maps_rot[i] = tvf.rotate(all_maps_rot[i], angles_deg[i].item())

        all_maps_rot = all_maps_rot.round().clamp_(0, 1).to(torch.float16)
    return all_maps_rot[:, 0], all_maps_rot[:, 1], all_maps_rot[:, 2]


class DSC:
    def __init__(self, num_data, height, width, queue_size, model_dir):
        self.num_data = num_data
        self.image_height = height
        self.image_width = width
        self.queue_size = queue_size
        self.model_dir = model_dir

        # Keep the full history on CPU; move only the current batch to the GPU.
        self.queue_max_probs_lgt = torch.zeros(
            (num_data, height, width, queue_size), dtype=torch.float16
        ).cpu()
        self.queue_pseudo_labels_lgt = torch.zeros(
            (num_data, height, width, queue_size), dtype=torch.float16
        ).cpu()
        self.queue_pseudo_labels_rep = torch.zeros(
            (num_data, height, width, queue_size), dtype=torch.float16
        ).cpu()
        self.queue_consistency = torch.zeros(
            (num_data, height, width, queue_size), dtype=torch.float16
        ).cpu()
        self.queue_ptr = torch.zeros((num_data), dtype=torch.long).cpu()

        self.confidence_lgt = {}
        self.variability_lgt = {}
        self.count_gap_lgt = {}
        self.count_gap_rep = {}
        self.consistency_count = {}

    @torch.no_grad()
    def update_pixel_bank(
        self,
        ulb_idxs,
        unlabeled_transform_batch,
        pseudo_label_lgt,
        pseudo_label_rep,
        y_max_probs,
        consistency,
    ):
        """Append predictions in original image coordinates to each sample's queue."""

        out_cls1, out_rep1, out_logit, out_consis = inverse_transform_4maps_gpu(
            unlabeled_transform_batch, pseudo_label_lgt, pseudo_label_rep, y_max_probs, consistency
        )

        ulb_idxs = ulb_idxs.long()

        self.queue_pseudo_labels_lgt[ulb_idxs, :, :, self.queue_ptr[ulb_idxs]] = out_cls1.to(
            torch.float16
        )
        self.queue_pseudo_labels_rep[ulb_idxs, :, :, self.queue_ptr[ulb_idxs]] = out_rep1.to(
            torch.float16
        )
        self.queue_max_probs_lgt[ulb_idxs, :, :, self.queue_ptr[ulb_idxs]] = out_logit
        self.queue_consistency[ulb_idxs, :, :, self.queue_ptr[ulb_idxs]] = out_consis.to(
            torch.float16
        )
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
    def compute_train_dy_metrics(self, num_classes, transform_batch=None, ulb_idxs=None):
        if ulb_idxs is not None:
            max_probs_queue = self.queue_max_probs_lgt[ulb_idxs].to("cuda")
            ulb_idxs_list = ulb_idxs.to('cpu', non_blocking=True).tolist()
        else:
            max_probs_queue = self.queue_max_probs_lgt.to("cuda")
            ulb_idxs_list = list(range(self.num_data))

        # Zero confidence marks an unused history slot.
        valid_mask = max_probs_queue > 0
        valid_counts = valid_mask.sum(dim=3).float()

        masked_probs = max_probs_queue * valid_mask.float()
        conf = masked_probs.sum(dim=3) / valid_counts.clamp(min=1)
        mean_sq = (masked_probs**2).sum(dim=3) / valid_counts.clamp(min=1)
        var = (mean_sq - conf**2).clamp(min=0).sqrt()

        count_gaps_lgt, count_gaps_rep = self.compute_pixel_count_gap(
            valid_counts, valid_mask, num_classes, ulb_idxs
        )
        consistency_count = self.compute_consistency_count(valid_counts, ulb_idxs)

        for i, guid in enumerate(ulb_idxs_list):
            for i, guid in enumerate(ulb_idxs_list):
                self.confidence_lgt[guid] = conf[i].to('cpu', non_blocking=True)
                self.variability_lgt[guid] = var[i].to('cpu', non_blocking=True)
                self.count_gap_lgt[guid] = count_gaps_lgt[i].to('cpu', non_blocking=True)
                self.count_gap_rep[guid] = count_gaps_rep[i].to('cpu', non_blocking=True)
                self.consistency_count[guid] = consistency_count[i].to('cpu', non_blocking=True)

        if ulb_idxs is not None:
            count_gaps_lgt, count_gaps_rep, consistency_count = transform_3maps_gpu(
                transform_batch, count_gaps_lgt, count_gaps_rep, consistency_count
            )

        count_gaps_lgt = F.interpolate(
            count_gaps_lgt.unsqueeze(1), scale_factor=2, mode='bilinear', align_corners=False
        )
        count_gaps_rep = F.interpolate(
            consistency_count.unsqueeze(1), scale_factor=2, mode='nearest'
        )
        consistency_count = F.interpolate(
            consistency_count.unsqueeze(1), scale_factor=2, mode='nearest'
        )

        return count_gaps_lgt.squeeze(1), count_gaps_rep.squeeze(1), consistency_count.squeeze(1)

    @torch.no_grad()
    def save_train_dy_metrics(self, name):
        train_dy_metrics = []

        def tensor2list(t):
            return t.tolist()

        for idx, guid in enumerate(self.confidence_lgt):
            if idx == 50:
                break

            train_dy_metrics.append(
                {
                    'guid': guid,
                    'confidence': tensor2list(self.confidence_lgt[guid]),
                    'variability': tensor2list(self.variability_lgt[guid]),
                    'count_gap_lgt': tensor2list(self.count_gap_lgt[guid]),
                    'count_gap_rep': tensor2list(self.count_gap_rep[guid]),
                    'consistency_count': tensor2list(self.consistency_count[guid]),
                }
            )

        train_dy_filename = os.path.join(self.model_dir, name + "dsc_metrics.jsonl")
        with open(train_dy_filename, 'w') as f:
            for item in train_dy_metrics:
                f.write(str(item) + "\n")
