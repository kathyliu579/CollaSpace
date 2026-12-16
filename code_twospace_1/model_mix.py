import torch
import torch.nn as nn
import torch.nn.functional as F
from networks.net_factory import net_factory
from networks.vision_transformer import SwinUnet as ViT_seg
from einops import rearrange
import argparse
from config import get_config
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


# ------------------------- Classifier 类 -------------------------
class Classifier(nn.Module):
    def __init__(self, in_dim, out_dim, kernel):
        super(Classifier, self).__init__()
        self.conv1 = nn.Conv2d(in_dim, out_dim, kernel_size=kernel, padding=1)
        nn.init.xavier_normal_(self.conv1.weight)

    def forward(self, x, dropout=True):
        x = self.conv1(x)
        return x

# ------------------------- Projector 类 -------------------------
class Projector(nn.Module):
    def __init__(self, in_dim1, in_dim2, out_dim, downsample=False):
        super(Projector, self).__init__()
        self.in_dim1 = in_dim1  # 16
        self.in_dim2 = in_dim2  # 96
        self.out_dim = out_dim  # 128
        self.downsample = downsample
        self.conv1 = nn.Conv2d(self.in_dim1, 256, kernel_size=1, stride=1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(self.in_dim2, 256, kernel_size=1, stride=1)
        self.conv3 = nn.Conv2d(256, self.out_dim, kernel_size=1, stride=1)

    def forward(self, x1, x2):
        if self.downsample:
            x1 = F.avg_pool2d(x1, kernel_size=2, stride=2)
            x2 = F.avg_pool2d(x2, kernel_size=2, stride=2)
        x1 = self.conv3(self.relu(self.conv1(x1)))
        x2 = self.conv3(self.relu(self.conv2(x2)))
        return x1, x2

# ------------------------- Model_mix 类 -------------------------
class Model_mix(nn.Module):
    '''
    构建模型，包含 unet 与 swin_unet
    '''
    def __init__(self, network, input_chns, num_classes, config, patch_size=(256, 256), temp=0.25):
        super(Model_mix, self).__init__()
        if args.root_path.split('/')[-1] == 'Brats19':
            self.model1 = net_factory(net_type=network, in_chns=4, class_num=num_classes)
        else:
            self.model1 = net_factory(net_type=network, in_chns=input_chns, class_num=num_classes)
        self.model2 = ViT_seg(config, img_size=patch_size, num_classes=num_classes)
        self.model2.load_from(config)
        self.temp = temp
        self.num_classes = num_classes

        self.step = 0
        self.classifier1 = Classifier(in_dim=16, out_dim=num_classes, kernel=3)
        self.classifier2 = Classifier(in_dim=96, out_dim=num_classes, kernel=3)
        self.projector = Projector(in_dim1=16, in_dim2=96, out_dim=128)

    def forward(self, train_l_image, train_u_image, prototypes):
        # --------------------- 对标注数据 ---------------------
        outputs1_all_l = self.model1(train_l_image)
        outputs1_l = outputs1_all_l[3]
        outputs2_all_l = self.model2(train_l_image)
        outputs2_l = outputs2_all_l[3]
        pred_l1 = self.classifier1(outputs1_l)
        rep_l1, rep_l2 = self.projector(outputs1_l, outputs2_l)

        # --------------------- 对未标注数据 ---------------------
        outputs1_all_u = self.model1(train_u_image)
        outputs1_u = outputs1_all_u[3]
        outputs2_all_u = self.model2(train_u_image)
        outputs2_u = outputs2_all_u[3]
        pred_u1 = self.classifier1(outputs1_u)
        rep_u1, rep_u2 = self.projector(outputs1_u, outputs2_u)

        # ----------- 计算rep空间伪标签（两个空间）-----------
        rep_b, rep_dim, rep_w, rep_h = rep_u1.shape
        norm_rep_u = rep_u1.permute(0, 2, 3, 1)
        norm_rep_u = F.normalize(norm_rep_u, dim=-1)
        norm_proto = F.normalize(prototypes, dim=-1)
        norm_rep_u = norm_rep_u.reshape(rep_b * rep_w * rep_h, rep_dim)

        sim_mat = torch.einsum('nd,kmd->nmk', norm_rep_u, norm_proto)
        sim_mat = torch.amax(sim_mat, dim=1)
        sim_mat = nn.LayerNorm(self.num_classes).cuda()(sim_mat)
        sim_mat = rearrange(sim_mat, "(b h w) k -> b k h w", b=rep_u1.shape[0], h=rep_u1.shape[2])
        sim_mat_large_raw = F.interpolate(sim_mat, size=train_u_image.shape[2:], mode='bilinear', align_corners=True)
        pred_rep1 = sim_mat_large_raw
        pred_soft_u_rep1 = F.softmax(sim_mat_large_raw / self.temp, dim=1)
        pseudo_logits_rep1, pseudo_labels_rep1 = torch.max(pred_soft_u_rep1, dim=1)

        # logits空间伪标签计算
        pred_u_large_raw = F.interpolate(pred_u1, size=train_u_image.shape[2:], mode='bilinear', align_corners=True)
        pseudo_logits_cls1, pseudo_labels_cls1 = torch.max(torch.softmax(pred_u_large_raw, dim=1), dim=1)
        label_mask = pseudo_labels_cls1.eq(pseudo_labels_rep1)
        consistency1 = label_mask.float()      # 计算两个空间伪标签一致性计数
        label_mask = (~label_mask).float()
        pseudo_labels1 = pseudo_labels_cls1 - label_mask * self.num_classes
        pseudo_labels1[pseudo_labels1 < 0] = 255
        pseudo_labels1[pseudo_labels1 == 255] = -1

        # --------------------- model2部分 ---------------------
        pred_l2 = self.classifier2(outputs2_l)
        pred_u2 = self.classifier2(outputs2_u)
        rep_b, rep_dim, rep_w, rep_h = rep_u2.shape
        norm_rep_u = rep_u2.permute(0, 2, 3, 1)
        norm_rep_u = F.normalize(norm_rep_u, dim=-1)
        norm_proto = F.normalize(prototypes, dim=-1)
        norm_rep_u = norm_rep_u.reshape(rep_b * rep_w * rep_h, rep_dim)
        sim_mat = torch.einsum('nd,kmd->nmk', norm_rep_u, norm_proto)
        sim_mat = torch.amax(sim_mat, dim=1)
        sim_mat = rearrange(sim_mat, "(b h w) k -> b k h w", b=rep_u2.shape[0], h=rep_u2.shape[2])
        sim_mat_large_raw = F.interpolate(sim_mat, size=train_u_image.shape[2:], mode='bilinear', align_corners=True)
        pred_rep2 = sim_mat_large_raw
        pred_soft_u_rep2 = F.softmax(sim_mat_large_raw / self.temp, dim=1)
        pseudo_logits_rep2, pseudo_labels_rep2 = torch.max(pred_soft_u_rep2, dim=1)

        pred_u_large_raw = F.interpolate(pred_u2, size=train_u_image.shape[2:], mode='bilinear', align_corners=True)
        pseudo_logits_cls2, pseudo_labels_cls2 = torch.max(torch.softmax(pred_u_large_raw, dim=1), dim=1)
        label_mask = pseudo_labels_cls2.eq(pseudo_labels_rep2)
        consistency2 = label_mask.float()  # 计算两个空间伪标签一致性计数
        label_mask = (~label_mask).float()
        pseudo_labels2 = pseudo_labels_cls2 - label_mask * self.num_classes
        pseudo_labels2[pseudo_labels2 < 0] = 255
        pseudo_labels2[pseudo_labels2 == 255] = -1

        # --------------------- 计算prob_all ---------------------
        rep_all = torch.cat((rep_l1, rep_l2, rep_u1, rep_u2), dim=0)
        rep_all_b, rep_dim, rep_w, rep_h = rep_all.shape
        norm_rep_all = rep_all.permute(0, 2, 3, 1)
        norm_rep_all = F.normalize(norm_rep_all, dim=-1)
        norm_rep_all = norm_rep_all.reshape(rep_all_b * rep_w * rep_h, rep_dim)
        mul_proto_logits = torch.einsum('nd,kmd->nmk', norm_rep_all, norm_proto)
        prob_all = torch.amax(mul_proto_logits, dim=1)
        prob_all = nn.LayerNorm(self.num_classes).cuda()(prob_all)
        prob_all = prob_all.reshape(rep_all_b, rep_w, rep_h, self.num_classes).permute(0, 3, 1, 2)
        prob_all = F.softmax(prob_all / self.temp, dim=1)

        return (pred_l1, pred_u1, pred_l2, pred_u2, pred_rep1, pred_rep2, pred_soft_u_rep1, pred_soft_u_rep2,
                pseudo_labels1, pseudo_logits_cls1, pseudo_logits_rep1,
                pseudo_labels2, pseudo_logits_cls2, pseudo_logits_rep2,
                rep_all, prob_all, mul_proto_logits,
                pseudo_labels_cls1, pseudo_labels_rep1, pseudo_labels_cls1, pseudo_labels_rep2, consistency1, consistency2) # 这里在末尾加了返回两个空间伪标签
