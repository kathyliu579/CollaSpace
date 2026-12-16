import argparse
import os
import shutil
import torch.nn as nn
import logging
import shutil
import sys
import h5py
import nibabel as nib
import numpy as np
import SimpleITK as sitk
import torch
from medpy import metric
from scipy.ndimage import zoom
from scipy.ndimage.interpolation import zoom
from tqdm import tqdm
from networks.vision_transformer import SwinUnet as ViT_seg
from config import get_config

# from networks.efficientunet import UNet
from networks.net_factory import net_factory

parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str,
                    default='../data/ACDC', help='Name of Experiment')
parser.add_argument('--exp', type=str,
                    default='ACDC/new', help='experiment_name')
# parser.add_argument('--root_path', type=str,
#                     default='../data/Synapse', help='Name of Experiment')
# parser.add_argument('--root_path', type=str,
#                     default='../data/Synapse', help='Name of Experiment')
# parser.add_argument(
#     '--cfg', type=str, default="../code/configs/swin_tiny_patch4_window7_224_lite.yaml", help='path to config file', )
parser.add_argument('--model', type=str,
                    default='unet', help='model_name')
parser.add_argument('--num_classes', type=int,  default=4,
                    help='output channel of network')
parser.add_argument('--labeled_num', type=int, default=3,
                    help='labeled data')
parser.add_argument('--max_iterations', type=int,
                    default=40000, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int, default=14,
                    help='batch_size per gpu')
parser.add_argument('--deterministic', type=int, default=1,
                    help='whether use deterministic training')
parser.add_argument('--base_lr', type=float, default=0.0001,
                    help='segmentation network learning rate')
parser.add_argument('--patch_size', type=list, default=[224, 224],
                    help='patch size of network input')
parser.add_argument('--seed', type=int, default=1337, help='random seed')
parser.add_argument(
    '--cfg', type=str, default="../code_twospace_1/configs/swin_tiny_patch4_window7_224_lite.yaml", help='path to config file')
parser.add_argument(
    "--opts",
    help="Modify config options by adding 'KEY VALUE' pairs. ",
    default=None,
    nargs='+',
)
parser.add_argument('--zip', action='store_true',
                    help='use zipped dataset instead of folder dataset')
parser.add_argument('--cache-mode', type=str, default='part', choices=['no', 'full', 'part'],
                    help='no: no cache, '
                         'full: cache all data, '
                         'part: sharding                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  the dataset into nonoverlapping pieces and only cache one piece')
parser.add_argument('--resume', help='resume from checkpoint')
parser.add_argument('--accumulation-steps', type=int,
                    help="gradient accumulation steps")
parser.add_argument('--use-checkpoint', action='store_true',
                    help="whether to use gradient checkpointing to save memory")
parser.add_argument('--amp-opt-level', type=str, default='O1', choices=['O0', 'O1', 'O2'],
                    help='mixed precision opt level, if O0, no amp is used')
parser.add_argument('--tag', help='tag of experiment')
parser.add_argument('--eval', action='store_true',
                    help='Perform evaluation only')
parser.add_argument('--throughput', action='store_true',
                    help='Test throughput only')

# label and unlabel
parser.add_argument('--labeled_bs', type=int, default=7,
                    help='labeled_batch_size per gpu')
# costs
parser.add_argument('--ema_decay', type=float, default=0.99, help='ema_decay')
parser.add_argument('--consistency_type', type=str,
                    default="mse", help='consistency_type')
parser.add_argument('--consistency', type=float,
                    default=0.1, help='consistency')
parser.add_argument('--consistency_rampup', type=float,
                    default=200.0, help='consistency_rampup')


class Classifier(nn.Module):
    def __init__(self, in_dim, out_dim, kernel):
        super(Classifier, self).__init__()
        self.conv1 = nn.Conv2d(in_dim, out_dim, kernel_size=kernel, padding=1)
        #  init my layers
        nn.init.xavier_normal_(self.conv1.weight)

    def forward(self, x, dropout=True):
        x = self.conv1(x)
        return x


def calculate_metric_percase(pred, gt):
    pred[pred > 0] = 1
    gt[gt > 0] = 1
    dice = metric.binary.dc(pred, gt)
    if pred.sum() > 0:
        if np.sum(gt) == 0:  # 检查 gt 是否为空
            hd95 = 0
            asd = 0
        else:
            hd95 = metric.binary.hd95(pred, gt)
            asd = metric.binary.asd(pred, gt)
        return dice, hd95, asd
    else:
        return dice, 0, 0


def test_single_volume(case, net1, classifier1, net2, classifier2, test_save_path, FLAGS):
    if data_name == 'ACDC':
        h5f = h5py.File(FLAGS.root_path + "/data/{}.h5".format(case), 'r')  # ACDC
        image = h5f['image'][:]
        label = h5f['label'][:]
    elif data_name == 'Synapse':
        h5f = h5py.File(FLAGS.root_path + "/test_vol_h5/{}.npy.h5".format(case), 'r')  # Synapse
        # h5f = np.load(FLAGS.root_path + "/test_vol_npz/{}.npy.npz".format(case))
        image = h5f['image'][:]
        label = h5f['label'][:]
        # Rotate the arrays 90 degrees clockwise
        image = np.rot90(image, k=1, axes=(1, 2))          # for regis
        label = np.rot90(label, k=1, axes=(1, 2))
    prediction = np.zeros_like(label)

    for ind in range(image.shape[0]):
        slice = image[ind, :, :]
        x, y = slice.shape[0], slice.shape[1]
        slice = zoom(slice, (224 / x, 224 / y), order=0)
        input = torch.from_numpy(slice).unsqueeze(
            0).unsqueeze(0).float().cuda()
        net1.eval()
        net2.eval()
        with torch.no_grad():
            if FLAGS.model == "unet_urds":
                out_main1, _, _, _ = net1(input)
                out_main2, _, _, _ = net2(input)
            else:
                out_main1 = net1(input)
                out_main2 = net2(input)


            avg = (classifier1(out_main1[3]) + classifier2(out_main2[3])) / 2
            softmax_avg = torch.softmax(avg, dim=1)
            _, out = torch.max(softmax_avg, dim=1)

            out = out.squeeze(0).cpu().detach().numpy()
            pred = zoom(out, (x / 224, y / 224), order=0)
            prediction[ind] = pred

    metric_list = []   # [(,), (,),.....]
    for i in range(1, FLAGS.num_classes):
        metric_list.append(calculate_metric_percase(
            prediction == i, label == i))

    first_dices = []
    second_hd95s = []
    third_asds = []
    for first_val, second_val, third_val in metric_list:   # [( , ), ( , )...]
        first_dices.append(first_val)
        second_hd95s.append(second_val)
        third_asds.append(third_val)
    mean_dice = np.mean(metric_list, axis=0)[0]
    mean_hd95 = np.mean(metric_list, axis=0)[1]
    mean_asd = np.mean(metric_list, axis=0)[2]

    img_itk = sitk.GetImageFromArray(image.astype(np.float32))
    img_itk.SetSpacing((1, 1, 10))
    prd_itk = sitk.GetImageFromArray(prediction.astype(np.float32))
    prd_itk.SetSpacing((1, 1, 10))
    lab_itk = sitk.GetImageFromArray(label.astype(np.float32))
    lab_itk.SetSpacing((1, 1, 10))
    sitk.WriteImage(prd_itk, test_save_path + case + "_pred.nii.gz")
    sitk.WriteImage(img_itk, test_save_path + case + "_img.nii.gz")
    sitk.WriteImage(lab_itk, test_save_path + case + "_gt.nii.gz")

    return first_dices, second_hd95s, third_asds, mean_dice, mean_hd95, mean_asd, prediction, label


def Inference(FLAGS):
    if data_name == 'ACDC':
        with open(FLAGS.root_path + '/test.list', 'r') as f:
            image_list = f.readlines()
    elif data_name == 'Synapse':
        with open(FLAGS.root_path + '/test_vol.txt', 'r') as f:
            image_list = f.readlines()
    image_list = sorted([item.replace('\n', '').split(".")[0]
                         for item in image_list])
    test_save_path = "../model/{}_{}/{}_predictions_mean/".format(
        FLAGS.exp, FLAGS.labeled_num, FLAGS.model)
    if os.path.exists(test_save_path):
        shutil.rmtree(test_save_path)
    os.makedirs(test_save_path)

    net1 = net_factory(net_type=FLAGS.model, in_chns=1,
                      class_num=FLAGS.num_classes)
    classifier1 = Classifier(in_dim=16, out_dim=FLAGS.num_classes, kernel=3).cuda()

    save_mode_path1 = os.path.join(
        snapshot_path, '{}_best_model1.pth'.format('unet'))
    save_classifier_path1 = os.path.join(
        snapshot_path, '{}_best_classifier1.pth'.format('unet'))
    net1.load_state_dict(torch.load(save_mode_path1))
    classifier1.load_state_dict(torch.load(save_classifier_path1))
    print("init weight from {}".format(save_mode_path1))
    net1.eval()
    classifier1.eval()

    net2 = ViT_seg(config, img_size=FLAGS.patch_size,
                     num_classes=FLAGS.num_classes).cuda()

    classifier2 = Classifier(in_dim=96, out_dim=FLAGS.num_classes, kernel=3).cuda()

    save_mode_path = os.path.join(
        snapshot_path, '{}_best_model2.pth'.format('unet'))
    save_classifier_path = os.path.join(
        snapshot_path, '{}_best_classifier2.pth'.format('unet'))
    net2.load_state_dict(torch.load(save_mode_path))
    classifier2.load_state_dict(torch.load(save_classifier_path))
    print("init weight from {}".format(save_mode_path))
    net2.eval()
    classifier2.eval()

    total_dice = 0
    total_hd95 = 0
    total_asd = 0
    pred_class_val = np.array([])
    true_class_val = np.array([])
    each_dices = [0 for _ in range(1, FLAGS.num_classes)]
    each_hds = [0 for _ in range(1, FLAGS.num_classes)]
    for case in tqdm(image_list):
        first_dices, second_hd95s, third_asds, mean_dice, mean_hd95, mean_asd, pred_class_part_val, gt = test_single_volume(
            case, net1, classifier1, net2, classifier2, test_save_path, FLAGS)
        total_dice += mean_dice
        total_hd95 += mean_hd95
        total_asd += mean_asd

        pred_class_val = np.append(pred_class_val, pred_class_part_val)
        true_class_val = np.append(true_class_val, gt)
        each_dices = [each_dices[j] + first_dices[j] for j in range(len(each_dices))]
        each_hds = [each_hds[j] + second_hd95s[j] for j in range(len(each_hds))]

        logging.info('info/Synapse_unet_{}_each_class_dice：{}'.format(case, first_dices))
        logging.info('info/Synapse_unet_{}_each_class_hd95：{}'.format(case, second_hd95s))
        logging.info('info/Synapse_unet_{}_each_class_asd：{}'.format(case, third_asds))
        logging.info('info/Synapse_unet_test_{}_mean_dice：{}'.format(case, mean_dice))
        logging.info('info/Synapse_unet_test_{}_mean_hd95：{}'.format(case, mean_hd95))
        logging.info('info/Synapse_unet_test_{}_mean_asd：{}'.format(case, mean_asd))

    each_dice = [x / len(image_list) for x in each_dices]
    each_hd = [x / len(image_list) for x in each_hds]
    total_mean_dice = total_dice / len(image_list)
    total_mean_hd95 = total_hd95 / len(image_list)
    total_mean_asd = total_asd / len(image_list)
    logging.info('info/Synapse_unet_test_total_mean_each_dice：{}'.format(each_dice))   # 'rv', 'myo', 'lv'
    logging.info('info/Synapse_unet_test_total_mean_each_hd：{}'.format(each_hd))
    logging.info('info/Synapse_unet_test_total_mean_dice：{}'.format(total_mean_dice))
    logging.info('info/Synapse_unet_test_total_mean_hd95：{}'.format(total_mean_hd95))
    logging.info('info/Synapse_unet_test_total_mean_asd：{}'.format(total_mean_asd))


if __name__ == '__main__':
    FLAGS = parser.parse_args()
    config = get_config(FLAGS)
    data_name = FLAGS.root_path.split('/')[-1]
    snapshot_path = "../model/{}_{}_labeled/{}".format(
        FLAGS.exp, FLAGS.labeled_num, FLAGS.model)
    logging.basicConfig(filename=snapshot_path + "/log_test_mean_swin_4.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(FLAGS))
    Inference(FLAGS)
