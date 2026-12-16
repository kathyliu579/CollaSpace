import numpy as np
import torch
from medpy import metric
from scipy.ndimage import zoom


# def calculate_metric_percase(pred, gt):   # 后面换成这个
#     pred[pred > 0] = 1
#     gt[gt > 0] = 1
#     if pred.sum() > 0:
#         dice = metric.binary.dc(pred, gt)
#         if np.sum(gt) == 0:  # 检查 gt 是否为空
#             hd95 = 0
#         else:
#             hd95 = metric.binary.hd95(pred, gt)
#         #hd95 = metric.binary.hd95(pred, gt)
#         return dice, hd95
#     else:
#         return 0, 0

def calculate_metric_percase(pred, gt):
    pred[pred > 0] = 1
    gt[gt > 0] = 1
    dice = metric.binary.dc(pred, gt)
    if pred.sum() > 0:
        if np.sum(gt) == 0:  # 检查 gt 是否为空
            hd95 = 0
        else:
            hd95 = metric.binary.hd95(pred, gt)
        #hd95 = metric.binary.hd95(pred, gt)
        return dice, hd95
    else:
        return dice, 0

def brats_map_label(pred):
    mask_np_all = pred.copy()
    all_label3 = np.empty((3, pred.shape[0], pred.shape[1]), np.uint8)
    if np.max(pred) != 0:
        WT_Label = mask_np_all.copy()
        WT_Label[mask_np_all == 1] = 1.
        WT_Label[mask_np_all == 2] = 1.
        WT_Label[mask_np_all == 3] = 1.       # attention: pred label is 0,1,2,3. not 0,1,2,4. and there 3 define 4
        TC_Label = mask_np_all.copy()
        TC_Label[mask_np_all == 1] = 1.
        TC_Label[mask_np_all == 2] = 0.
        TC_Label[mask_np_all == 3] = 1.
        ET_Label = mask_np_all.copy()
        ET_Label[mask_np_all == 1] = 0.
        ET_Label[mask_np_all == 2] = 0.
        ET_Label[mask_np_all == 3] = 1.
        all_label3[0, :, :] = WT_Label
        all_label3[1, :, :] = TC_Label
        all_label3[2, :, :] = ET_Label
    else:
        all_label3[0, :, :] = mask_np_all
        all_label3[1, :, :] = mask_np_all
        all_label3[2, :, :] = mask_np_all
    return all_label3

def test_single_volume(image, label, net, classifier, classes, patch_size=[256, 256]):
    image, label = image.squeeze(0).cpu().detach(
    ).numpy(), label.squeeze(0).cpu().detach().numpy()     # (155,4,160,160)  (155,3,160,160)
    prediction = np.zeros_like(label)   # (155,3,160,160)
    for ind in range(image.shape[0]):
        if len(label.shape) == 3:
            slice = image[ind, :, :]    # (256, 224)
            x, y = slice.shape[0], slice.shape[1]
            slice = zoom(slice, (patch_size[0] / x, patch_size[1] / y), order=0)   # (224, 224)
            input = torch.from_numpy(slice).unsqueeze(
                0).unsqueeze(0).float().cuda()    # (1, 1, 224, 224)
        elif len(label.shape) == 4:                        #--------------------------------------------Brats19
            slice = image[ind, :, :, :]   # (4, 160, 160)
            x, y = slice.shape[1], slice.shape[2]
            slice = zoom(slice, (1, patch_size[0] / x, patch_size[1] / y), order=0)  # (4, 224, 224)
            input = torch.from_numpy(slice).unsqueeze(
                0).float().cuda()   # (1, 4, 224, 224)
        net.eval()
        with torch.no_grad():
            output = net(input)

            
            with torch.no_grad():
                out = torch.argmax(torch.softmax(
                    classifier(output[3]), dim=1), dim=1).squeeze(0)
                out = out.cpu().detach().numpy()
                pred = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)
                prediction[ind] = pred
            
            pred = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)   # (160, 160)
            if len(label.shape) == 4:
                pred = brats_map_label(pred)     # (3, 160, 160)    #--------------------------------------------Brats19
            prediction[ind] = pred
    metric_list = []     # [(,),(,),(,)] list
    if len(label.shape) == 4:
        prediction = prediction.transpose((1, 0, 2, 3))   # (3,155,160,160)
        label = label.transpose((1, 0, 2, 3))   # (3,155,160,160)
        for i in range(0, classes-1):
            metric_list.append(calculate_metric_percase(
                prediction[i], label[i]))
    elif len(label.shape) == 3:
        for i in range(1, classes):
            metric_list.append(calculate_metric_percase(
                prediction == i, label == i))
    return metric_list

def test_single_volume_ds(image, label, net, classes, patch_size=[256, 256]):
    image, label = image.squeeze(0).cpu().detach(
    ).numpy(), label.squeeze(0).cpu().detach().numpy()     # (155,4,160,160)  (155,3,160,160)
    prediction = np.zeros_like(label)   # (155,3,160,160)
    for ind in range(image.shape[0]):
        if len(label.shape) == 3:
            slice = image[ind, :, :]    # (256, 224)
            x, y = slice.shape[0], slice.shape[1]
            slice = zoom(slice, (patch_size[0] / x, patch_size[1] / y), order=0)   # (224, 224)
            input = torch.from_numpy(slice).unsqueeze(
                0).unsqueeze(0).float().cuda()    # (1, 1, 224, 224)
        elif len(label.shape) == 4:                        #--------------------------------------------Brats19
            slice = image[ind, :, :, :]   # (4, 160, 160)
            x, y = slice.shape[1], slice.shape[2]
            slice = zoom(slice, (1, patch_size[0] / x, patch_size[1] / y), order=0)  # (4, 224, 224)
            input = torch.from_numpy(slice).unsqueeze(
                0).float().cuda()   # (1, 4, 224, 224)
        net.eval()
        with torch.no_grad():
            output_main, _, _, _ = net(input)
            out = torch.argmax(torch.softmax(
                output_main, dim=1), dim=1).squeeze(0)    # (1,4,224,224)->(1,224,224)->(224, 224)
            out = out.cpu().detach().numpy()
            pred = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)   # (160, 160)
            if len(label.shape) == 4:
                pred = brats_map_label(pred)     # (3, 160, 160)    #--------------------------------------------Brats19
            prediction[ind] = pred
    metric_list = []     # [(,),(,),(,)] list
    if len(label.shape) == 4:
        prediction = prediction.transpose((1, 0, 2, 3))   # (3,155,160,160)
        label = label.transpose((1, 0, 2, 3))   # (3,155,160,160)
        for i in range(0, classes-1):
            metric_list.append(calculate_metric_percase(
                prediction[i], label[i]))
    elif len(label.shape) == 3:
        for i in range(1, classes):
            metric_list.append(calculate_metric_percase(
                prediction == i, label == i))
    return metric_list

