"""Construct the CNN student used by the five-prototype experiment."""

from networks.unet import UNet


def net_factory(net_type="unet", in_chns=1, class_num=4):
    if net_type != "unet":
        raise ValueError(f"This release uses the U-Net student, got {net_type!r}")
    return UNet(in_chns=in_chns, class_num=class_num).cuda()
