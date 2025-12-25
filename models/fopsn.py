# -*- coding: utf-8 -*-

import torch.nn.functional as F
import torch
import torch.nn as nn
from .midlayer import MDM,ROIAlign
from .encoder import Vgg19FPN
from .decoder import COMPSER

class FOPSN(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.encoder = Vgg19FPN.Vgg19FPN()
        feadim = self.encoder.outdim()
        self.roi = 16
        self.roialign = ROIAlign(self.roi, 1./8)

        self.decoder = COMPSER.COMPSER(feadim)
        self.factor = config.FACTOR
    def forward(self, image, boxes):
        bsize = torch.stack((boxes[:, 4] - boxes[:, 2], boxes[:, 3] - boxes[:, 1]), dim=-1)
        bs_mean = bsize.view(-1, 3, 2).float().mean(dim=1)

        b, _, imh, imw = image.shape
        clsfea, denfea = self.encoder(image, bs_mean)


        patches = self.roialign(clsfea, boxes)
        anchors_patchs = patches.view(b, 3, -1, self.roi, self.roi).mean(dim=1)
        anchor_cls = anchors_patchs.mean(dim=(-1, -2), keepdim=True)

        mask_list = []
        mask = F.conv2d(F.pad(clsfea, pad=(self.roi // 2, self.roi // 2, self.roi // 2, self.roi // 2), mode='reflect'),
                        anchors_patchs)
        mask_list.append(mask)
        mask1 = self.mdm_d1(clsfea, anchors_patchs)
        mask_list.append(mask1)
        maskall = torch.cat(mask_list, dim=1)
        maskall = self.out_conv(maskall)
        denmap = self.decoder(denfea*maskall)
        
        return denmap
    