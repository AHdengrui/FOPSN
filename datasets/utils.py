# -*- coding: utf-8 -*-

import torch
from torchvision import transforms

class NormalSample(object):
    def __init__(self):

        self.totensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(
                mean=[0.419, 0.418, 0.253],
                std=[0.235, 0.220, 0.214]
            )

    def __call__(self, image, dotmap=None):
        image = self.totensor(image)
        image = self.normalize(image)

        if dotmap is None:
            return image
        else:
            dotmap = torch.from_numpy(dotmap).float()
            return image, dotmap

jpg2id = lambda x: x.replace('.jpg', '')
