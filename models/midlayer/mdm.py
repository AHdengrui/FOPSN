import torch
import torchvision
from torch import nn

class MDM(nn.Module):
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 offset_groups: int ,
                 kernel_size: int ,
                 dilation: int = 1,
                 groups: int = 1,
                 with_bias: bool = False,
                 with_mask: bool = False):
        super(MDM, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.offset_groups = offset_groups
        self.dilation = dilation
        self.with_bias = with_bias
        self.with_mask = with_mask
        self.groups = groups
        self.reset_parameters()
        assert kernel_size % 2 != 0
        assert dilation == 1 or dilation % 2 == 0

    def reset_parameters(self):
        self.conv_offset = nn.Conv2d(self.in_channels, 2 * self.offset_groups * self.kernel_size ** 2,
                                     kernel_size=self.kernel_size,
                                     stride=1,
                                     padding=(self.kernel_size - 1) // 2)
        init_offset = torch.Tensor(torch.zeros(
            [2 * self.offset_groups * self.kernel_size ** 2, self.in_channels, self.kernel_size, self.kernel_size]))
        self.conv_offset.weight = torch.nn.Parameter(init_offset)

        if self.with_mask != False:
            self.conv_mask = nn.Conv2d(self.in_channels, self.offset_groups * self.kernel_size ** 2,
                                       kernel_size=self.kernel_size,
                                       stride=1,
                                       padding=(self.kernel_size - 1) // 2)
            init_mask = torch.Tensor(torch.zeros(
                [self.offset_groups * self.kernel_size ** 2, self.in_channels, self.kernel_size,
                 self.kernel_size])) + 0.5
            self.conv_mask.weight = torch.nn.Parameter(init_mask)
        if self.with_bias != False:
            self.bias = torch.Tensor(torch.zeros(self.out_channels))
        else:
            self.bias = None

    def forward(self, x, conv_kernel):
        #n_exemplars = conv_kernel.shape[0]
        conv_kernel = conv_kernel.view(1 * self.groups,
                                       self.in_channels // self.groups,
                                       self.kernel_size, self.kernel_size)
        offset = self.conv_offset(x)
        if self.with_mask != False:
            mask = torch.softmax(self.conv_mask(x), dim=1)
        else:
            mask = None
        padding = self.compute_padding()
        out = torchvision.ops.deform_conv2d(input=x,
                                            offset=offset,
                                            weight=conv_kernel,
                                            mask=mask,
                                            bias=self.bias,
                                            padding=padding,
                                            dilation=(self.dilation, self.dilation))
        return out

    def compute_padding(self):
        k = self.kernel_size
        d = self.dilation
        padding = ((k - 1) * d) // 2
        return (padding, padding)
