import torch
import torch.nn as nn
from torch.nn import init
import functools
from torch.optim import lr_scheduler
import torch.nn.functional as F
import torchvision.models as models
from torchsummary import summary
from torch.utils.data import DataLoader
class Identity(nn.Module):
    def forward(self, x):
        return x


def get_norm_layer(norm_type='instance'):
    if norm_type == 'batch':
        norm_layer = functools.partial(nn.BatchNorm2d, affine=True, track_running_stats=True)
    elif norm_type == 'instance':
        norm_layer = functools.partial(nn.InstanceNorm2d, affine=False, track_running_stats=False)
    elif norm_type == 'none':
        norm_layer = lambda x: Identity()
    else:
        raise NotImplementedError('normalization layer [%s] is not found' % norm_type)
    return norm_layer


def get_scheduler(optimizer, opt):
    if opt.lr_policy == 'linear':
        def lambda_rule(epoch):
            lr_l = 1.0 - max(0, epoch + opt.epoch_count - opt.niter) / float(opt.niter_decay + 1)
            return lr_l
        scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda_rule)
    elif opt.lr_policy == 'step':
        scheduler = lr_scheduler.StepLR(optimizer, step_size=opt.lr_decay_iters, gamma=0.1)
    elif opt.lr_policy == 'plateau':
        scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.2, threshold=0.01, patience=5)
    elif opt.lr_policy == 'cosine':
        scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=opt.niter, eta_min=0)
    else:
        return NotImplementedError('learning rate policy [%s] is not implemented', opt.lr_policy)
    return scheduler


def init_weights(net, init_type='normal', init_gain=0.02):
    def init_func(m):
        classname = m.__class__.__name__
        if hasattr(m, 'weight') and (classname.find('Conv') != -1 or classname.find('Linear') != -1):
            if init_type == 'normal':
                init.normal_(m.weight.data, 0.0, init_gain)
            elif init_type == 'xavier':
                init.xavier_normal_(m.weight.data, gain=init_gain)
            elif init_type == 'kaiming':
                init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
            elif init_type == 'orthogonal':
                init.orthogonal_(m.weight.data, gain=init_gain)
            else:
                raise NotImplementedError('initialization method [%s] is not implemented' % init_type)
            if hasattr(m, 'bias') and m.bias is not None:
                init.constant_(m.bias.data, 0.0)
        elif classname.find('BatchNorm2d') != -1:
            init.normal_(m.weight.data, 1.0, init_gain)
            init.constant_(m.bias.data, 0.0)

    print('initialize network with %s' % init_type)
    net.apply(init_func)


def init_net(net, init_type='normal', init_gain=0.02, gpu_ids=[]):
    init_weights(net, init_type, init_gain=init_gain)
    return net


def define_G(input_nc, output_nc, ngf, norm='batch', use_dropout=False, init_type='normal', init_gain=0.02, gpu_id=None):
    net = None
    norm_layer = get_norm_layer(norm_type=norm)
    net = ResnetPONOMSGenerator(input_nc, output_nc, ngf, norm_layer=norm_layer, use_dropout=use_dropout, n_blocks=6, device=gpu_id)
    # return init_net(net, init_type, init_gain, gpu_id)
    if gpu_id is not None:
        assert (torch.cuda.is_available())
        net.to(gpu_id)
    init_weights(net, init_type, init_gain=init_gain)
    return net


def define_D(input_nc, ndf, netD, n_layers_D=4, norm='batch', init_type='normal', init_gain=0.02, gpu_id='cuda:0'):
    net = None
    norm_layer = get_norm_layer(norm_type=norm)

    if netD == 'basic':  # default PatchGAN classifier
        net = NLayerDiscriminator(input_nc, ndf, n_layers=3, norm_layer=norm_layer)
    elif netD == 'n_layers':  # more options
        net = NLayerDiscriminator(input_nc, ndf, n_layers_D, norm_layer=norm_layer)
    elif netD == 'pixel':     # classify if each pixel is real or fake
        net = PixelDiscriminator(input_nc, ndf, norm_layer=norm_layer)
    else:
        raise NotImplementedError('Discriminator model name [%s] is not recognized' % netD)
    return init_net(net, init_type, init_gain, gpu_id)


class PerceptualLoss(nn.Module):
    def __init__(self):
        super(PerceptualLoss, self).__init__()
        vgg = models.vgg19(pretrained=True).features
        self.slice1 = nn.Sequential(*list(vgg)[:2]).eval()
        self.slice2 = nn.Sequential(*list(vgg)[2:7]).eval()
        self.slice3 = nn.Sequential(*list(vgg)[7:12]).eval()
        self.slice4 = nn.Sequential(*list(vgg)[12:21]).eval()
        self.slice5 = nn.Sequential(*list(vgg)[21:30]).eval()
        for param in self.parameters():
            param.requires_grad = False

    def forward(self, x, y):
        h_x = self.slice1(x)
        h_y = self.slice1(y)
        h_x2 = self.slice2(h_x)
        h_y2 = self.slice2(h_y)
        h_x3 = self.slice3(h_x2)
        h_y3 = self.slice3(h_y2)
        h_x4 = self.slice4(h_x3)
        h_y4 = self.slice4(h_y3)
        h_x5 = self.slice5(h_x4)
        h_y5 = self.slice5(h_y4)
        loss = nn.functional.l1_loss(h_x, h_y) + nn.functional.l1_loss(h_x2, h_y2) + nn.functional.l1_loss(h_x3, h_y3) + nn.functional.l1_loss(h_x4, h_y4) + nn.functional.l1_loss(h_x5, h_y5)
        return loss

# 定义结合损失（Combined Loss）
class CombinedLoss(nn.Module):
    def __init__(self, lambda_gan=1, lambda_perceptual=1.0, lambda_l1=1.0):
        super(CombinedLoss, self).__init__()
        self.gan_loss = GANLoss()
        self.perceptual_loss = PerceptualLoss()
        self.l1_loss = nn.L1Loss()
        self.lambda_gan = lambda_gan
        self.lambda_perceptual = lambda_perceptual
        self.lambda_l1 = lambda_l1

    def forward(self, real_images, fake_images, pred_fake, target_is_real):
        gan_loss = self.gan_loss(pred_fake, target_is_real)
        perceptual_loss = self.perceptual_loss(real_images, fake_images)
        l1_loss = self.l1_loss(fake_images, real_images)

        return self.lambda_gan * gan_loss + self.lambda_perceptual * perceptual_loss + self.lambda_l1 * l1_loss
        #return self.lambda_perceptual * perceptual_loss


class GANLoss(nn.Module):

    def __init__(self, target_real_label=1.0, target_fake_label=0.0):
        super(GANLoss, self).__init__()
        self.register_buffer('real_label', torch.tensor(target_real_label))
        self.register_buffer('fake_label', torch.tensor(target_fake_label))
        self.loss = nn.MSELoss()

    def get_target_tensor(self, input, target_is_real):

        if target_is_real:
            target_tensor = self.real_label
        else:
            target_tensor = self.fake_label
        return target_tensor.expand_as(input)

    def __call__(self, input, target_is_real):
        target_tensor = self.get_target_tensor(input, target_is_real)
        loss = self.loss(input, target_tensor)
        return loss


def cal_gradient_penalty(netD, real_data, fake_data, device, type='mixed', constant=1.0, lambda_gp=10.0):
    if lambda_gp > 0.0:
        if type == 'real':   # either use real images, fake images, or a linear interpolation of two.
            interpolatesv = real_data
        elif type == 'fake':
            interpolatesv = fake_data
        elif type == 'mixed':
            alpha = torch.rand(real_data.shape[0], 1, device=device)
            alpha = alpha.expand(real_data.shape[0], real_data.nelement() // real_data.shape[0]).contiguous().view(*real_data.shape)
            interpolatesv = alpha * real_data + ((1 - alpha) * fake_data)
        else:
            raise NotImplementedError('{} not implemented'.format(type))
        interpolatesv.requires_grad_(True)
        disc_interpolates = netD(interpolatesv)
        gradients = torch.autograd.grad(outputs=disc_interpolates, inputs=interpolatesv,
                                        grad_outputs=torch.ones(disc_interpolates.size()).to(device),
                                        create_graph=True, retain_graph=True, only_inputs=True)
        gradients = gradients[0].view(real_data.size(0), -1)  # flat the data
        gradient_penalty = (((gradients + 1e-16).norm(2, dim=1) - constant) ** 2).mean() * lambda_gp        # added eps
        return gradient_penalty, gradients
    else:
        return 0.0, None


class ResnetGeneratorWithSTM(nn.Module):
    def __init__(self, input_nc, output_nc, ngf=64, norm_layer=nn.BatchNorm2d, use_dropout=False, n_blocks=1, padding_type='reflect'):
        assert(n_blocks >= 0)
        super(ResnetGeneratorWithSTM, self).__init__()
        if type(norm_layer) == functools.partial:
            use_bias = norm_layer.func == nn.InstanceNorm2d
        else:
            use_bias = norm_layer == nn.InstanceNorm2d

        model = [nn.ReflectionPad2d(3),
                 nn.Conv2d(input_nc, ngf, kernel_size=7, padding=0, bias=use_bias),
                 norm_layer(ngf),
                 nn.ReLU(True)]

        n_downsampling = 2
        for i in range(n_downsampling):
            mult = 2 ** i
            model += [nn.Conv2d(ngf * mult, ngf * mult * 2, kernel_size=3, stride=2, padding=1, bias=use_bias),
                      norm_layer(ngf * mult * 2),
                      nn.ReLU(True)]

        mult = 2 ** n_downsampling
        for i in range(n_blocks):
            model += [ResnetBlockWithSTM(ngf * mult, padding_type=padding_type, norm_layer=norm_layer, use_dropout=use_dropout, use_bias=use_bias)]

        for i in range(n_downsampling):
            mult = 2 ** (n_downsampling - i)
            model += [nn.ConvTranspose2d(ngf * mult, int(ngf * mult / 2),
                                         kernel_size=3, stride=2,
                                         padding=1, output_padding=1,
                                         bias=use_bias),
                      norm_layer(int(ngf * mult / 2)),
                      nn.ReLU(True)]
        model += [nn.ReflectionPad2d(3)]
        model += [nn.Conv2d(ngf, output_nc, kernel_size=7, padding=0)]
        model += [nn.Tanh()]

        self.model = nn.Sequential(*model)

    def forward(self, input):
        return self.model(input)

class STM(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super(STM, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size//2)
        self.sigmoid = nn.Sigmoid()
        self.tanh = nn.Tanh()

    def forward(self, x):
        conv_out = self.conv(x)
        attention_map = self.sigmoid(conv_out)
        enhanced_features = attention_map * self.tanh(conv_out)
        return enhanced_features

class ECALayer(nn.Module):
    def __init__(self, in_channels, k_size=3):
        super(ECALayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=k_size, padding=(k_size-1)//2, groups=in_channels, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv(y)
        y = self.sigmoid(y)
        return x * y
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.shared_mlp = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.shared_mlp(self.avg_pool(x))
        max_out = self.shared_mlp(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)
class CoordAttention(nn.Module):
    def __init__(self, in_channels, out_channels, reduction=32):
        super(CoordAttention, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        mip = max(8, in_channels // reduction)

        self.conv1 = nn.Conv2d(in_channels, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = nn.ReLU()

        self.conv_h = nn.Conv2d(mip, out_channels, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, out_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x

        n, c, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()

        out = identity * a_h * a_w
        return out



class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1

        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)

class ComprehensiveAttention(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(ComprehensiveAttention, self).__init__()
        self.channel_attention = ChannelAttention(in_channels, reduction)
        self.spatial_attention = SpatialAttention()
        self.coord_attention = CoordAttention(in_channels, in_channels, reduction)
       # self.eca_attention = ECALayer(in_channels)

    def forward(self, x):
        identity = x
        #x = self.channel_attention(x) * x
        x = self.spatial_attention(x) * x
        x = self.coord_attention(x)
        return x + identity

class ResnetBlockWithSTM(nn.Module):
    def __init__(self, dim, padding_type, norm_layer, use_dropout, use_bias):
        super(ResnetBlockWithSTM, self).__init__()
        self.conv_block = self.build_conv_block(dim, padding_type, norm_layer, use_dropout, use_bias)
        self.ca_sa = ComprehensiveAttention(dim)
        #self.stm = STM(dim, dim)

    def build_conv_block(self, dim, padding_type, norm_layer, use_dropout, use_bias):
        conv_block = []
        p = 0
        if padding_type == 'reflect':
            conv_block += [nn.ReflectionPad2d(1)]
        elif padding_type == 'replicate':
            conv_block += [nn.ReplicationPad2d(1)]
        elif padding_type == 'zero':
            p = 1
        else:
            raise NotImplementedError('padding [%s] is not implemented' % padding_type)

        conv_block += [nn.Conv2d(dim, dim, kernel_size=3, padding=p, bias=use_bias),
                       norm_layer(dim),
                       nn.ReLU(True)]
        if use_dropout:
            conv_block += [nn.Dropout(0.5)]
        p = 0
        if padding_type == 'reflect':
            conv_block += [nn.ReflectionPad2d(1)]
        elif padding_type == 'replicate':
            conv_block += [nn.ReplicationPad2d(1)]
        elif padding_type == 'zero':
            p = 1
        else:
            raise NotImplementedError('padding [%s] is not implemented' % padding_type)
        conv_block += [nn.Conv2d(dim, dim, kernel_size=3, padding=p, bias=use_bias),
                       norm_layer(dim)]
        return nn.Sequential(*conv_block)

    def forward(self, x):
        out = self.conv_block(x)
        out = self.ca_sa(out)
        #out = self.stm(out)
        out = x + out  # add skip connections
        return out


class ASAM(nn.Module):
    def __init__(self, in_channels):
        super(ASAM, self).__init__()
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv1 = nn.Conv2d(in_channels, in_channels // 2, kernel_size=1)
        self.conv2 = nn.Conv2d(in_channels // 2, in_channels // 2, kernel_size=1)

        # Additional convolution for the resized input
        self.conv_resize = nn.Conv2d(in_channels, in_channels // 2, kernel_size=1)
        self.conv3 = nn.Conv2d(in_channels, in_channels, kernel_size=1)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # First branch: GAP and conv
        x1 = self.global_avg_pool(x)
        x1 = self.conv1(x1)
        x1 = self.conv2(x1)

        # Second branch: resize, GAP, and conv
        x2 = nn.functional.interpolate(x, scale_factor=0.5, mode='bilinear', align_corners=True)
        x2 = self.global_avg_pool(x2)
        x2 = self.conv_resize(x2)

        # Upsample x2 back to original size
        x2 = nn.functional.interpolate(x2, size=x1.shape[2:], mode='bilinear', align_corners=True)

        # Concatenate both branches
        x_cat = torch.cat((x1, x2), dim=1)

        # Final conv and sigmoid activation
        attention = self.sigmoid(self.conv3(x_cat))

        # Multiply attention map with the original input
        return x * attention

class PASModule(nn.Module):
    def __init__(self, in_channels):
        super(PASModule, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels // 2, kernel_size=7, padding=3)
        self.conv2 = nn.Conv2d(in_channels, in_channels // 2, kernel_size=5, padding=2)
        self.conv3 = nn.Conv2d(in_channels, in_channels // 2, kernel_size=3, padding=1)

        self.asam1 = ASAM(in_channels // 2 * 2)
        self.asam2 = ASAM(in_channels // 2 * 2 + in_channels // 2)

        self.fusion = nn.Conv2d(in_channels // 2 * 3, in_channels, kernel_size=1)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.conv2(x)
        x3 = self.conv3(x)

        x2_x3_cat = torch.cat((x2, x3), dim=1)
        x2_x3_asam = self.asam1(x2_x3_cat)

        x1_x2_x3_cat = torch.cat((x1, x2_x3_asam), dim=1)
        x_out = self.asam2(x1_x2_x3_cat)

        x_out = self.fusion(x_out)
        return self.activation(x_out)


class ResnetPONOMSGenerator(nn.Module):
    def __init__(self, input_nc, output_nc, ngf=64, norm_layer=nn.BatchNorm2d, use_dropout=True, n_blocks=5,
                 padding_type='reflect', device='cuda'):
        assert (n_blocks >= 0)
        super(ResnetPONOMSGenerator, self).__init__()
        if type(norm_layer) == functools.partial:
            use_bias = norm_layer.func == nn.InstanceNorm2d
        else:
            use_bias = norm_layer == nn.InstanceNorm2d
        self.device = device
        self.ms = True
        self.pono = True

        reflection_block = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_nc, ngf, kernel_size=7, padding=0, bias=use_bias),
            norm_layer(ngf),
            nn.ReLU(True)
        ]

        n_downsampling = 1
        down_model = []
        for i in range(n_downsampling):
            mult = 2 ** i
            down_model += [Conv2dBlock(ngf * mult, ngf * mult * 2, 'conv', use_bias, pono=self.pono)]

        mult = 2 ** n_downsampling
        res_block = []
        for i in range(n_blocks):
            res_block += [ResnetBlockWithSTM(ngf * mult, padding_type=padding_type, norm_layer=norm_layer,
                                             use_dropout=use_dropout, use_bias=use_bias)]

        self.upsamle = nn.Upsample(scale_factor=2)

        up_model = []
        for i in range(n_downsampling):
            mult = 2 ** (n_downsampling - i)
            up_model += [Conv2dBlock(ngf * mult, int(ngf * mult / 2), 'deconv', use_bias, ms=self.ms)]

        out_block = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(ngf, output_nc, kernel_size=7, padding=0),
            nn.Tanh()
        ]

        self.reflection_block = nn.Sequential(*reflection_block)
        self.down_model = nn.Sequential(*down_model)
        self.res_block = nn.Sequential(*res_block)
        # Include PASModule
        self.pas_module = PASModule(ngf * 2).to(self.device)
        self.up_model = nn.Sequential(*up_model)
        self.out_block = nn.Sequential(*out_block)



    def forward(self, input):
        x = self.reflection_block.cuda()(input)
        stats = []
        for block in self.down_model:
            x, mean, std = block.cuda()(x)
            stats.append((mean, std))
        stats.reverse()

        x = self.res_block.cuda()(x)

        x = self.pas_module(x)

        i = 0
        for block in self.up_model:
            if isinstance(block, Conv2dBlock):
                beta, gamma = stats[i]
                x = x * gamma + beta
                x = block.cuda()(x)
                i += 1

        output = self.out_block.cuda()(x)
        return output
class PONO(nn.Module):
    def __init__(self, input_size=None, eps=1e-5, affine=True):
        super(PONO, self).__init__()
        self.input_size = input_size
        self.affine = affine
        self.eps = eps

        if self.affine:
            self.gamma = nn.Parameter(torch.Tensor(input_size).uniform_())
            self.beta = nn.Parameter(torch.zeros(input_size))

    def forward(self, x):
        shape = [-1] + [1] * (x.dim() - 1)
        mean = x.view(x.size(0), -1).mean(1).view(*shape)
        std = x.view(x.size(0), -1).std(1).view(*shape)
        x = (x - mean) / (std + self.eps)

        if self.affine:
            shape = [1, -1] + [1] * (x.dim() - 2)
            x = x * self.gamma.view(*shape) + self.beta.view(*shape)
        return x, mean, std

class Conv2dBlock(nn.Module):
    def __init__(self, input_dim, output_dim, operation, use_bias, use_relu=True, relu=True, ms=False, pono=False, norm=True, front=False, normtype=nn.BatchNorm2d, kerneltype=3):
        super(Conv2dBlock, self).__init__()
        self.use_bias = use_bias
        self.front = front
        self.use_relu = use_relu
        self.norm = norm
        self.norm_flag = norm
        if operation == 'conv':
            if kerneltype == 3:
                self.conv = nn.Conv2d(input_dim, output_dim, kernel_size=3, stride=2, padding=1, bias=use_bias)
            elif kerneltype == 5:
                self.conv = nn.Conv2d(input_dim, output_dim, kernel_size=5, stride=2, padding=2, bias=use_bias)
            if normtype == nn.GroupNorm:
                self.norm = normtype(32, output_dim)
            else:
                self.norm = normtype(output_dim)
        elif operation == 'deconv':
            if kerneltype == 3:
                self.conv = nn.ConvTranspose2d(input_dim, output_dim, kernel_size=3, stride=2,
                                               padding=1, output_padding=1, bias=use_bias)
            elif kerneltype == 5:
                self.conv = nn.ConvTranspose2d(input_dim, output_dim, kernel_size=5, stride=2,
                                               padding=2, output_padding=1, bias=use_bias)
            if normtype == nn.GroupNorm:
                self.norm = normtype(16, output_dim)
            else:
                self.norm = normtype(output_dim)
        elif operation == 'stat_convs':
            if kerneltype == 3:
                self.conv = nn.Conv2d(input_dim, output_dim, 3, 1, 1)
            elif kerneltype == 5:
                self.conv = nn.Conv2d(input_dim, output_dim, 5, 1, 2)
            if normtype == nn.GroupNorm:
                self.norm = normtype(32, output_dim)
            else:
                self.norm = normtype(output_dim)
        self.activation = nn.ReLU(inplace=relu)
        self.pono = PONO(affine=False) if pono else None
        #self.ms = ImprovedMS(output_dim) if ms else None
        self.ms = MS() if ms else None
        #self.ms = MS(output_dim) if ms else None 如果需要改进的MS就用这句

    def forward(self, x, beta=None, gamma=None):
        x = self.conv(x)
        mean, std = None, None
        if self.pono:
            x, mean, std = self.pono(x)
        if self.norm and self.norm_flag:
            x = self.norm(x)
        if self.ms:
            x = self.ms(x)
        if self.use_relu and self.activation:
            x = self.activation(x)
        if mean is None:
            return x
        else:
            return x, mean, std
class MS(nn.Module):#多尺度处理
    def __init__(self, beta=None, gamma=None):
        super(MS, self).__init__()
        self.gamma, self.beta = gamma, beta

    def forward(self, x, beta=None, gamma=None):
        beta = self.beta if beta is None else beta
        gamma = self.gamma if gamma is None else gamma
        if gamma is not None:
            x.mul_(gamma)
        if beta is not None:
            x.add_(beta)
        return x


class NLayerDiscriminator(nn.Module):
    def __init__(self, input_nc, ndf=64, n_layers=4, norm_layer=nn.BatchNorm2d):
        super(NLayerDiscriminator, self).__init__()
        if type(norm_layer) == functools.partial:  # no need to use bias as BatchNorm2d has affine parameters
            use_bias = norm_layer.func == nn.InstanceNorm2d
        else:
            use_bias = norm_layer == nn.InstanceNorm2d

        kw = 4
        padw = 1
        sequence = [nn.Conv2d(input_nc, ndf, kernel_size=kw, stride=2, padding=padw), nn.LeakyReLU(0.2, True)]
        nf_mult = 1
        nf_mult_prev = 1
        for n in range(1, n_layers):  # gradually increase the number of filters
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            sequence += [
                nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=2, padding=padw, bias=use_bias),
                norm_layer(ndf * nf_mult),
                nn.SELU(True)#nn.PReLU()
            ]

        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_layers, 8)
        sequence += [
            nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=1, padding=padw, bias=use_bias),
            norm_layer(ndf * nf_mult),
            nn.SELU(True)#nn.PReLU()
        ]

        sequence += [nn.Conv2d(ndf * nf_mult, 1, kernel_size=kw, stride=1, padding=padw)]  # output 1 channel prediction map
        self.model = nn.Sequential(*sequence)

    def forward(self, input):
        return self.model.cuda()(input)

# class NLayerDiscriminator(nn.Module):
#     def __init__(self, input_nc, ndf=64, n_layers=4, norm_layer=nn.BatchNorm2d):
#         super(NLayerDiscriminator, self).__init__()
#         if type(norm_layer) == functools.partial:  # no need to use bias as BatchNorm2d has affine parameters
#             use_bias = norm_layer.func == nn.InstanceNorm2d
#         else:
#             use_bias = norm_layer == nn.InstanceNorm2d
#
#         kw = 4
#         padw = 1
#         sequence = [nn.Conv2d(input_nc, ndf, kernel_size=kw, stride=2, padding=padw), nn.LeakyReLU(0.2, True)]
#         nf_mult = 1
#         nf_mult_prev = 1
#         for n in range(1, n_layers):  # gradually increase the number of filters
#             nf_mult_prev = nf_mult
#             nf_mult = min(2 ** n, 8)
#             sequence += [
#                 nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=2, padding=padw, bias=use_bias),
#                 norm_layer(ndf * nf_mult),
#                 nn.SELU(True)  # nn.PReLU()
#             ]
#
#         nf_mult_prev = nf_mult
#         nf_mult = min(2 ** n_layers, 8)
#         sequence += [
#             nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=1, padding=padw, bias=use_bias),
#             norm_layer(ndf * nf_mult),
#             nn.SELU(True)  # nn.PReLU()
#         ]
#
#         sequence += [
#             nn.Conv2d(ndf * nf_mult, 1, kernel_size=kw, stride=1, padding=padw)]  # output 1 channel prediction map
#
#         # Add dropout layer
#         self.dropout = nn.Dropout(0.5)
#         self.model = nn.Sequential(*sequence)
#
#     def forward(self, input):
#         return self.model(self.dropout(input))
class PixelDiscriminator(nn.Module):

    def __init__(self, input_nc, ndf=64, norm_layer=nn.BatchNorm2d):
        super(PixelDiscriminator, self).__init__()
        if type(norm_layer) == functools.partial:  # no need to use bias as BatchNorm2d has affine parameters
            use_bias = norm_layer.func == nn.InstanceNorm2d
        else:
            use_bias = norm_layer == nn.InstanceNorm2d

        self.net = [
            nn.Conv2d(input_nc, ndf, kernel_size=1, stride=1, padding=0),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(ndf, ndf * 2, kernel_size=1, stride=1, padding=0, bias=use_bias),
            norm_layer(ndf * 2),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(ndf * 2, 1, kernel_size=1, stride=1, padding=0, bias=use_bias)]

        self.net = nn.Sequential(*self.net)

    def forward(self, input):
        """Standard forward."""
        return self.net.cuda()(input)


class DLoss(nn.Module):
    def __init__(self, target_real_label=1.0, target_fake_label=0.0):
        super(DLoss, self).__init__()
        self.register_buffer('real_label', torch.tensor(target_real_label))
        self.register_buffer('fake_label', torch.tensor(target_fake_label))
        self.register_buffer('zero_tensor', torch.tensor(0.))
        self.zero_tensor.requires_grad_(False)
    def get_target_tensor(self, input, target_is_real):
        if target_is_real:
            target_tensor = self.real_label
        else:
            target_tensor = self.fake_label
        return target_tensor.expand_as(input)

    def get_zero_tensor(self, input):
        return self.zero_tensor.expand_as(input)
    def __call__(self, input, target_is_real):
        #target_tensor = self.get_target_tensor(input, target_is_real)
        if target_is_real:
            minval = torch.min(input - 1, self.get_zero_tensor(input))
            loss = -torch.mean(minval)
        else:
            minval = torch.min(-input - 1, self.get_zero_tensor(input))
            loss = -torch.mean(minval)
        #return self.loss(input, target_tensor)
        return loss
class hsigmoid(nn.Module):
    def forward(self, x):
        out = F.relu6(x + 3, inplace=True) / 6
        return out
class SeModule(nn.Module):
    def __init__(self, in_size, reduction=4):
        super(SeModule, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        self.se = nn.Sequential(
            nn.Conv2d(in_size, in_size // reduction, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(in_size // reduction),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_size // reduction, in_size, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(in_size),
            hsigmoid()
        )

    def forward(self, x):
        return x * self.se(x)
class DenseBlock(nn.Module):
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.prelu = nn.PReLU()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = self.conv1(x)
        residual = self.bn1(residual)
        residual = self.prelu(residual)
        residual = self.conv2(residual)
        residual = self.bn2(residual)

        return x + residual
    # # 创建网络实例
    # model = ResnetPONOMSGenerator(input_nc=3, output_nc=3, ngf=64, n_blocks=3)
    #
    # # 打印网络结构
    # summary(model, input_size=(3, 128, 128))