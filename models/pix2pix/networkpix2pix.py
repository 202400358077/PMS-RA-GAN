import torch
import torch.nn as nn
import torchvision.models as models

class Generator(nn.Module):
    def __init__(self, input_nc, output_nc, ngf):
        super(Generator, self).__init__()
        # Define the U-Net architecture for the Generator
        self.encoder = nn.Sequential(
            nn.Conv2d(input_nc, ngf, kernel_size=4, stride=2, padding=1),  # 64x64
            nn.ReLU(inplace=True),
            nn.Conv2d(ngf, ngf * 2, kernel_size=4, stride=2, padding=1),   # 32x32
            nn.ReLU(inplace=True),
            nn.Conv2d(ngf * 2, ngf * 4, kernel_size=4, stride=2, padding=1),   # 16x16
            nn.ReLU(inplace=True),
            nn.Conv2d(ngf * 4, ngf * 8, kernel_size=4, stride=2, padding=1),   # 8x8
            nn.ReLU(inplace=True)
        )

        self.middle = nn.Sequential(
            nn.Conv2d(ngf * 8, ngf * 8, kernel_size=3, padding=1),  # 8x8
            nn.ReLU(inplace=True),
            nn.Conv2d(ngf * 8, ngf * 8, kernel_size=3, padding=1),  # 8x8
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(ngf * 8, ngf * 8, kernel_size=4, stride=2, padding=1),  # 16x16
            nn.ReLU(inplace=True)
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(ngf * 8, ngf * 4, kernel_size=4, stride=2, padding=1),  # 32x32
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(ngf * 4, ngf * 2, kernel_size=4, stride=2, padding=1),  # 64x64
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(ngf * 2, output_nc, kernel_size=4, stride=2, padding=1),  # Output
            nn.Tanh()
        )

    def forward(self, x):
        enc_out = self.encoder(x)
        middle_out = self.middle(enc_out)
        dec_out = self.decoder(middle_out)
        return dec_out


class Discriminator(nn.Module):
    def __init__(self, input_nc, ndf):
        super(Discriminator, self).__init__()
        # Define the PatchGAN Discriminator
        self.model = nn.Sequential(
            nn.Conv2d(input_nc, ndf, kernel_size=4, stride=2, padding=1),  # 64x64
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf, ndf * 2, kernel_size=4, stride=2, padding=1),  # 32x32
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 2, ndf * 4, kernel_size=4, stride=2, padding=1),  # 16x16
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 4, ndf * 8, kernel_size=4, stride=2, padding=1),  # 8x8
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 8, 1, kernel_size=4, stride=1, padding=1)  # 7x7
        )

    def forward(self, x):
        return self.model(x)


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


def get_scheduler(optimizer, opt):
    if opt.lr_policy == 'lambda':
        def lambda_rule(epoch):
            lr_l = 1.0 - max(0, epoch + 1 - opt.niter) / float(opt.niter_decay + 1)
            return lr_l

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda_rule)
    elif opt.lr_policy == 'step':
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=opt.lr_decay_iters, gamma=0.1)
    elif opt.lr_policy == 'plateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5)
    elif opt.lr_policy == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=opt.niter + opt.niter_decay, eta_min=0)
    else:
        return NotImplementedError('Learning rate policy [%s] is not implemented' % opt.lr_policy)
    return scheduler
