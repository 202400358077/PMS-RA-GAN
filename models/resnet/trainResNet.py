from __future__ import print_function
import argparse
import os
from math import log10
import math
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torch.backends.cudnn as cudnn
import utils
from logger import Logger
# from networks import define_G, define_D, GANLoss, get_scheduler, update_learning_rate
from networksResNet import define_G, define_D, GANLoss, CombinedLoss, get_scheduler, DLoss
from data import get_training_set, get_test_set
import torchvision.models as models
import gc

# Free up GPU memory
torch.cuda.empty_cache()
gc.collect()

# from tensorboardX import SummaryWriter
# Training settings
parser = argparse.ArgumentParser(description='pix2pix-pytorch-implementation')
parser.add_argument('--dataset', required=True, help='facades')
parser.add_argument('--batch_size', type=int, default=1, help='training batch size')
parser.add_argument('--test_batch_size', type=int, default=1, help='testing batch size')
parser.add_argument('--direction', type=str, default='a2b', help='a2b or b2a')
parser.add_argument('--input_nc', type=int, default=3, help='input image channels')
parser.add_argument('--output_nc', type=int, default=3, help='output image channels')
parser.add_argument('--ngf', type=int, default=64, help='generator filters in first conv layer')
parser.add_argument('--ndf', type=int, default=64, help='discriminator filters in first conv layer')
parser.add_argument('--epoch_count', type=int, default=1, help='the starting epoch count')
parser.add_argument('--niter', type=int, default=50, help='# of iter at starting learning rate')
parser.add_argument('--niter_decay', type=int, default=50, help='# of iter to linearly decay learning rate to zero')
parser.add_argument('--lr', type=float, default=0.0002, help='initial learning rate for adam')
parser.add_argument('--lr_policy', type=str, default='linear', help='learning rate policy: lambda|step|plateau|cosine')
parser.add_argument('--lr_decay_iters', type=int, default=150,
                   help='multiply by a gamma every lr_decay_iters iterations')
parser.add_argument('--beta1', type=float, default=0.5, help='beta1 for adam. default=0.5')
parser.add_argument('--cuda', action='store_true', help='use cuda?')
parser.add_argument('--threads', type=int, default=0, help='number of threads for data loader to use')
parser.add_argument('--seed', type=int, default=123, help='random seed to use. Default=123')
parser.add_argument('--lamb', type=int, default=10, help='weight on L1 term in objective')
#parser.add_argument('--resume', default=r'D:\YS\SCSGAN\checkpoint\facades\netD_model_epoch_30.pth', help='resume from checkpoint')
opt = parser.parse_args()

print(opt)
device = torch.device("cuda:0" if opt.cuda else "cpu")
torch.cuda.set_device(device)
cudnn.benchmark = True

torch.manual_seed(opt.seed)
if opt.cuda:
   torch.cuda.manual_seed(opt.seed)

print('===> Loading datasets')
root_path = "D://madi/SCSGAN/dataset/"
# root_path = "D://YS/SCSGAN/dataset/"

#root_path = "dataset/"
train_set = get_training_set(root_path + opt.dataset, opt.direction)
test_set = get_test_set(root_path + opt.dataset, opt.direction)
training_data_loader = DataLoader(dataset=train_set, num_workers=opt.threads, batch_size=opt.batch_size, shuffle=True)
testing_data_loader = DataLoader(dataset=test_set, num_workers=opt.threads, batch_size=opt.test_batch_size,
                                shuffle=False)

device = torch.device("cuda:0" if opt.cuda else "cpu")

print('===> Building models')
net_g = define_G(opt.input_nc, opt.output_nc, opt.ngf, 'batch', False, 'normal', 0.02, gpu_id=device)
# net_g = define_G(opt.input_nc, opt.output_nc, opt.ngf, 'batch', False, 'normal', 0.02)
net_d = define_D(opt.input_nc + opt.output_nc, opt.ndf, 'basic', gpu_id=device)

# pretrained_model = torch.load(r'D:\YS\SCSGAN\checkpoint\facades\netD_model_epoch_20.pth', map_location=device)
# print(pretrained_model)
# state_dict_g = pretrained_model['net_g']
# state_dict_d = pretrained_model['net_d']
# print(state_dict_g.keys())
# new_state_dict = {k: v for k, v in state_dict_g.items() if k.startswith('encoder')}
# print(new_state_dict.keys())
# net_g.load_state_dict(state_dict_g, strict=False)
#net_d.load_state_dict(state_dict_d, strict=False)


criterionGAN = GANLoss().to(device)
criterionL1 = nn.L1Loss().to(device)
criterionLD = DLoss().to(device)
criterionMSE = nn.MSELoss().to(device)
combined_loss = CombinedLoss().to(device)
# save_dir = r'D:\YS\SCSGAN\results'
save_dir = r'/Compareresult/Resnet/results_lesslands'

#save_dir = 'D:ytu\SJWL\浠ｇ爜\SCSGAN'
# Set the logger
D_log_dir = save_dir + 'D_logs'
G_log_dir = save_dir + 'G_logs'
if not os.path.exists(D_log_dir):
   os.mkdir(D_log_dir)
D_logger = Logger(D_log_dir)

if not os.path.exists(G_log_dir):
   os.mkdir(G_log_dir)
G_logger = Logger(G_log_dir)
# setup optimizer
optimizer_g = optim.Adam(net_g.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))
optimizer_d = optim.Adam(net_d.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))
net_g_scheduler = get_scheduler(optimizer_g, opt)
net_d_scheduler = get_scheduler(optimizer_d, opt)

# # 文件路径
# loss_log_file = 'loss_log.txt'
#
# # 确保文件存在，若不存在则创建
# if not os.path.exists(loss_log_file):
#     with open(loss_log_file, 'w') as f:
#         f.write("epoch,loss_d,loss_g\n")
checkpoint_base_dir = r'D:\madi\SCSGAN\Compareresult\Resnet'

if __name__ == '__main__':
   for epoch in range(opt.epoch_count, opt.niter + opt.niter_decay + 1):
       # train

       for iteration, batch in enumerate(training_data_loader, 1):
           # forward
           real_a, real_b = batch[0].to(device), batch[1].to(device)
           fake_b = net_g(real_a)

           ######################
           # (1) Update D network
           ######################

           optimizer_d.zero_grad()

           # train with fake
           fake_ab = torch.cat((real_a, fake_b), 1)
           pred_fake = net_d.forward(fake_ab.detach())
           loss_d_fake = criterionGAN(pred_fake, False)
           loss_d_fake_2 = criterionLD(pred_fake, False)
           # train with real
           real_ab = torch.cat((real_a, real_b), 1)
           pred_real = net_d.forward(real_ab)
           loss_d_real = criterionGAN(pred_real, True)
           loss_d_real_2 = criterionLD(pred_real, True)
           # Combined D loss
           loss_d_1 = (loss_d_fake + loss_d_real) * 0.5
           loss_d_2 = (loss_d_fake_2 + loss_d_real_2) * 0.5 * 9
           loss_d = loss_d_1 + loss_d_2

           loss_d.backward()

           optimizer_d.step()

           ######################
           # (2) Update G network
           ######################

           optimizer_g.zero_grad()

           # First, G(A) should fake the discriminator
           fake_ab = torch.cat((real_a, fake_b), 1)
           pred_fake = net_d.forward(fake_ab)
           loss_g_gan = criterionGAN(pred_fake, True)

           # Second, G(A) = B
           loss_g_l1 = criterionL1(fake_b, real_b) * opt.lamb

           loss_g = combined_loss(real_b, fake_b, pred_fake, True)

           loss_g.backward()

           optimizer_g.step()

           # with open(loss_log_file, 'a') as f:
           #     f.write(f"{epoch},{loss_d.item()},{loss_g.item()}\n")

           print("===> Epoch[{}]({}/{}): Loss_D: {:.4f} Loss_G: {:.4f}".format(
               epoch, iteration, len(training_data_loader), loss_d.item(), loss_g.item()))


           # writer=SummaryWriter
           D_logger.scalar_summary('loss_g', loss_g.item(), epoch)
           G_logger.scalar_summary('loss_d', loss_d.item(), epoch)
           # writer.add_scalar('loss_g', loss_g.item(), epoch)
           # writer.add_scalar('loss_d', loss_d.item(), epoch)
           # writer.close()
       # update_learning_rate(net_g_scheduler, optimizer_g)
       # update_learning_rate(net_d_scheduler, optimizer_d)

       #avg_psnr = 0
       #for batch in training_data_loader:
           #input, target = batch[0].to(device), batch[1].to(device)
           #prediction = net_g(input)
           #mse = criterionMSE(prediction, target)
           #psnr = 10 * math.log10(1 / mse.item())  # 璁＄畻PSNR鍊?
           #avg_psnr += psnr

       #print("===> Avg. PSNR: {:.4f} dB".format(avg_psnr / len(training_data_loader)))
       # avg_psnr = 0
       # for batch in testing_data_loader:
       #     input, target = batch[0].to(device), batch[1].to(device)
       #     prediction = net_g(input)
       #     mse = criterionMSE(prediction, target)
       #     psnr = 10 * log10(1 / mse.item())
       #     avg_psnr += psnr
       #     print("===> Avg. PSNR: {:.4f} dB".format(avg_psnr / len(testing_data_loader)))

       # checkpoint
       if epoch % 10 == 0:
           net_g_model_out_path = os.path.join(checkpoint_base_dir, f'netG_model_epoch_{epoch}.pth')
           net_d_model_out_path = os.path.join(checkpoint_base_dir, f'netD_model_epoch_{epoch}.pth')
           torch.save(net_g.state_dict(), net_g_model_out_path)
           torch.save(net_d.state_dict(), net_d_model_out_path)
           print(f"Checkpoint saved to {checkpoint_base_dir}")




