from __future__ import print_function
import argparse
import os
import time
import torch
import torchvision.transforms as transforms

from utils import is_image_file, load_img, save_img
from networkCycleGAN import Generator  # Import your model definition

time_start = time.time()

# Testing settings
parser = argparse.ArgumentParser(description='CycleGAN-PyTorch-Implementation')
parser.add_argument('--dataset', required=True, help='facades')
parser.add_argument('--direction', type=str, default='a2b', help='a2b or b2a')
parser.add_argument('--nepochs', type=int, default=50, help='saved model of which epochs')
parser.add_argument('--cuda', action='store_true', help='use cuda')
opt = parser.parse_args()
print(opt)

device = torch.device("cuda:0" if opt.cuda else "cpu")
model_path = "D:/madi/SCSGAN/Compareresult/CycleGAN/netG_model_epoch_{}.pth".format(opt.nepochs)

# Define the model
net_g = Generator(input_nc=3, output_nc=3, ngf=64).to(device)

# Load the model state dictionary
checkpoint = torch.load(model_path, map_location=device)
net_g.load_state_dict(checkpoint)  # Load the state dictionary into the model
net_g.eval()  # Set the model to evaluation mode

if opt.direction == "a2b":
    image_dir = "D:/madi/SCSGAN/dataset/{}/test/a/".format(opt.dataset)
else:
    image_dir = "D:/madi/SCSGAN/dataset/{}/test/b/".format(opt.dataset)

image_filenames = [x for x in os.listdir(image_dir) if is_image_file(x)]

transform_list = [transforms.ToTensor(),
                  transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]

transform = transforms.Compose(transform_list)

# Ensure the result directory exists
result_dir = "Compareresult/CycleGAN/results_X2022_1"
if not os.path.exists(result_dir):
    os.makedirs(result_dir)

for image_name in image_filenames:
    img = load_img(image_dir + image_name)
    img = transform(img)
    input = img.unsqueeze(0).to(device)

    with torch.no_grad():
        out = net_g(input)
    out_img = out.detach().squeeze(0).cpu()

    save_img(out_img, os.path.join(result_dir, image_name))

    torch.cuda.empty_cache()  # Clear the GPU cache

time_end = time.time()
print('Total time cost:', time_end - time_start)
