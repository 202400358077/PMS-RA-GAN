import os
import torch
from PIL import Image
import torchvision.transforms as T
from ADN import adn18

def inference():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # 使用 RGB 输入
    model = adn18(in_channels=3)
    model.load_state_dict(torch.load("checkpoint/adn_epoch_1000.pth", map_location=device))
    model = model.to(device)
    model.eval()

    in_root = "D:/ADN-main/data/raw/"
    out_root = "D:/ADN-main/data/suppressed/"
    os.makedirs(out_root, exist_ok=True)

    transform = T.Compose([
        T.Resize((256, 256)),
        T.ToTensor(),  # 保留 RGB
    ])
    toPIL = T.ToPILImage()

    for f in os.listdir(in_root):
        path = os.path.join(in_root, f)
        img = Image.open(path).convert("RGB")
        img_tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            out = model(img_tensor)[0]  # [C,H,W]

        out_img = toPIL(out.cpu())
        out_img.save(os.path.join(out_root, f))

    print("抑制图像已保存到 data/suppressed/")

if __name__ == "__main__":
    inference()
