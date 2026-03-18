from PIL import Image
import os


def resize_images_in_folder(folder_path):
    # 遍历文件夹中的所有文件
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)

        try:
            with Image.open(file_path) as img:
                # 计算新的宽度和高度，使其为16的倍数
                new_width = (img.width // (16) )*16
                new_height = (img.height // (16))*16

                # 调整图片尺寸
                img_resized = img.resize((new_width, new_height))

                # 保存调整尺寸后的图片
                img_resized.save(file_path)

                print(f"Resized {filename} to {new_width} x {new_height}")
        except Exception as e:
            print(f"Error processing {filename}: {e}")


# 指定文件夹路径
folder_path = 'E://IRDM/data/test/target'

# 调用函数处理文件夹中的图片
resize_images_in_folder(folder_path)