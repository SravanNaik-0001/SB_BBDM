import os
import random
import lpips
import torch
from tqdm.autonotebook import tqdm

# loss_fn = lpips.LPIPS(net='alex', version='0.1').to(torch.device('cuda:0'))
# sayali
loss_fn = lpips.LPIPS(net='alex', version='0.1').to(torch.device('cpu'))


@torch.no_grad()
# def calc_LPIPS(data_dir, gt_dir, num_samples=1):
#     dir_list = os.listdir(data_dir)
#     dir_list.sort()

#     total = len(dir_list)
#     total_lpips_distance = 0
#     for i in tqdm(range(total), total=total, smoothing=0.01):
#         gt_name = os.path.join(gt_dir, f'{str(i)}.png')
#         gt_img = lpips.im2tensor(lpips.load_image(gt_name)).to(torch.device('cuda:0'))
#         for j in range(num_samples):
#             if num_samples == 1:
#                 img_name = os.path.join(os.path.join(data_dir, f'{str(i)}.png'))
#             else:
#                 img_name = os.path.join(os.path.join(data_dir, str(i), f'output_{str(j)}.png'))

#             img_calc = lpips.im2tensor(lpips.load_image(img_name)).to(torch.device('cuda:0'))
#             current_lpips_distance = loss_fn.forward(gt_img, img_calc)
#             total_lpips_distance = total_lpips_distance + current_lpips_distance
#     avg_lpips_distance = total_lpips_distance / (total * num_samples)
#     print(data_dir)
#     print(f'lpips_distance: {avg_lpips_distance}')
#     return avg_lpips_distance

def calc_LPIPS(data_dir, gt_dir, num_samples=1, device=None):
    """
    Calculate LPIPS between generated images and ground truth.
    
    Args:
        data_dir (str): Folder with generated images
        gt_dir (str): Folder with ground truth images
        num_samples (int): Number of samples per folder
        device (torch.device): Device to run LPIPS on (GPU or CPU)
    """
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Initialize LPIPS models on the same device
    nets = ['alex', 'vgg', 'squeeze']
    loss_fns = {net: lpips.LPIPS(net=net).to(device) for net in nets}

    dir_list = os.listdir(data_dir)
    dir_list.sort()
    total = len(dir_list)

    total_lpips_distance = {net: 0.0 for net in nets}

    for i in tqdm(range(total), total=total, smoothing=0.01):
        gt_name = os.path.join(gt_dir, f'{i}.png')
        gt_img = lpips.im2tensor(lpips.load_image(gt_name)).to(device)

        for j in range(num_samples):
            if num_samples == 1:
                img_name = os.path.join(data_dir, f'{i}.png')
            else:
                img_name = os.path.join(data_dir, f'{i}_output_{j}.png')

            img_calc = lpips.im2tensor(lpips.load_image(img_name)).to(device)

            for net in nets:
                current_lpips_distance = loss_fns[net](gt_img, img_calc)
                total_lpips_distance[net] += current_lpips_distance.item()

    avg_lpips_distance = {net: total_lpips_distance[net] / (total * num_samples) for net in nets}

    print(f"LPIPS distances ({device}):")
    for net, val in avg_lpips_distance.items():
        print(f"  {net.upper()}: {val:.6f}")

    return avg_lpips_distance
# calc_LPIPS(data_dir="/media/x/disk/BBDM/results/evaluation_temp_dir/CelebAMaskHQ/cyclegan",
#            gt_dir="/media/x/disk/BBDM/results/evaluation_temp_dir/CelebAMaskHQ/faces",
#            num_samples=1)

@torch.no_grad()
def random_LPIPS(data_dir, gt_dir, num_samples=1, device=None):
    # dir_list = os.listdir(data_dir)
    # dir_list.sort()

    # total = len(dir_list)
    # total_lpips_distance = 0
    # for i in tqdm(range(total), total=total, smoothing=0.01):
    #     gt_name = os.path.join(gt_dir, f'{str(i)}.png')
    #     gt_img = lpips.im2tensor(lpips.load_image(gt_name)).to(torch.device('cuda:0'))
    #     j = random.randint(0, num_samples-1)
    #     # img_name = os.path.join(os.path.join(data_dir, str(i), f'output_{str(j)}.png'))
    #     img_name = os.path.join(os.path.join(data_dir,f'{str(j)}.png'))
    #     img_calc = lpips.im2tensor(lpips.load_image(img_name)).to(torch.device('cuda:0'))
    #     current_lpips_distance = loss_fn.forward(gt_img, img_calc)
    #     total_lpips_distance = total_lpips_distance + current_lpips_distance
    # avg_lpips_distance = total_lpips_distance / total
    # return avg_lpips_distance
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Initialize LPIPS models on the same device
    nets = ['alex', 'vgg', 'squeeze']
    loss_fns = {net: lpips.LPIPS(net=net).to(device) for net in nets}

    dir_list = os.listdir(data_dir)
    dir_list.sort()

    total = len(dir_list)
    total_lpips_distance = {net: 0.0 for net in nets}

    for i in tqdm(range(total), total=total, smoothing=0.01):
        gt_name = os.path.join(gt_dir, f'{i}.png')
        gt_img = lpips.im2tensor(lpips.load_image(gt_name)).to(device)

        j = random.randint(0, num_samples - 1)
        img_name = os.path.join(data_dir, f'{i}.png')
        img_calc = lpips.im2tensor(lpips.load_image(img_name)).to(device)

        for net in nets:
            current_lpips_distance = loss_fns[net](gt_img, img_calc)
            total_lpips_distance[net] += current_lpips_distance.item()

    avg_lpips_distance = {net: total_lpips_distance[net] / total for net in nets}

    print(f"LPIPS distances ({device}):")
    for net, val in avg_lpips_distance.items():
        print(f"  {net.upper()}: {val:.6f}")

    return avg_lpips_distance

# @torch.no_grad()
# def find_max_min_LPIPS(data_dir, gt_dir, num_samples=1):
#     max_LPIPS = 0
#     min_LPIPS = 10

#     for i in range(100):
#         avg_LPIPS = random_LPIPS(data_dir, gt_dir, num_samples=num_samples)
#         if avg_LPIPS > max_LPIPS:
#             max_LPIPS = avg_LPIPS
#         if avg_LPIPS < min_LPIPS:
#             min_LPIPS = avg_LPIPS
#         if i % 20 == 0:
#             print(f"{i} current_LPIPS = {avg_LPIPS}, max_LPIPS = {max_LPIPS}, min_LPIPS = {min_LPIPS}")
#     print(data_dir)
#     print(f'max_LPIPS = {max_LPIPS}, min_LPIPS = {min_LPIPS}')

@torch.no_grad()
def find_max_min_LPIPS(data_dir, gt_dir, num_samples=1, device=None):
    """
    Compute max and min LPIPS distances over random samples for alex, vgg, and squeeze.

    Args:
        data_dir (str): Folder with generated images
        gt_dir (str): Folder with ground truth images
        num_samples (int): Number of samples per image
        device (torch.device): Device to run LPIPS on (GPU/CPU)
    """
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Initialize max/min dicts for each network
    nets = ['alex', 'vgg', 'squeeze']
    max_LPIPS = {net: 0.0 for net in nets}
    min_LPIPS = {net: 10.0 for net in nets}

    for i in range(1):
        # Compute LPIPS for all nets
        avg_LPIPS = random_LPIPS(data_dir, gt_dir, num_samples=num_samples, device=device)

        # Update max/min for each net
        for net in nets:
            if avg_LPIPS[net] > max_LPIPS[net]:
                max_LPIPS[net] = avg_LPIPS[net]
            if avg_LPIPS[net] < min_LPIPS[net]:
                min_LPIPS[net] = avg_LPIPS[net]

        if i % 20 == 0:
            print(f"{i} current LPIPS = {avg_LPIPS}")
            print(f"    max = {max_LPIPS}, min = {min_LPIPS}")

    print(f"\nData dir: {data_dir}")
    print("Final LPIPS stats:")
    for net in nets:
        print(f"  {net.upper()}: max = {max_LPIPS[net]:.6f}, min = {min_LPIPS[net]:.6f}")