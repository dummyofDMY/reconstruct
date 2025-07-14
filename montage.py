# import dataset
import open3d as o3d
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D
import tool
import os
import tqdm
import cv2

MEM_BOUND = 2 * 2**30  # 限制数据内存占用为2G
BYTE2M = 2**20
DS_STEP = 0.8

ROOT = os.path.dirname(__file__)

if __name__ == "__main__":
    # data_dic = {
    #     'input_folder':os.path.dirname(__file__)
    # }
    # cfg = {
    #     'dataset':'replica',
    #     'cam':tool.read_config_to_dict(os.path.join(data_dic['input_folder'], 'camera.txt')),
    #     'data':data_dic
    # }
    # replica = dataset.get_dataset()
    
    data_path = os.path.join(ROOT, 'data', 'results')
    data_names = os.listdir(data_path)
    data_num = int(len(data_names) / 2)

    # 加载内参
    camera_param = tool.read_config_to_dict(os.path.join(ROOT, 'data', 'camera.txt'))
    F = np.array([[camera_param['fx'], 0, camera_param['cx']],
                  [0, camera_param['fy'], camera_param['cy']],
                  [0, 0, 1]])
    png_depth_scale = camera_param['png_depth_scale']

    # 加载外参
    poses = []
    pose_path = os.path.join(ROOT, 'data', 'traj.txt')
    with open(pose_path, "r") as f:
        lines = f.readlines()
    for i in range(data_num):
        line = lines[i]
        c2w = np.array(list(map(float, line.split()))).reshape(4, 4)
        # 有点坑，下面这两行给的示例代码里有，但带上这两行会使得外参变换出错
        # c2w[:3, 1] *= -1
        # c2w[:3, 2] *= -1
        poses.append(c2w)
    
    # # 创建动画
    # poses = np.array(poses)
    # poses = poses[:10]
    # fig = plt.figure()
    # ax = fig.add_subplot(111, projection='3d')
    # ani = FuncAnimation(fig, tool.update, frames=len(poses), fargs=(ax, poses),
    #                     interval=50, repeat=True)
    # plt.show()

    # 加载第一组数据
    im_1st = cv2.imread(os.path.join(data_path, 'frame000000.jpg'))
    depth_1st = cv2.imread(os.path.join(data_path, 'depth000000.png'), cv2.IMREAD_UNCHANGED)
    depth_1st = depth_1st / png_depth_scale  # 看起来单位是m
    points, colors = tool.image2clound(depth_1st, im_1st, F, poses[0])
    points = [points]
    colors = [colors]
    total_size = points[0].nbytes + colors[0].nbytes
    down_rate_acc = 1  # 目前累计的降采样率

    for i in tqdm.tqdm(range(data_num), desc=f'montage'):
        
        # if i > 100:
        #     break

        now_im = cv2.imread(os.path.join(data_path, 'frame' + str(i).zfill(6) + '.jpg'))
        now_depth = cv2.imread(os.path.join(data_path, 'depth' + str(i).zfill(6) + '.png'), cv2.IMREAD_UNCHANGED)
        now_depth = now_depth / png_depth_scale
        now_points, now_color = tool.image2clound(now_depth, now_im, F, poses[i])
        now_size = now_points.nbytes + now_color.nbytes
        # 防止爆内存，限制点云大小
        if total_size + now_size > MEM_BOUND:
            points, colors = tool.ds_point_ratio(points, colors, DS_STEP)
            total_size *= DS_STEP
            down_rate_acc *= DS_STEP
            now_points, now_color = tool.ds_point_ratio(now_points, now_color, down_rate_acc)
            now_size *= down_rate_acc
        points.append(now_points)
        colors.append(now_color)
        total_size += now_size

    points = np.vstack(points)
    colors = np.vstack(colors)
    tool.visualize_with_color(points, colors)
    out = np.hstack((points, colors))
    out_path = os.path.join(ROOT, 'output', 'glob_point_color.npy')
    np.save(out_path, out)


