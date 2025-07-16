# import dataset
import open3d as o3d
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D
from ultralytics import YOLO
from sklearn.neighbors import NearestNeighbors
import torch.nn.functional as nnF
from sklearn.cluster import DBSCAN
import tool, cv2, os, tqdm, sys, shutil
sys.path.append(".")

MEM_BOUND = 100 * 2**20  # 限制数据内存占用为2G
BYTE2M = 2**20
DS_STEP = 0.8
GRED_TH = 0.4
ESP = 0.1
NEIGHBOUR_TH = 10
SMALL_TH = 0.1
TREE_DEPTH = 12
WORKER_NUM = 2
NN_NUM_NORMAL = 30
NN_NUM_NORMAL2 = 10
RADIUS_NORMAL = 0.1

ROOT = os.path.dirname(__file__)

def get_segmatic_cloud(model:YOLO, image:np.ndarray, depth:np.ndarray, F:np.ndarray, T:np.ndarray):
    
    results = model.predict(image, verbose=False)
    masks = results[0].masks.data
    xyxy = results[0].boxes.xyxy.cpu().numpy().reshape(-1)
    xyxy = [int(num) for num in xyxy]
    box_num = int(len(xyxy) / 4)
    xyxy = [xyxy[anchor*4:anchor*4 + 4] for anchor in range(box_num)]
    # 去padding
    h, w = masks.shape[-2:]
    pad_w = 0
    pad_h = (384 - 640 / 1200 * 680) / 2
    top = int(pad_h)
    left = int(pad_w)
    bottom = int(h - pad_h)
    right = int(w - pad_w)
    masks_nopad = masks[:, top:bottom, left:right]  # [N, H_pad, W_pad]

    # 缩放回原图尺寸
    resized_masks = nnF.interpolate(
        masks_nopad.unsqueeze(1).float(),  # [N, 1, H, W]
        size=[680, 1200],  # (680, 1200)
        mode='bilinear',
        align_corners=False
    ).squeeze(1) > 0.5

    resized_masks = resized_masks.cpu().numpy()

    points = []
    for mask_index in range(resized_masks.shape[0]):
        # 对分割边缘做细致处理
        mask = resized_masks[mask_index, :, :]

        # 提取掩模区域及其对应的图像区域
        now_xyxy = xyxy[mask_index]
        depth_region = depth[now_xyxy[1]:now_xyxy[3], now_xyxy[0]:now_xyxy[2]].astype(np.float32)
        mask_roi = mask[now_xyxy[1]:now_xyxy[3], now_xyxy[0]:now_xyxy[2]]

        # 使用 Sobel 算子分别提取 X 和 Y 方向梯度
        grad_x = cv2.Sobel(depth_region, ddepth=cv2.CV_32F, dx=1, dy=0, ksize=3)
        grad_y = cv2.Sobel(depth_region, ddepth=cv2.CV_32F, dx=0, dy=1, ksize=3)
        abs_grad_x = np.abs(grad_x)
        abs_grad_y = np.abs(grad_y)
        grad = abs_grad_x + abs_grad_y
        grad_mask = grad > GRED_TH
        # cv2.imshow('grad_mask', (grad_mask * 255).astype(np.uint8))
        refined_mask_roi = mask_roi & ~grad_mask

        # 形态学操作，腐蚀掉小边
        refined_mask_roi = (refined_mask_roi * 255).astype(np.uint8)
        image[now_xyxy[1]:now_xyxy[3], now_xyxy[0]:now_xyxy[2]] = \
        cv2.bitwise_and(image[now_xyxy[1]:now_xyxy[3], now_xyxy[0]:now_xyxy[2]],
                        image[now_xyxy[1]:now_xyxy[3], now_xyxy[0]:now_xyxy[2]], mask=refined_mask_roi)
        # cv2.imshow('RGB', image)
        # cv2.imshow('origin', refined_mask_roi)
        kernel = np.ones((3,3), np.uint8)
        refined_mask_roi = cv2.morphologyEx(refined_mask_roi, cv2.MORPH_OPEN, kernel, iterations=4)
        # refined_mask_roi = cv2.erode(refined_mask_roi, kernel, iterations=3)
        # refined_mask_roi = cv2.dilate(refined_mask_roi, kernel, iterations=1)
        # cv2.imshow('refined', refined_mask_roi)
        # cv2.waitKey(0)


        depth_roi = np.zeros_like(depth, dtype=np.float32)
        depth_roi[now_xyxy[1]:now_xyxy[3], now_xyxy[0]:now_xyxy[2]] = depth[now_xyxy[1]:now_xyxy[3], now_xyxy[0]:now_xyxy[2]]


        class_num = results[0].boxes.cls.int()[mask_index].item()
        refined_mask = np.zeros_like(depth, dtype=np.bool_)
        refined_mask[now_xyxy[1]:now_xyxy[3], now_xyxy[0]:now_xyxy[2]] = refined_mask_roi[:, :, np.newaxis]
        now_points = tool.depth2cloud(depth, F, T, refined_mask)

        # 去除小目标
        points_mask = tool.remove_outliers(now_points, ESP, NEIGHBOUR_TH, SMALL_TH)
        now_points = now_points[points_mask]
        # tool.visualize(now_points)

        class_column = np.ones((now_points.shape[0], 1)) * class_num
        now_points = np.hstack((now_points, class_column))
        points.append(now_points)
    points = np.vstack(points)
    return points

if __name__ == "__main__":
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
    for pose_index in range(data_num):
        line = lines[pose_index]
        c2w = np.array(list(map(float, line.split()))).reshape(4, 4)
        poses.append(c2w)

    # 加载YOLO
    model = YOLO(os.path.join(ROOT, 'weight', 'yolo11x-seg.pt'))
    print('YOLO done')

    # # 加载第一组数据
    # im_1st = cv2.imread(os.path.join(data_path, 'frame000000.jpg'))
    # depth_1st = cv2.imread(os.path.join(data_path, 'depth000000.png'), cv2.IMREAD_UNCHANGED)
    # depth_1st = depth_1st / png_depth_scale  # 看起来单位是m
    # points, colors = tool.image2clound(depth_1st, im_1st, F, poses[0])
    points = []
    total_size = 0
    down_rate_acc = 1  # 目前累计的降采样率

    for fram_index in tqdm.tqdm(range(data_num), desc=f'montage'):

        # if fram_index < 1900:
        #     continue
        
        if fram_index > 5:
            break

        now_im = cv2.imread(os.path.join(data_path, 'frame' + str(fram_index).zfill(6) + '.jpg'))
        now_depth = cv2.imread(os.path.join(data_path, 'depth' + str(fram_index).zfill(6) + '.png'), cv2.IMREAD_UNCHANGED)
        now_depth = now_depth / png_depth_scale
        now_points = get_segmatic_cloud(model, now_im,now_depth, F, poses[fram_index])
        # 这里需要保证每帧降采样率一样
        now_points = tool.ds_point_ratio(now_points, down_rate_acc)
        points.append(now_points)

        # 防止爆内存，限制点云大小
        total_size = sum([pt.nbytes for pt in points])
        if total_size > MEM_BOUND:
            points = tool.ds_point_ratio(points, DS_STEP)
            down_rate_acc *= DS_STEP

    points = np.vstack(points)
    print('all points has been loaded')
    names = model.names
    del model
    tool.visualize(points[:, :3], points[:, 3])
    
    # out_path = os.path.join(ROOT, 'output', 'glob_point_color.npy')
    # np.save(out_path, points)

    # 同语义类内进行实例分割
    labels = np.unique(points[:, 3])
    dbscan = DBSCAN(eps=ESP, min_samples=NEIGHBOUR_TH, n_jobs=WORKER_NUM)
    out_path = os.path.join(ROOT, 'output', 'instance')
    shutil.rmtree(out_path, ignore_errors=True)
    for label in tqdm.tqdm(labels, desc='semantic'):
        instance_point = points[points[:, 3] == label]
        instance_size = instance_point.shape[0]
        clusters = dbscan.fit_predict(instance_point)
        # 筛一遍实例，把太小的给去掉
        instance_label, instance_point_num = np.unique(clusters, return_counts=True)
        for ins_label, count in zip(instance_label, instance_point_num):
            if ins_label == -1:
                continue
            if count < instance_size * SMALL_TH:
                clusters[clusters == ins_label] = -1
        
        instance_label = np.unique(clusters)
        name = names[label]
        os.makedirs(os.path.join(out_path, name), exist_ok=True)
        for ins_index, ins in tqdm.tqdm(enumerate(instance_label), desc='instance'):
            if ins == -1:
                continue
            single_ins_pt = instance_point[clusters == ins]
            np.save(os.path.join(out_path, name, str(ins_index) + '.npy'), single_ins_pt[:, :3])

            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(single_ins_pt[:, :3])
            del single_ins_pt
            # 估计法线
            pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=RADIUS_NORMAL, max_nn=NN_NUM_NORMAL))
            pcd.orient_normals_consistent_tangent_plane(k=NN_NUM_NORMAL2)

            mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=TREE_DEPTH, n_threads=WORKER_NUM)
            vertices = mesh.vertices
            vertices_numpy = np.asarray(vertices)
            triangles_numpy = np.asarray(mesh.triangles)
            np.save(os.path.join(out_path, name, str(ins_index) +  '_vertices.npy'), vertices_numpy)
            np.save(os.path.join(out_path, name, str(ins_index) +  '_triangles.npy'), triangles_numpy)
            del pcd
            del vertices_numpy
            del triangles_numpy
