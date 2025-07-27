from pathlib import Path
import imageio, os, cv2, trimesh, sys, tool
sys.path.append(".")
import numpy as np
from ultralytics import YOLO
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator, SamPredictor
import matplotlib.pyplot as plt


def show_mask(mask, ax, random_color=False):
    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
    else:
        color = np.array([30/255, 144/255, 255/255, 0.6])
    h, w = mask.shape
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    ax.imshow(mask_image)

def get_plane(point_cloud):
    max_inliers=0
    inlier_threshold=20.0
    for i in range(1000):
        inds_cur=np.random.permutation(point_cloud.shape[0])[:3]
        cur_sample_points = point_cloud[inds_cur,:]
        cur_sample_points = np.concatenate((cur_sample_points, np.ones((3, 1))), axis=1)
        plane=(np.linalg.svd(cur_sample_points)[2][-1,:])
        plane = plane / np.linalg.norm(plane[:3])
        inliers=np.sum(np.abs(point_cloud @ plane[:3] + plane[3]) < inlier_threshold)
        
        if inliers>max_inliers:
            best_inlier_inds=np.abs(point_cloud @ plane[:3] + plane[3]) < inlier_threshold
            bestplane=plane
            max_inliers=inliers
            print(max_inliers)
    return best_inlier_inds, bestplane

ROOT = os.path.dirname(__file__)

if __name__ == '__main__':



    name = '000199'
    depth_path = os.path.join(ROOT, 'data', 'results', 'depth' + name + '.png')
    image_path = os.path.join(ROOT, 'data', 'results', 'frame' + name + '.jpg')

    # depth_path = '0000052-000001701832.png'
    # depth_data=imageio.v2.imread(depth_path)  # 在原工程中，png深度图这里读出来都是以mm为单位
    # depth_data = depth_data / 1000 * 50
    # depth_data = np.clip(depth_data, 0, 255).astype(dtype=np.uint8)
    # cv2.imshow('depth', depth_data)
    # cv2.waitKey(0)
    # print()

    depth_image = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    image = cv2.imread(image_path)
    # cv2.imshow('show', image)
    # cv2.waitKey(0)

    # 读取数据集
    data_path = os.path.join(ROOT, 'data', 'results')
    data_names = os.listdir(data_path)
    data_num = int(len(data_names) / 2)

    poses = []
    pose_path = os.path.join(ROOT, 'data', 'traj.txt')
    with open(pose_path, "r") as f:
        lines = f.readlines()
    for pose_index in range(data_num):
        line = lines[pose_index]
        c2w = np.array(list(map(float, line.split()))).reshape(4, 4)
        poses.append(c2w)
    # T = poses[int(name)]
    # T[:3, 3] = 0
    T = np.eye(4)

    camera_param = tool.read_config_to_dict(os.path.join(ROOT, 'data', 'camera.txt'))
    F = np.array([[camera_param['fx'], 0, camera_param['cx']],
                  [0, camera_param['fy'], camera_param['cy']],
                  [0, 0, 1]])
    png_depth_scale = camera_param['png_depth_scale']

    out_dir = os.path.join(ROOT, 'output', 'sds')
    depth_image = np.astype(depth_image / png_depth_scale * 1000, np.uint16)

    # 裁剪到640x480
    anchor = np.array([(1200 - 640) / 2, (680 - 480) / 2], dtype=np.uint32)
    depth_crop = depth_image[anchor[1]:anchor[1] + 480, anchor[0]:anchor[0] + 640].copy()
    cv2.imshow('crop', np.astype(depth_crop / 1e3 * 50, np.uint8))
    cv2.waitKey(0)
    imageio.imwrite(os.path.join(out_dir, '00000.png'), np.squeeze(depth_crop))

    # 获取掩模
    # YOLO预测box
    model = YOLO(os.path.join(ROOT, 'weight', 'yolo11x_tuned.pt'))
    print('YOLO loaded')
    names = model.names

    # 加载SAM模型
    sam_checkpoint = os.path.join(ROOT, 'weight', 'sam_vit_h_4b8939.pth')
    model_type = "vit_h"
    device = "cpu"
    print('start to load SAM')
    sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
    sam.to(device=device)
    predictor = SamPredictor(sam)
    print('SAM loaded')

    # YOLO预测box
    results = model.predict(image, verbose=False)
    # yolo_res = results[0].plot()
    # cv2.imshow('yolo', yolo_res)
    # cv2.waitKey(0)
    xyxy = results[0].boxes.xyxy.cpu()
    classes = results[0].boxes.cls.int().cpu().numpy()  # [mask_index].item()
    target_idx = np.where(classes == 3)[0][0]
    xyxy = xyxy[target_idx]

    # 嵌入图片embedding
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    print('encoding image')
    predictor.set_image(image_rgb)
    print('encoding done')

    transformed_boxes = predictor.transform.apply_boxes_torch(xyxy, image_rgb.shape[:2])
    if not device == 'cpu':
        transformed_boxes = transformed_boxes.to('cuda')
    masks, _, _ = predictor.predict_torch(
        point_coords=None,
        point_labels=None,
        boxes=transformed_boxes,
        multimask_output=False,
    )
    mask = masks.to('cpu').numpy()  # shape = (1, 1, 680, 1200)
    mask = np.squeeze(mask, axis=(0, 1))
    
    # # 可视化分割结果
    # plt.figure(figsize=(10, 10))
    # plt.imshow(image_rgb)
    # show_mask(mask, plt.gca())
    # plt.axis('off')
    # plt.show()

    depth_seg = np.zeros_like(depth_image, np.uint16)
    depth_seg[mask] = depth_image[mask]
    depth_seg_crop = depth_seg[anchor[1]:anchor[1] + 480, anchor[0]:anchor[0] + 640].copy()
    imageio.imwrite(os.path.join(out_dir, '00000_segmented.png'), np.squeeze(depth_seg_crop))

    point_cloud_m = tool.depth2cloud(depth_image, F, T, mask)
    tool.visualize(point_cloud_m)
    trimesh.PointCloud(point_cloud_m).export(os.path.join(out_dir, "00000.ply"))

    # 估计地面点云
    floor_mask = np.zeros(depth_image.shape, dtype=np.bool)
    floor_mask[200:, :] = True
    point_cloud_f = tool.depth2cloud(depth_image, F, T, floor_mask)
    print('start to estimate floor')
    floor_idx, plane_param = get_plane(point_cloud_f)
    print('floor solved')

    trimesh.PointCloud(point_cloud_f[floor_idx]).export(os.path.join(out_dir, "segmented_plane.obj"))
    np.save(os.path.join(out_dir, "00000.npy"), plane_param)
    tool.visualize(point_cloud_f, floor_idx)
   