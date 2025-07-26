import sys, cv2, os, tool, shutil
sys.path.append(".")
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator, SamPredictor
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO
from tqdm import tqdm
from sklearn.cluster import DBSCAN

MEM_BOUND = 50 * 2**20  # 限制数据内存占用为2G
BYTE2M = 2**20
DS_STEP = 0.8
GRED_TH = 0.4
ESP = 0.1
NEIGHBOUR_TH = 10
SMALL_TH = 0.1
TREE_DEPTH = 12
WORKER_NUM = 10
NN_NUM_NORMAL = 30
NN_NUM_NORMAL2 = 10
RADIUS_NORMAL = 0.1
POINTS_LINIT = 5e4

def show_mask(mask, ax, random_color=False):
    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
    else:
        color = np.array([30/255, 144/255, 255/255, 0.6])
    h, w = mask.shape[-2:]
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    ax.imshow(mask_image)
    
def show_points(coords, labels, ax, marker_size=375):
    pos_points = coords[labels==1]
    neg_points = coords[labels==0]
    ax.scatter(pos_points[:, 0], pos_points[:, 1], color='green', marker='*', s=marker_size, edgecolor='white', linewidth=1.25)
    ax.scatter(neg_points[:, 0], neg_points[:, 1], color='red', marker='*', s=marker_size, edgecolor='white', linewidth=1.25)   
    
def show_box(box, ax):
    x0, y0 = box[0], box[1]
    w, h = box[2] - box[0], box[3] - box[1]
    ax.add_patch(plt.Rectangle((x0, y0), w, h, edgecolor='green', facecolor=(0,0,0,0), lw=2)) 

def get_segmatic_cloud(detct_model:YOLO, seg_model:SamPredictor, image:np.ndarray, depth:np.ndarray, F:np.ndarray, T:np.ndarray, device='cpu'):
    # YOLO预测box
    results = detct_model.predict(image, verbose=False)
    xyxy = results[0].boxes.xyxy.cpu()

    # 嵌入图片embedding
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    seg_model.set_image(image)

    transformed_boxes = seg_model.transform.apply_boxes_torch(xyxy, image.shape[:2])
    if not device == 'cpu':
        transformed_boxes = transformed_boxes.to('cuda')
    masks, _, _ = seg_model.predict_torch(
        point_coords=None,
        point_labels=None,
        boxes=transformed_boxes,
        multimask_output=False,
    )
    masks = masks.to('cpu').numpy()
    points = []
    for mask_index in range(masks.shape[0]):
        # 对分割边缘做细致处理
        mask = masks[mask_index, :, :]
        now_points = tool.depth2cloud(depth, F, T, mask)

        # 去除小目标
        points_mask = tool.remove_outliers(now_points, ESP, NEIGHBOUR_TH, SMALL_TH)
        now_points = now_points[points_mask]
        # tool.visualize(now_points)

        class_num = results[0].boxes.cls.int()[mask_index].item()
        class_column = np.ones((now_points.shape[0], 1)) * class_num
        now_points = np.hstack((now_points, class_column))
        points.append(now_points)
    points = np.vstack(points)
    # tool.visualize(points[:, :3], points[:, -1], False)
    return points

ROOT = os.path.dirname(__file__)
if __name__ == '__main__':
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

    # YOLO预测box
    model = YOLO(os.path.join(ROOT, 'weight', 'yolo11x_tuned.pt'))
    names = model.names
    # class_num = results[0].boxes.cls.int()[mask_index].item()

    # 加载SAM模型
    sam_checkpoint = os.path.join(ROOT, 'weight', 'sam_vit_h_4b8939.pth')
    model_type = "vit_h"
    device = "cpu"
    sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
    sam.to(device=device)
    predictor = SamPredictor(sam)
    print('SAM loaded')

    points = []
    total_size = 0
    down_rate_acc = 1  # 目前累计的降采样率

    for fram_index in tqdm(range(data_num), desc=f'montage'):

        # if fram_index < 1000:
        #     continue
        
        # if fram_index > 5:
        #     break

        now_im = cv2.imread(os.path.join(data_path, 'frame' + str(fram_index).zfill(6) + '.jpg'))
        now_depth = cv2.imread(os.path.join(data_path, 'depth' + str(fram_index).zfill(6) + '.png'), cv2.IMREAD_UNCHANGED)
        now_depth = now_depth / png_depth_scale
        now_points = get_segmatic_cloud(model, predictor, now_im, now_depth, F, poses[fram_index])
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
    del predictor
    # tool.visualize(points[:, :3], points[:, 3])
    
    # out_path = os.path.join(ROOT, 'output', 'glob_point_color.npy')
    # np.save(out_path, points)

    # 同语义类内进行实例分割
    labels = np.unique(points[:, 3])
    dbscan = DBSCAN(eps=ESP, min_samples=NEIGHBOUR_TH, n_jobs=WORKER_NUM)
    out_path = os.path.join(ROOT, 'output', 'instance2')
    shutil.rmtree(out_path, ignore_errors=True)
    for label in tqdm(labels, desc='semantic'):
        instance_point = points[points[:, 3] == label]
        # 限制点数在1w以内
        origin_num = instance_point.shape[0]
        if origin_num > POINTS_LINIT:
            ds_rate = POINTS_LINIT / origin_num
            instance_point = tool.ds_point_ratio(instance_point, ds_rate)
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
        for ins_index, ins in tqdm(enumerate(instance_label), desc='instance'):
            if ins == -1:
                continue
            single_ins_pt = instance_point[clusters == ins]
            np.save(os.path.join(out_path, name, str(ins_index) + '.npy'), single_ins_pt[:, :3])