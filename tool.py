import open3d as o3d
import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D
from sklearn.cluster import DBSCAN

def remove_outliers(points, esp=0.1, neighbour_num=10, small_th=0.05):
    """
    使用 DBSCAN去除点云中的小目标
    points: 点云数据，形状为 (N, 3) 的 numpy 数组
    esp: 判定为邻居的距离
    neighbour_num: 聚类的点数需要达到这个数才不会被判定为噪点
    small_th: 簇低于这个阈值会被判断为噪点
    return: 有效点的掩模
    """
    point_num = points.shape[0]
    dbscan = DBSCAN(eps=esp, min_samples=neighbour_num, n_jobs=-1)
    clusters = dbscan.fit_predict(points)
    unique_elements, counts_elements = np.unique(clusters, return_counts=True)
    for label, count in zip(unique_elements, counts_elements):
        if label == -1:
            continue
        if count < point_num * small_th:
            clusters[clusters == label] = -1

    return clusters > -1

def update(frame, axes, poses, axis_length=1):
    # 清除当前帧
    axes.cla()

    # 设置坐标轴范围
    xrange = np.array([min(poses[:, 0, 3]), max(poses[:, 0, 3])])
    yrange = np.array([min(poses[:, 1, 3]), max(poses[:, 1, 3])])
    zrange = np.array([min(poses[:, 2, 3]), max(poses[:, 2, 3])])
    tem = np.array([-1, 1])
    axes.set_xlim(xrange + tem)
    axes.set_ylim(yrange + tem)
    axes.set_zlim(zrange + tem)

    # 获取当前帧的变换矩阵 c2w (4x4)
    c2w = poses[frame]

    # 提取平移部分（原点）
    origin = c2w[:3, 3]

    # 提取 x, y, z 轴方向（旋转部分）
    x_axis = c2w[:3, 0]
    y_axis = c2w[:3, 1]
    z_axis = c2w[:3, 2]

    # 绘制 x 轴（红色）
    axes.quiver(*origin, *x_axis, length=axis_length, color='r')
    # 绘制 y 轴（绿色）
    axes.quiver(*origin, *y_axis, length=axis_length, color='g')
    # 绘制 z 轴（蓝色）
    axes.quiver(*origin, *z_axis, length=axis_length, color='b')

    # 添加标题显示帧号
    axes.set_title(f"Frame {frame}")

    axes.set_xlabel('X')
    axes.set_ylabel('Y')
    axes.set_zlabel('Z')

def read_config_to_dict(file_path):
    """
    从txt中读取字典
    file_path: 路径
    """
    config = {}
    with open(file_path, 'r') as file:
        for line in file:
            line = line.split('#')[0].strip()  # 通过split方法分割并去除可能的多余空格
            if ':' in line:
                key, value = line.strip().split(':', 1)
                key = key.strip()
                value = value.strip()
                # 尝试自动判断数据类型
                if value.replace('.', '', 1).isdigit():
                    if '.' in value:
                        value = float(value)
                    else:
                        value = int(value)
                config[key] = value
    return config

def depth2cloud(dp_im:np.ndarray, F:np.ndarray, T:np.ndarray, mask=None):
    """
    图片转点云
    dp_im: 深度图(H*W)，传入前已经scale过了
    F: 内参(3*3)
    T: 外参(4*4)，定义为c2w
    mask: 掩模，得是与dp_im行列数相同的np.ndarray，布尔矩阵
    return: 世界系下的点云(N*6)
    """

    dp_stack = dp_im.reshape(-1, 1)

    H, W = dp_im.shape[:2]
    pix_coordinate = np.zeros([H, W, 2])
    pix_coordinate[:, :, 0] = range(W)
    pix_coordinate[:, :, 1] = np.array(range(H))[:, np.newaxis]
    pix_stack = pix_coordinate.reshape(-1, 2)
    if not mask is None:
        mask = mask.reshape(-1)
        dp_stack = dp_stack[mask]
        pix_stack = pix_stack[mask, :]
    ones_column = np.ones((pix_stack.shape[0], 1))
    pix_homo = np.hstack((pix_stack, ones_column))

    camera_coordinate = pix_homo @ np.linalg.inv(F).T * dp_stack  # 相机系坐标
    # 计算世界系坐标
    ones_column = np.ones((camera_coordinate.shape[0], 1))
    camera_coordinate_aug = np.hstack((camera_coordinate, ones_column))
    world_coordinate = camera_coordinate_aug @ T.T
    world_coordinate = world_coordinate[:, :-1]
    return world_coordinate

def image2cloud(dp_im:np.ndarray, cl_im:np.ndarray, F:np.ndarray, T:np.ndarray):
    """
    图片转点云
    dp_im: 深度图(H*W)，传入前已经scale过了
    cl_im: BGR图(H*W*3)
    F: 内参(3*3)
    T: 外参(4*4)，定义为c2w
    return: 世界系下的彩色点云(N*6)，颜色为RGB
    """
    RGB_im = cv2.cvtColor(cl_im, cv2.COLOR_BGR2RGB)
    dp_stack = dp_im.reshape(-1, 1)
    cl_stack = RGB_im.reshape(-1, 3)
    H, W = dp_im.shape
    pix_coordinate = np.zeros([H, W, 2])
    pix_coordinate[:, :, 0] = range(W)
    pix_coordinate[:, :, 1] = np.array(range(H))[:, np.newaxis]
    pix_stack = pix_coordinate.reshape(-1, 2)
    ones_column = np.ones((pix_stack.shape[0], 1))
    pix_homo = np.hstack((pix_stack, ones_column))

    camera_coordinate = pix_homo @ np.linalg.inv(F).T * dp_stack  # 相机系坐标
    # 计算世界系坐标
    ones_column = np.ones((camera_coordinate.shape[0], 1))
    camera_coordinate_aug = np.hstack((camera_coordinate, ones_column))
    world_coordinate = camera_coordinate_aug @ T.T
    world_coordinate = world_coordinate[:, :-1]
    # world_coordinate = camera_coordinate
    
    # # 可视化点云
    # visualize_with_color(world_coordinate, cl_stack)
    # print()

    return world_coordinate, cl_stack

def visualize(points, labels=None):

    def create_axis(length=10):
        points = [[0, 0, 0], [length, 0, 0], [0, length, 0], [0, 0, length]]
        lines = [[0, 1], [0, 2], [0, 3]]
        colors = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(points)
        line_set.lines = o3d.utility.Vector2iVector(lines)
        line_set.colors = o3d.utility.Vector3dVector(colors)
        return line_set

    def create_sphere_ticks(length=10, step=1, radius=0.05):
        spheres = []
        # X轴刻度
        for x in range(1, length + 1, step):
            sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
            sphere.translate([x, 0, 0])
            sphere.paint_uniform_color([1, 1, 0])  # 黄色
            spheres.append(sphere)
        # Y轴刻度
        for y in range(1, length + 1, step):
            sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
            sphere.translate([0, y, 0])
            sphere.paint_uniform_color([1, 1, 0])
            spheres.append(sphere)
        # Z轴刻度
        for z in range(1, length + 1, step):
            sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
            sphere.translate([0, 0, z])
            sphere.paint_uniform_color([1, 1, 0])
            spheres.append(sphere)
        return spheres

    # 创建并显示
    axis = create_axis(length=5)
    ticks = create_sphere_ticks(length=5, step=1, radius=0.1)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    if not labels is None:
        color_map = np.random.rand(points.shape[0], 3)
        colors = np.zeros((len(labels), 3))
        unique_ids = np.unique(labels)
        for i, id in enumerate(unique_ids):
            colors[labels.reshape(-1) == id] = color_map[i]
        pcd.colors = o3d.utility.Vector3dVector(colors)
    o3d.visualization.draw_geometries([pcd] + [axis] + ticks, window_name="3D Axes with Ticks")

def ds_point_ratio(points, ratio, color=None):
    """
    点云降采样
    points: N×3数组，XYZ坐标
    ratio: 降采样比率
    colors: N×3数组，RGB颜色(0-255范围)
    """
    if type(points) == list:
        for i in range(len(points)):
            num_points = len(points[i])
            num_keep = int(num_points * ratio)
            keep_indices = np.random.choice(num_points, num_keep, replace=False)
            points[i] = points[i][keep_indices]
            if not color is None:
                color[i] = color[i][keep_indices]
        if not color is None:
            return points, color
        else:
            return points
    else:
        num_points = len(points)
        num_keep = int(num_points * ratio)
        keep_indices = np.random.choice(num_points, num_keep, replace=False)
        points = points[keep_indices]
        if not color is None:
            color = color[keep_indices]
            return points, color
        else:
            return points
    
def visualize(points, labels=None):
    def create_axis(length=10):
        points = [[0, 0, 0], [length, 0, 0], [0, length, 0], [0, 0, length]]
        lines = [[0, 1], [0, 2], [0, 3]]
        colors = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(points)
        line_set.lines = o3d.utility.Vector2iVector(lines)
        line_set.colors = o3d.utility.Vector3dVector(colors)
        return line_set

    def create_sphere_ticks(length=10, step=1, radius=0.05):
        spheres = []
        # X轴刻度
        for x in range(1, length + 1, step):
            sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
            sphere.translate([x, 0, 0])
            sphere.paint_uniform_color([1, 1, 0])  # 黄色
            spheres.append(sphere)
        # Y轴刻度
        for y in range(1, length + 1, step):
            sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
            sphere.translate([0, y, 0])
            sphere.paint_uniform_color([1, 1, 0])
            spheres.append(sphere)
        # Z轴刻度
        for z in range(1, length + 1, step):
            sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
            sphere.translate([0, 0, z])
            sphere.paint_uniform_color([1, 1, 0])
            spheres.append(sphere)
        return spheres

    # 创建并显示
    axis = create_axis(length=5)
    ticks = create_sphere_ticks(length=5, step=1, radius=0.1)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    if not labels is None:
        color_map = np.random.rand(points.shape[0], 3)
        colors = np.zeros((len(labels), 3))
        unique_ids = np.unique(labels)
        for i, id in enumerate(unique_ids):
            colors[labels.reshape(-1) == id] = color_map[i]
        pcd.colors = o3d.utility.Vector3dVector(colors)
    o3d.visualization.draw_geometries([pcd] + [axis] + ticks, window_name="3D Axes with Ticks")

def visualize_with_color(points, colors):
    """
    可视化点云
    points: N×3数组，XYZ坐标
    colors: N×3数组，RGB颜色(0-255范围)
    """
    def create_axis(length=10):
        points = [[0, 0, 0], [length, 0, 0], [0, length, 0], [0, 0, length]]
        lines = [[0, 1], [0, 2], [0, 3]]
        colors = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(points)
        line_set.lines = o3d.utility.Vector2iVector(lines)
        line_set.colors = o3d.utility.Vector3dVector(colors)
        return line_set
    
    def create_sphere_ticks(length=10, step=1, radius=0.05):
        spheres = []
        # X轴刻度
        for x in range(1, length + 1, step):
            sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
            sphere.translate([x, 0, 0])
            sphere.paint_uniform_color([1, 0, 0])  # 黄色
            spheres.append(sphere)
        # Y轴刻度
        for y in range(1, length + 1, step):
            sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
            sphere.translate([0, y, 0])
            sphere.paint_uniform_color([0, 1, 0])
            spheres.append(sphere)
        # Z轴刻度
        for z in range(1, length + 1, step):
            sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
            sphere.translate([0, 0, z])
            sphere.paint_uniform_color([0, 0, 1])
            spheres.append(sphere)
        return spheres
    
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    
    # 确保颜色在0-1范围
    colors = colors[:] / 255.0
    pcd.colors = o3d.utility.Vector3dVector(colors)

    # o3d.visualization.draw_geometries([pcd],
    #                                   window_name="Open3D Point Cloud",
    #                                   width=800,
    #                                   height=600,
    #                                   point_show_normal=False)

    # 创建并显示
    axis = create_axis(length=5)
    ticks = create_sphere_ticks(length=5, step=1, radius=0.1)
    
    o3d.visualization.draw_geometries([pcd] + [axis] + ticks,
                                      window_name="Open3D Point Cloud",
                                      width=800,
                                      height=600,
                                      point_show_normal=False)