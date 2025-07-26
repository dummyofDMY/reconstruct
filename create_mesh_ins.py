import numpy as np
import open3d as o3d
import os
from tqdm import tqdm

ROOT = os.path.dirname(__file__)
TREE_DEPTH = 14
WORKER_NUM = 3
RADIUS_NORMAL = 0.1
NN_NUM_NORMAL = 30
NN_NUM_NORMAL2 = 10
DENSITY_TH = 0.05

# 写成函数只是为了方便变量销毁
def create_mesh(point_path, vertices_path, triangles_path, normals_path):
    points = np.load(point_path)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    del points
    # 估计法线
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=RADIUS_NORMAL, max_nn=NN_NUM_NORMAL))
    pcd.orient_normals_consistent_tangent_plane(k=NN_NUM_NORMAL2)

    # 泊松重建
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=TREE_DEPTH, n_threads=WORKER_NUM)
    vertices = mesh.vertices

    # 估计法线
    mesh.compute_vertex_normals()
    mesh.orient_triangles()

    # 转numpy
    vertices_numpy = np.asarray(vertices)
    triangles_numpy = np.asarray(mesh.triangles)
    normals_numpy = np.asarray(mesh.vertex_normals)

    # 找出密度最高的 95% 顶点
    density_threshold = np.quantile(densities, DENSITY_TH)
    vertices_to_keep = densities > density_threshold

    # 将 mesh 转成三角面索引 + 顶点列表，过滤出在阈值之上的三角面
    idx_map = np.zeros(len(vertices_numpy), dtype=int)
    idx_map[vertices_to_keep] = np.arange(vertices_to_keep.sum())
    new_vertices = vertices_numpy[vertices_to_keep]
    mask_triangles = vertices_to_keep[triangles_numpy].all(axis=1)
    new_triangles = idx_map[triangles_numpy[mask_triangles]]
    new_normals = normals_numpy[vertices_to_keep]

    # 计算法向量方便后期渲染
    filtered_mesh = o3d.geometry.TriangleMesh()
    filtered_mesh.vertices = o3d.utility.Vector3dVector(new_vertices)
    filtered_mesh.triangles = o3d.utility.Vector3iVector(new_triangles)
    filtered_mesh.vertex_normals = o3d.utility.Vector3dVector(new_normals)
    

    # # 可视化mesh
    # o3d.visualization.draw_geometries([mesh])
    # 存储算出来的mesh
    np.save(vertices_path, new_vertices)
    np.save(triangles_path, new_triangles)
    np.save(normals_path, new_normals)
    

if __name__ == '__main__':
    out_path = os.path.join(ROOT, 'output', 'instance2')
    semantic = os.listdir(out_path)
    for sem in tqdm(semantic, desc='semantic'):
        sem_path = os.path.join(out_path, sem)
        instance = os.listdir(sem_path)
        for ins in tqdm(instance, desc='instance'):
            number, ext = ins.split('.')
            if ext != 'npy' or not str.isdigit(number):
                continue
            point_path = os.path.join(sem_path, ins)
            vertices_path = os.path.join(sem_path, number+'_vertices.npy')
            triangles_path = os.path.join(sem_path, number+'_triangles.npy')
            normals_path = os.path.join(sem_path, number+'_normals.npy')
            create_mesh(point_path, vertices_path, triangles_path, normals_path)
    
    