import numpy as np
import open3d as o3d
import os

ROOT = os.path.dirname(__file__)
TREE_DEPTH = 12
WORKER_NUM = 3
RADIUS_NORMAL = 0.1
NN_NUM_NORMAL = 30
NN_NUM_NORMAL2 = 10

if __name__ == '__main__':
    out_path = os.path.join(ROOT, 'output')
    if "points_normals.ply" not in os.listdir(out_path):
        print("no 'points_normals.ply', init one.")

        points = np.load(os.path.join(ROOT, 'output', 'glob_point_color.npy'))
        points = points[:, :3]
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        del points
        # 估计法线
        print('start to estimat normal vector')
        pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=RADIUS_NORMAL, max_nn=NN_NUM_NORMAL))
        print('normal vector estimation done')
        pcd.orient_normals_consistent_tangent_plane(k=NN_NUM_NORMAL2)
        print('oruentation tuning done')
    
        o3d.io.write_point_cloud(os.path.join(out_path, "points_normals.ply"), pcd)
    else:
        print("find a 'points_normals.ply', loading")
        pcd = o3d.io.read_point_cloud(os.path.join(out_path, "points_normals.ply"))

    # 泊松重建
    print('start to create mesh')
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=TREE_DEPTH, n_threads=WORKER_NUM)
    print('mesh generation done')
    # # 可视化mesh
    # o3d.visualization.draw_geometries([mesh])
    # 存储算出来的mesh
    vertices = mesh.vertices
    vertices_numpy = np.asarray(vertices)
    triangles_numpy = np.asarray(mesh.triangles)
    np.save(os.path.join(out_path, 'vertices.npy'), vertices_numpy)
    np.save(os.path.join(out_path, 'triangles.npy'), triangles_numpy)
    