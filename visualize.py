import numpy as np
import os, tool
import open3d as o3d

ROOT = os.path.dirname(__file__)
if __name__ == '__main__':
    # mesh可视化
    mesh_path = os.path.join(ROOT, 'output')
    vertices = np.load(os.path.join(mesh_path, "vertices.npy"))
    triangles = np.load(os.path.join(mesh_path, "triangles.npy"))
    print('mesh loaded')
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    mesh.triangles = o3d.utility.Vector3iVector(triangles)
    print('start to estimate normal vector')
    mesh.compute_vertex_normals()
    print('normal vector estimation done')
    o3d.visualization.draw_geometries([mesh], window_name="Loaded Mesh")

    # # 点云可视化
    # points_path = os.path.join(ROOT, 'output', 'glob_point_color.npy')
    # points = np.load(points_path)
    # color = points[:, 3:6]
    # points = points[:, :3]
    # tool.visualize_with_color(points, color)