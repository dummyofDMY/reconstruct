import numpy as np
import os, tool
import open3d as o3d

ROOT = os.path.dirname(__file__)
if __name__ == '__main__':
    # # mesh可视化
    # mesh_path = os.path.join(ROOT, 'output')
    # vertices = np.load(os.path.join(mesh_path, "vertices.npy"))
    # triangles = np.load(os.path.join(mesh_path, "triangles.npy"))
    # print('mesh loaded')
    # mesh = o3d.geometry.TriangleMesh()
    # mesh.vertices = o3d.utility.Vector3dVector(vertices)
    # mesh.triangles = o3d.utility.Vector3iVector(triangles)
    # print('start to estimate normal vector')
    # mesh.compute_vertex_normals()
    # print('normal vector estimation done')
    # o3d.visualization.draw_geometries([mesh], window_name="Loaded Mesh")

    # # 点云可视化
    # points_path = os.path.join(ROOT, 'output', 'glob_point_color.npy')
    # points = np.load(points_path)
    # color = points[:, 3:6]
    # points = points[:, :3]
    # tool.visualize_with_color(points, color)

    # 实例可视化
    the_path = os.path.join(ROOT, 'output', 'instance')
    semantic = os.listdir(the_path)
    for sem in semantic:
        sem_path = os.path.join(the_path, sem)
        instance = os.listdir(sem_path)
        ins_num = int(len(instance) / 3)
        idx_bias = 0
        for ins_id in range(ins_num):
            print(f'{sem = }, {ins_id = }')
            point_path = os.path.join(sem_path, str(ins_id + idx_bias) + '.npy')
            try:
                points = np.load(point_path)
            except:
                idx_bias = 1
                point_path = os.path.join(sem_path, str(ins_id + idx_bias) + '.npy')
                points = np.load(point_path)
            tool.visualize(points)

            vertices_path = os.path.join(sem_path, str(ins_id + idx_bias) + '_vertices.npy')
            triangles_path = os.path.join(sem_path, str(ins_id + idx_bias) + '_triangles.npy')
            vertices = np.load(vertices_path)
            tool.visualize(vertices)
            triangles = np.load(triangles_path)
            mesh = o3d.geometry.TriangleMesh()
            mesh.vertices = o3d.utility.Vector3dVector(vertices)
            mesh.triangles = o3d.utility.Vector3iVector(triangles)
            mesh.compute_vertex_normals()
            o3d.visualization.draw_geometries([mesh], window_name="Loaded Mesh")