import numpy as np
import os, tool, trimesh
import open3d as o3d

ROOT = os.path.dirname(__file__)
if __name__ == '__main__':
    # # 可视化全局网络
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
    # vis = o3d.visualization.Visualizer()
    # vis.create_window(window_name="Global Points")
    # opt = vis.get_render_option()
    # opt.mesh_show_back_face = True  # 显示背面
    # vis.add_geometry(mesh)
    # vis.run()
    # vis.destroy_window()

    # # 全局点云可视化
    # points_path = os.path.join(ROOT, 'output', 'glob_point_color.npy')
    # points = np.load(points_path)
    # color = points[:, 3:6]
    # points = points[:, :3]
    # tool.visualize_with_color(points, color, with_axis=False)

    # 实例可视化
    the_path = os.path.join(ROOT, 'output', 'instance2')
    semantic = os.listdir(the_path)
    for sem in semantic:
        sem_path = os.path.join(the_path, sem)
        instance = os.listdir(sem_path)
        ins_num = int(len(instance) / 4)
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
            tool.visualize(points, with_axis=False)

            vertices_path = os.path.join(sem_path, str(ins_id + idx_bias) + '_vertices.npy')
            triangles_path = os.path.join(sem_path, str(ins_id + idx_bias) + '_triangles.npy')
            normals_path = os.path.join(sem_path, str(ins_id + idx_bias) + '_normals.npy')
            vertices = np.load(vertices_path)
            # tool.visualize(vertices)
            triangles = np.load(triangles_path)
            normals = np.load(normals_path)
            normals = -normals
            mesh = o3d.geometry.TriangleMesh()
            mesh.vertices = o3d.utility.Vector3dVector(vertices)
            mesh.triangles = o3d.utility.Vector3iVector(triangles)
            mesh.vertex_normals = o3d.utility.Vector3dVector(normals)
            mesh.compute_vertex_normals()

            vis = o3d.visualization.Visualizer()
            vis.create_window(window_name="Mesh Debug")
            opt = vis.get_render_option()
            opt.mesh_show_back_face = True  # 显示背面
            vis.add_geometry(mesh)
            vis.run()
            vis.destroy_window()
            # o3d.visualization.draw_geometries([mesh], window_name="Loaded Mesh")

    # # 这是第四问地板点云估计的可视化
    # loaded_pc = trimesh.load(r'E:\code_py\reconstruct\output\sds\segmented_plane.obj')
    # points = loaded_pc.vertices
    # print("点云形状:", points.shape)  # 应为 (N, 3)
    # print("坐标范围 X:", np.min(points[:, 0]), np.max(points[:, 0]))
    # print("坐标范围 Y:", np.min(points[:, 1]), np.max(points[:, 1]))
    # print("坐标范围 Z:", np.min(points[:, 2]), np.max(points[:, 2]))
    # tool.visualize(points)

    # # 加载 .obj 文件
    # mesh = trimesh.load(os.path.join(ROOT, 'output', 'df_ep0800__surface.obj'))  # 替换为你的文件路径

    # # 检查数据
    # print("顶点数:", len(mesh.vertices))  # 输出顶点数量
    # print("面数:", len(mesh.faces))      # 输出三角形面数量

    # mesh_o3d = o3d.geometry.TriangleMesh()
    # mesh_o3d.vertices = o3d.utility.Vector3dVector(mesh.vertices)
    # mesh_o3d.triangles = o3d.utility.Vector3iVector(mesh.faces)
    # vis = o3d.visualization.Visualizer()
    # vis.create_window(window_name="Mesh Debug")
    # opt = vis.get_render_option()
    # opt.mesh_show_back_face = True  # 显示背面
    # vis.add_geometry(mesh_o3d)
    # vis.run()
    # vis.destroy_window()