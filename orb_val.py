import os
import numpy as np
from scipy.spatial.transform import Rotation as R
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import proj3d


ROOT = os.path.dirname(__file__)

class Arrow3D(FancyArrowPatch):
    def __init__(self, xs, ys, zs, *args, **kwargs):
        super().__init__((0, 0), (0, 0), *args, **kwargs)
        self._verts3d = xs, ys, zs

    def do_3d_projection(self, renderer=None):
        xs3d, ys3d, zs3d = self._verts3d
        xs, ys, zs = proj3d.proj_transform(xs3d, ys3d, zs3d, self.axes.M)
        self.set_positions((xs[0], ys[0]), (xs[1], ys[1]))
        return min(zs)

def draw_3d_vector(ax, x, y, z, dx, dy, dz, color='b'):
    arrowprops = dict(mutation_scale=20, lw=2, arrowstyle="->", color=color)
    a = Arrow3D([x, x+dx], [y, y+dy], [z, z+dz], **arrowprops)
    ax.add_artist(a)


if __name__ == '__main__':

    camera_traj = np.loadtxt(os.path.join(ROOT, 'data', 'CameraTrajectory.txt')).astype(np.float32)
    camera_traj = camera_traj[:, 1:]

    fram_num = camera_traj.shape[0]
    # for fram_idx in range(fram_num):
    #     t_vec = camera_traj[fram_idx, :3]
    #     q_vec = camera_traj[fram_idx, :4]
    #     rot_matrix = R.from_quat(q_vec).as_matrix()
    x = camera_traj[:, 0].reshape(-1)
    y = camera_traj[:, 1].reshape(-1)
    z = camera_traj[:, 2].reshape(-1)

    gt_traj = np.loadtxt(os.path.join(ROOT, 'data', 'traj.txt')).astype(np.float32)

    # 将坐标转换回世界系
    trans = gt_traj[0, :].reshape([4, 4])
    orb_xyz = camera_traj[:, :3]
    ones_column = np.ones((orb_xyz.shape[0], 1))
    orb_xyz = np.hstack((orb_xyz, ones_column))
    orb_xyz = orb_xyz @ trans.T
    
    x = orb_xyz[:, 0]
    y = orb_xyz[:, 1]
    z = orb_xyz[:, 2]

    x_gt = gt_traj[:, 3]
    y_gt = gt_traj[:, 7]
    z_gt = gt_traj[:, 11]

    x_100 = orb_xyz[:100, 0]
    y_100 = orb_xyz[:100, 1]
    z_100 = orb_xyz[:100, 2]

    x_gt100 = gt_traj[:100, 3]
    y_gt100 = gt_traj[:100, 7]
    z_gt100 = gt_traj[:100, 11]

    fig = plt.figure()
    ax = fig.add_subplot(121, projection='3d')
    ax.plot(x, y, z, color='blue', label='orb')
    ax.plot(x_gt, y_gt, z_gt, color='red', label='ground true')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.legend()
    ax.set_title('Total Trajectory')

    ax = fig.add_subplot(122, projection='3d')
    ax.plot(x_100, y_100, z_100, color='blue', label='orb')
    ax.plot(x_gt100, y_gt100, z_gt100, color='red', label='ground true')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.legend()
    ax.set_title('100 Frams Trajectory')

    key_idx = [0, 25, 50, 75]
    for idx in key_idx:
        gt_mat = gt_traj[idx, :].reshape([4, 4])
        point_gt = np.array(gt_mat[:3, 3]).reshape(-1)
        scale_gt = 0.3
        scale = 0.2
        xa_gt = gt_mat[:3, 0].reshape(-1) * scale_gt
        ya_gt = gt_mat[:3, 1].reshape(-1) * scale_gt
        za_gt = gt_mat[:3, 2].reshape(-1) * scale_gt
        draw_3d_vector(ax, point_gt[0], point_gt[1], point_gt[2], xa_gt[0], xa_gt[1], xa_gt[2], color='red')
        draw_3d_vector(ax, point_gt[0], point_gt[1], point_gt[2], ya_gt[0], ya_gt[1], ya_gt[2], color='red')
        draw_3d_vector(ax, point_gt[0], point_gt[1], point_gt[2], za_gt[0], za_gt[1], za_gt[2], color='red')

        ptx, pty, ptz = [x[idx], y[idx], z[idx]]
        q = camera_traj[idx, 3:]
        rot_matrix = R.from_quat(q).as_matrix()
        # rot_matrix = np.linalg.inv(rot_matrix)
        rot_matrix = trans[:3, :3] @ rot_matrix * scale
        draw_3d_vector(ax, ptx, pty, ptz, rot_matrix[0, 0], rot_matrix[1, 0], rot_matrix[2, 0], color='blue')
        draw_3d_vector(ax, ptx, pty, ptz, rot_matrix[0, 1], rot_matrix[1, 1], rot_matrix[2, 1], color='blue')
        draw_3d_vector(ax, ptx, pty, ptz, rot_matrix[0, 2], rot_matrix[1, 2], rot_matrix[2, 2], color='blue')

        ax.set_xlim(3, 4)
        ax.set_ylim(0.25, 1.25)
        ax.set_zlim(0, 1)
        
    plt.show()
