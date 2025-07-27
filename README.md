# 三维重建
## 工程总体情况介绍
`\data`文件夹下是题目提供的数据集，`\output`下是程序输出的结果以及一些中间数据，下面会单开一节说明各是什么，`segment_anything`与`ultralytics`拷贝自SAM工程和YOLO工程，用于第二问的实例分割，`weight`中存放了这两个工程的权重，其余工作空间下的pthon文件是针对各问的作答。由于第三问的`ORB-SLAM3`本身比较独立，**没有放进这个工程中**。~~主要是我部署好环境啥也不用写它自己就能跑~~  
另外，第四问的SDS-Complete虽然我有针对我们的数据集改写了原工程的一些训练的代码，但感觉也没必要放进这里面来，因此**本工程只包含了第一二问的代码**，三四问完成情况在《三维重建报告》中有介绍。不过，**第四问最后补全的网络放在了`\output`中**，可以在`visualize.py`中可视化
## python文件介绍
### 第一问
第一问对应文件`montage.py`与`create_mesh.py`，前者换算坐标将每一帧的点云合并成全局点云，后者将全局点云通过泊松表面重建计算出网络。
### 第二问
对应文件`montage_instance.py`、`double_stage.py`和`create_mesh_ins.py`。`montage_instance.py`与`montage.py`相比多了个基于yolo_seg+传统边缘处理的语义分割，得出的点云是语义点云，并对每一语义类进行了DBSCAN聚类获得了实例点云。`double_stage.py`则是yolo_detect+SAM的分割版本。`create_mesh_ins.py`为每个实例计算网络，并去掉多余的边。
### 第三问
`ORB-SLAM3`没放进来，但其计算轨迹的结果放在了`\data\traj.txt`中，并写了`orb_val.py`可视化其与groundtrue的差距。
### 第四问
活在可视化里
### 可视化
`visualize.py`可视化了一、二、四小问的结果，可能得结合代码注释才知道每幅图是什么东西。对于第二问默认可视化的是yolo_detect+SAM的分割版本。
### `sds_data.py`
SDS-Complete对数据有预处理要求，需要深度图的实例掩模、地面平面的参数，这个文件就是算这些东西的。
## `\output`介绍
`\istance`是yolo_seg+传统分割出来的实例的网络，分文件夹存储了每个语义每个实例的顶点、面和点云。`\istance2`则是yolo_detect+SAM的分割版本。  
`sds`是`sds_data.py`的输出，其中两个`.png`文件是掩模覆盖前后的深度图，`.npy`是地面平面的参数，`.ply`是实例点云。  
`glob_point_color.npy`、`points_normals.ply`、`triangles.npy`、`vertices.npy`是第一问的输出，分别是彩色点云、点云法向量、网络面、网络顶点。  
剩下的`.obj`文件是第四问补全后的实例的网络。