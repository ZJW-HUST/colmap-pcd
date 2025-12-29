import sys  # 添加这一行
import os
import open3d as o3d
import teaserpp_python
import numpy as np 
import copy
from helpers import *
from helpers import ensure_normals, write_pcl_friendly_ply
from scipy.spatial.transform import Rotation as R
# from PIL import Image
import random

VOXEL_SIZE = 0.05
VISUALIZE = False # True

def assign_colors_to_point_clouds(point_clouds):
    """为每个点云分配不同的随机颜色"""
    colored_clouds = []
    # 预定义一组鲜艳的颜色（RGB格式，0-1范围）
    predefined_colors = [
        [1, 0, 0],   # 红色
        [0, 1, 0],   # 绿色
        [0, 0, 1],   # 蓝色
        [1, 1, 0],   # 黄色
        [1, 0, 1],   # 紫色
        [0, 1, 1],   # 青色
        [1, 0.5, 0], # 橙色
        [0.5, 0, 1]  # 蓝紫色
    ]
    
    for i, pcd in enumerate(point_clouds):
        # 如果预定义颜色不够用，生成随机颜色
        if i < len(predefined_colors):
            color = predefined_colors[i]
        else:
            color = [random.random(), random.random(), random.random()]
        
        # 创建点云副本并分配颜色
        pcd_colored = copy.deepcopy(pcd)
        num_points = len(pcd_colored.points)
        colors = np.tile(color, (num_points, 1))  # 为所有点分配相同颜色
        pcd_colored.colors = o3d.utility.Vector3dVector(colors)
        
        colored_clouds.append(pcd_colored)
    
    return colored_clouds

def main():
    if len(sys.argv) < 4:
        print("Usage: register_and_merge.py <source.ply> <target.ply> <output.ply>")
        sys.exit(2)

    ref_pcd_raw_path = sys.argv[1]
    aligned_pcd_raw_path = sys.argv[2]
    output_pcd_path = sys.argv[3]

    ref_pcd_raw = o3d.io.read_point_cloud(ref_pcd_raw_path)
    aligned_pcd_raw = o3d.io.read_point_cloud(aligned_pcd_raw_path)

    original_clouds = [ref_pcd_raw, aligned_pcd_raw]
    colored_clouds = assign_colors_to_point_clouds(original_clouds)
    ref_pcd_raw = colored_clouds[0]
    aligned_pcd_raw = colored_clouds[1]

    ref_pcd = ref_pcd_raw.voxel_down_sample(voxel_size=VOXEL_SIZE)
    aligned_pcd = aligned_pcd_raw.voxel_down_sample(voxel_size=VOXEL_SIZE)

    aligned_pcd_xyz = pcd2xyz(aligned_pcd)
    ref_pcd_xyz = pcd2xyz(ref_pcd)

    aligned_feats = extract_fpfh(aligned_pcd, VOXEL_SIZE)
    ref_feats = extract_fpfh(ref_pcd, VOXEL_SIZE)

    corrs_A, corrs_B = find_correspondences(aligned_feats, ref_feats, mutual_filter=True)
    A_corr = aligned_pcd_xyz[:, corrs_A]
    B_corr = ref_pcd_xyz[:, corrs_B]

    num_corrs = A_corr.shape[1]
    print(f'FPFH generates {num_corrs} putative correspondences.')

    NOISE_BOUND = VOXEL_SIZE
    teaser_solver = get_teaser_solver(NOISE_BOUND)
    teaser_solver.solve(A_corr, B_corr)
    solution = teaser_solver.getSolution()
    R_teaser = solution.rotation
    t_teaser = solution.translation
    T_teaser = Rt2T(R_teaser, t_teaser)

    icp_sol = o3d.registration.registration_icp(
        aligned_pcd, ref_pcd, NOISE_BOUND, T_teaser,
        o3d.registration.TransformationEstimationPointToPoint(),
        o3d.registration.ICPConvergenceCriteria(max_iteration=100))
    T_icp = icp_sol.transformation
    # Print the estimated transformation for debugging/inspection
    try:
        np.set_printoptions(precision=6, suppress=True)
        print("Estimated transformation T_icp:")
        print(np.array2string(T_icp, separator=' '))
    except Exception:
        # Fallback simple print
        print("Estimated transformation T_icp:\n", T_icp)

    aligned_pcd_raw.transform(T_icp)

    combined_pcd = o3d.geometry.PointCloud()
    combined_pcd += aligned_pcd_raw
    combined_pcd += ref_pcd_raw

    out_dir = os.path.dirname(output_pcd_path)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir)

    # Ensure normals exist (helps PCL-based readers expect normal fields)
    ensure_normals(combined_pcd, radius=VOXEL_SIZE * 2, max_nn=30)

    # Write a PCL-friendly ASCII PLY with fields: x y z normal_x normal_y normal_z red green blue
    write_pcl_friendly_ply(output_pcd_path, combined_pcd)
    print(f"Wrote merged point cloud to: {output_pcd_path}")
    # Also save the estimated ICP transformation matrix to a text file
    try:
        transform_path = output_pcd_path + ".transform.txt"
        with open(transform_path, 'w') as tf:
            for row in T_icp:
                tf.write(' '.join([f"{float(v):.6f}" for v in row]) + '\n')
        print(f"Wrote transform to: {transform_path}")
    except Exception as e:
        print(f"Failed to write transform: {e}")


if __name__ == '__main__':
    main()
