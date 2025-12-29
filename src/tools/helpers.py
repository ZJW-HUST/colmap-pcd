import numpy as np
import open3d as o3d
import teaserpp_python
from scipy.spatial import cKDTree


def pcd2xyz(pcd):
    return np.asarray(pcd.points).T

def extract_fpfh(pcd, voxel_size):
  radius_normal = voxel_size * 2
  pcd.estimate_normals(
      o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30))

  radius_feature = voxel_size * 5
  fpfh = o3d.registration.compute_fpfh_feature(
      pcd, o3d.geometry.KDTreeSearchParamHybrid(radius=radius_feature, max_nn=100))
  return np.array(fpfh.data).T

def find_knn_cpu(feat0, feat1, knn=1, return_distance=False):
  feat1tree = cKDTree(feat1)
  dists, nn_inds = feat1tree.query(feat0, k=knn, n_jobs=-1)
  if return_distance:
    return nn_inds, dists
  else:
    return nn_inds

def find_correspondences(feats0, feats1, mutual_filter=True):
  nns01 = find_knn_cpu(feats0, feats1, knn=1, return_distance=False)
  corres01_idx0 = np.arange(len(nns01))
  corres01_idx1 = nns01

  if not mutual_filter:
    return corres01_idx0, corres01_idx1

  nns10 = find_knn_cpu(feats1, feats0, knn=1, return_distance=False)
  corres10_idx1 = np.arange(len(nns10))
  corres10_idx0 = nns10

  mutual_filter = (corres10_idx0[corres01_idx1] == corres01_idx0)
  corres_idx0 = corres01_idx0[mutual_filter]
  corres_idx1 = corres01_idx1[mutual_filter]

  return corres_idx0, corres_idx1

def get_teaser_solver(noise_bound):
    solver_params = teaserpp_python.RobustRegistrationSolver.Params()
    solver_params.cbar2 = 1.0
    solver_params.noise_bound = noise_bound
    solver_params.estimate_scaling = False
    solver_params.inlier_selection_mode = \
        teaserpp_python.RobustRegistrationSolver.INLIER_SELECTION_MODE.PMC_EXACT
    solver_params.rotation_tim_graph = \
        teaserpp_python.RobustRegistrationSolver.INLIER_GRAPH_FORMULATION.CHAIN
    solver_params.rotation_estimation_algorithm = \
        teaserpp_python.RobustRegistrationSolver.ROTATION_ESTIMATION_ALGORITHM.GNC_TLS
    solver_params.rotation_gnc_factor = 1.4
    solver_params.rotation_max_iterations = 10000
    solver_params.rotation_cost_threshold = 1e-16
    solver = teaserpp_python.RobustRegistrationSolver(solver_params)
    return solver

def Rt2T(R,t):
    T = np.identity(4)
    T[:3,:3] = R
    T[:3,3] = t
    return T 

def ensure_normals(pcd, radius=0.1, max_nn=30):
    # Estimate normals if not present
    try:
        if not pcd.has_normals():
            pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn))
    except Exception:
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn))
    return pcd


def write_pcl_friendly_ply(path, pcd):
    """Write an ASCII PLY with property names matching PCL registered struct:
    x y z normal_x normal_y normal_z red green blue
    Colors written as 0-255 unsigned ints.
    """
    pts = np.asarray(pcd.points)
    if pcd.has_normals():
        nrm = np.asarray(pcd.normals)
    else:
        nrm = np.zeros_like(pts)

    if pcd.has_colors():
        cols = np.asarray(pcd.colors)
        # scale to 0-255
        cols_i = np.clip((cols * 255.0).astype(np.int32), 0, 255)
    else:
        cols_i = np.tile(np.array([255, 255, 255], dtype=np.int32), (pts.shape[0], 1))

    num = pts.shape[0]
    with open(path, 'w') as f:
        f.write('ply\n')
        f.write('format ascii 1.0\n')
        f.write(f'element vertex {num}\n')
        f.write('property float x\n')
        f.write('property float y\n')
        f.write('property float z\n')
        f.write('property float normal_x\n')
        f.write('property float normal_y\n')
        f.write('property float normal_z\n')
        f.write('property uchar r\n')
        f.write('property uchar g\n')
        f.write('property uchar b\n')
        f.write('end_header\n')
        for i in range(num):
            x, y, z = pts[i]
            nx, ny, nz = nrm[i]
            r, g, b = cols_i[i]
            f.write(f"{x} {y} {z} {nx} {ny} {nz} {r} {g} {b}\n")