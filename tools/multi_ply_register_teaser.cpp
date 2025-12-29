#include <chrono>
#include <iostream>
#include <string>
#include <vector>

#include <Eigen/Core>

#include <teaser/ply_io.h>
#include <teaser/registration.h>
#include <teaser/matcher.h>

namespace {

struct Options {
  double noise_bound = 0.001;   // TEASER++ noise bound
  double normal_radius = 0.02;  // FPFH normals radius
  double fpfh_radius = 0.04;    // FPFH feature radius
  std::string output_merged;    // optional output merged PLY path
};

void print_usage(const char* argv0) {
  std::cout << "Usage: " << argv0
            << " [--noise_bound v] [--normal_radius v] [--fpfh_radius v]"
               " [--output merged.ply] ply_0.ply ply_1.ply [ply_2.ply ...]"
            << std::endl;
}

bool parse_args(int argc, char** argv, Options& opt, std::vector<std::string>& ply_paths) {
  if (argc < 3) {
    print_usage(argv[0]);
    return false;
  }
  for (int i = 1; i < argc; ++i) {
    std::string a(argv[i]);
    if (a == "--noise_bound" && i + 1 < argc) {
      opt.noise_bound = std::stod(argv[++i]);
    } else if (a == "--normal_radius" && i + 1 < argc) {
      opt.normal_radius = std::stod(argv[++i]);
    } else if (a == "--fpfh_radius" && i + 1 < argc) {
      opt.fpfh_radius = std::stod(argv[++i]);
    } else if (a == "--output" && i + 1 < argc) {
      opt.output_merged = argv[++i];
    } else if (a.rfind("--", 0) == 0) {
      std::cerr << "Unknown option: " << a << std::endl;
      return false;
    } else {
      ply_paths.push_back(a);
    }
  }
  if (ply_paths.size() < 2) {
    std::cerr << "Need at least two PLY files." << std::endl;
    return false;
  }
  return true;
}

Eigen::Matrix4d Rt_to_T(const Eigen::Matrix3d& R, const Eigen::Vector3d& t) {
  Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
  T.topLeftCorner<3, 3>() = R;
  T.topRightCorner<3, 1>() = t;
  return T;
}

void transform_in_place(teaser::PointCloud& cloud, const Eigen::Matrix3d& R, const Eigen::Vector3d& t) {
  for (auto& p : cloud) {
    Eigen::Vector3d v(p.x, p.y, p.z);
    v = R * v + t;
    p.x = static_cast<float>(v.x());
    p.y = static_cast<float>(v.y());
    p.z = static_cast<float>(v.z());
  }
}

} // namespace

int main(int argc, char** argv) {
  Options opt;
  std::vector<std::string> ply_paths;
  if (!parse_args(argc, argv, opt, ply_paths)) {
    return 1;
  }

  std::cout << "TEASER++ multi-PLY registration (to frame 0)" << std::endl;
  std::cout << "Noise bound: " << opt.noise_bound << ", normal_radius: " << opt.normal_radius
            << ", fpfh_radius: " << opt.fpfh_radius << std::endl;

  teaser::PLYReader reader;
  teaser::PointCloud base_cloud;
  if (reader.read(ply_paths[0], base_cloud) != 0) {
    std::cerr << "Failed to read base PLY: " << ply_paths[0] << std::endl;
    return 1;
  }
  std::cout << "Loaded base: " << ply_paths[0] << " with " << base_cloud.size() << " points" << std::endl;

  // Pre-compute base descriptors once
  teaser::FPFHEstimation fpfh;
  auto base_desc = fpfh.computeFPFHFeatures(base_cloud, opt.normal_radius, opt.fpfh_radius);

  teaser::RobustRegistrationSolver::Params params;
  params.noise_bound = opt.noise_bound;
  params.cbar2 = 1;
  params.estimate_scaling = false;
  params.rotation_max_iterations = 100;
  params.rotation_gnc_factor = 1.4;
  params.rotation_estimation_algorithm =
      teaser::RobustRegistrationSolver::ROTATION_ESTIMATION_ALGORITHM::GNC_TLS;
  params.rotation_cost_threshold = 0.005;

  std::vector<Eigen::Matrix4d> T_cur_to_base;
  T_cur_to_base.emplace_back(Eigen::Matrix4d::Identity()); // for frame 0

  // Optional: merged cloud starts with base
  teaser::PointCloud merged = base_cloud;

  for (size_t i = 1; i < ply_paths.size(); ++i) {
    teaser::PointCloud cur;
    if (reader.read(ply_paths[i], cur) != 0) {
      std::cerr << "Failed to read PLY: " << ply_paths[i] << std::endl;
      return 1;
    }
    std::cout << "\nRegistering frame " << i << ": " << ply_paths[i] << " (" << cur.size() << " pts)"
              << std::endl;

    auto cur_desc = fpfh.computeFPFHFeatures(cur, opt.normal_radius, opt.fpfh_radius);

    teaser::Matcher matcher;
    auto corrs = matcher.calculateCorrespondences(
        cur, base_cloud, *cur_desc, *base_desc, false, true, false, 0.95);
    std::cout << "Candidate correspondences: " << corrs->size() << std::endl;

    teaser::RobustRegistrationSolver solver(params);
    auto t0 = std::chrono::steady_clock::now();
    solver.solve(cur, base_cloud, corrs);
    auto t1 = std::chrono::steady_clock::now();
    auto sol = solver.getSolution();

    Eigen::Matrix4d T = Rt_to_T(sol.rotation, sol.translation);
    T_cur_to_base.push_back(T);

    std::cout << "Rotation (R):\n" << sol.rotation << std::endl;
    std::cout << "Translation (t):\n" << sol.translation.transpose() << std::endl;
    std::cout << "Transform (T = [R t; 0 0 0 1]):\n" << T << std::endl;
    std::cout << "Solve time (s): "
              << std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / 1e6
              << std::endl;

    // Apply in-place and append to merged
    teaser::PointCloud cur_aligned = cur; // copy
    transform_in_place(cur_aligned, sol.rotation, sol.translation);
    merged.insert(merged.end(), cur_aligned.begin(), cur_aligned.end());
  }

  // Print a concise summary
  std::cout << "\n================ Summary ================" << std::endl;
  for (size_t i = 0; i < T_cur_to_base.size(); ++i) {
    std::cout << "Frame " << i << " -> base T:\n" << T_cur_to_base[i] << std::endl;
  }

  if (!opt.output_merged.empty()) {
    teaser::PLYWriter writer;
    if (writer.write(opt.output_merged, merged) != 0) {
      std::cerr << "Failed to write merged PLY: " << opt.output_merged << std::endl;
      return 1;
    }
    std::cout << "Merged cloud saved to: " << opt.output_merged << std::endl;
  }

  return 0;
}
