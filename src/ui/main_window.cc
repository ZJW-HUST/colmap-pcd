// Copyright (c) 2023, ETH Zurich and UNC Chapel Hill.
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
//     * Redistributions of source code must retain the above copyright
//       notice, this list of conditions and the following disclaimer.
//
//     * Redistributions in binary form must reproduce the above copyright
//       notice, this list of conditions and the following disclaimer in the
//       documentation and/or other materials provided with the distribution.
//
//     * Neither the name of ETH Zurich and UNC Chapel Hill nor the names of
//       its contributors may be used to endorse or promote products derived
//       from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDERS OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.
//
// Author: Johannes L. Schoenberger (jsch-at-demuc-dot-de)

#include <clocale>

#include "ui/main_window.h"
#include <QFile>
#include <QMetaObject>
#include <QTextStream>

#include <Eigen/Core>
#include <cmath>
#include <fstream>
#include <memory>
#include <teaser/matcher.h>
#include <teaser/ply_io.h>
#include <teaser/registration.h>
#include <unordered_map>

#include "ui/lidar_point_painter.h"
#include "ui/line_painter.h"
#include "ui/point_painter.h"
#include "util/version.h"

namespace {

Eigen::Matrix4d RtToT(const Eigen::Matrix3d& R, const Eigen::Vector3d& t) {
  Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
  T.topLeftCorner<3, 3>() = R;
  T.topRightCorner<3, 1>() = t;
  return T;
}

void TransformInPlace(teaser::PointCloud& cloud, const Eigen::Matrix3d& R,
                      const Eigen::Vector3d& t) {
  for (auto& p : cloud) {
    Eigen::Vector3d v(p.x, p.y, p.z);
    v = R * v + t;
    p.x = static_cast<float>(v.x());
    p.y = static_cast<float>(v.y());
    p.z = static_cast<float>(v.z());
  }
}

}  // namespace

namespace colmap {

MainWindow::MainWindow(const OptionManager& options)
    : options_(options),
      thread_control_widget_(new ThreadControlWidget(this)),
      window_closed_(false) {
  std::setlocale(LC_NUMERIC, "C");
  resize(1024, 600);
  UpdateWindowTitle();
  CreateWidgets();
  CreateActions();
  CreateMenus();
  CreateToolbar();
  CreateStatusbar();
  CreateControllers();

  ShowLog();

  options_.AddAllOptions();
}

void MainWindow::ImportReconstruction(const std::string& path) {
  const size_t idx = reconstruction_manager_.Read(path);
  reconstruction_manager_widget_->Update();
  reconstruction_manager_widget_->SelectReconstruction(idx);
  RenderNow();
}

void MainWindow::closeEvent(QCloseEvent* event) {
  if (window_closed_) {
    event->accept();
    return;
  }

  if (project_widget_->IsValid() && *options_.project_path == "") {
    // Project was created, but not yet saved
    QMessageBox::StandardButton reply;
    reply = QMessageBox::question(
        this, "",
        tr("You have not saved your project. Do you want to save it?"),
        QMessageBox::Yes | QMessageBox::No);
    if (reply == QMessageBox::Yes) {
      ProjectSave();
    }
  }

  QMessageBox::StandardButton reply;
  reply = QMessageBox::question(this, "", tr("Do you really want to quit?"),
                                QMessageBox::Yes | QMessageBox::No);
  if (reply == QMessageBox::No) {
    event->ignore();
  } else {
    if (mapper_controller_) {
      mapper_controller_->Stop();
      mapper_controller_->Wait();
    }

    log_widget_->close();
    event->accept();

    window_closed_ = true;
  }
}

void MainWindow::CreateWidgets() {
  model_viewer_widget_ = new ModelViewerWidget(this, &options_);
  setCentralWidget(model_viewer_widget_);

  project_widget_ = new ProjectWidget(this, &options_);
  project_widget_->SetDatabasePath(*options_.database_path);
  project_widget_->SetImagePath(*options_.image_path);

  feature_extraction_widget_ = new FeatureExtractionWidget(this, &options_);
  feature_matching_widget_ = new FeatureMatchingWidget(this, &options_);
  database_management_widget_ = new DatabaseManagementWidget(this, &options_);
  automatic_reconstruction_widget_ = new AutomaticReconstructionWidget(this);
  reconstruction_options_widget_ =
      new ReconstructionOptionsWidget(this, &options_);
  bundle_adjustment_widget_ = new BundleAdjustmentWidget(this, &options_);
  dense_reconstruction_widget_ = new DenseReconstructionWidget(this, &options_);
  render_options_widget_ =
      new RenderOptionsWidget(this, &options_, model_viewer_widget_);
  log_widget_ = new LogWidget(this);
  undistortion_widget_ = new UndistortionWidget(this, &options_);
  reconstruction_manager_widget_ =
      new ReconstructionManagerWidget(this, &reconstruction_manager_);
  reconstruction_stats_widget_ = new ReconstructionStatsWidget(this);
  match_matrix_widget_ = new MatchMatrixWidget(this, &options_);
  license_widget_ = new LicenseWidget(this);

  dock_log_widget_ = new QDockWidget("Log", this);
  dock_log_widget_->setWidget(log_widget_);
  addDockWidget(Qt::RightDockWidgetArea, dock_log_widget_);
}

void MainWindow::CreateActions() {
  //////////////////////////////////////////////////////////////////////////////
  // File actions
  //////////////////////////////////////////////////////////////////////////////
  action_project_new_ =
      new QAction(QIcon(":/media/project-new.png"), tr("New project"), this);
  action_project_new_->setShortcuts(QKeySequence::New);
  connect(action_project_new_, &QAction::triggered, this,
          &MainWindow::ProjectNew);

  action_project_open_ =
      new QAction(QIcon(":/media/project-open.png"), tr("Open project"), this);
  action_project_open_->setShortcuts(QKeySequence::Open);
  connect(action_project_open_, &QAction::triggered, this,
          &MainWindow::ProjectOpen);

  action_project_edit_ =
      new QAction(QIcon(":/media/project-edit.png"), tr("Edit project"), this);
  connect(action_project_edit_, &QAction::triggered, this,
          &MainWindow::ProjectEdit);

  action_project_save_ =
      new QAction(QIcon(":/media/project-save.png"), tr("Save project"), this);
  action_project_save_->setShortcuts(QKeySequence::Save);
  connect(action_project_save_, &QAction::triggered, this,
          &MainWindow::ProjectSave);

  action_project_save_as_ = new QAction(QIcon(":/media/project-save-as.png"),
                                        tr("Save project as..."), this);
  action_project_save_as_->setShortcuts(QKeySequence::SaveAs);
  connect(action_project_save_as_, &QAction::triggered, this,
          &MainWindow::ProjectSaveAs);

  action_import_ =
      new QAction(QIcon(":/media/import.png"), tr("Import model"), this);
  connect(action_import_, &QAction::triggered, this, &MainWindow::Import);
  blocking_actions_.push_back(action_import_);

  action_import_from_ = new QAction(QIcon(":/media/import-from.png"),
                                    tr("Import model from..."), this);
  connect(action_import_from_, &QAction::triggered, this,
          &MainWindow::ImportFrom);
  blocking_actions_.push_back(action_import_from_);

  action_export_ =
      new QAction(QIcon(":/media/export.png"), tr("Export model"), this);
  connect(action_export_, &QAction::triggered, this, &MainWindow::Export);
  blocking_actions_.push_back(action_export_);

  action_export_all_ = new QAction(QIcon(":/media/export-all.png"),
                                   tr("Export all models"), this);
  connect(action_export_all_, &QAction::triggered, this,
          &MainWindow::ExportAll);
  blocking_actions_.push_back(action_export_all_);

  action_export_as_ = new QAction(QIcon(":/media/export-as.png"),
                                  tr("Export model as..."), this);
  connect(action_export_as_, &QAction::triggered, this, &MainWindow::ExportAs);
  blocking_actions_.push_back(action_export_as_);

  action_export_as_text_ = new QAction(QIcon(":/media/export-as-text.png"),
                                       tr("Export model as text"), this);
  connect(action_export_as_text_, &QAction::triggered, this,
          &MainWindow::ExportAsText);
  blocking_actions_.push_back(action_export_as_text_);

  action_quit_ = new QAction(tr("Quit"), this);
  connect(action_quit_, &QAction::triggered, this, &MainWindow::close);

  //////////////////////////////////////////////////////////////////////////////
  // Processing action
  //////////////////////////////////////////////////////////////////////////////

  action_feature_extraction_ = new QAction(
      QIcon(":/media/feature-extraction.png"), tr("Feature extraction"), this);
  connect(action_feature_extraction_, &QAction::triggered, this,
          &MainWindow::FeatureExtraction);
  blocking_actions_.push_back(action_feature_extraction_);

  action_feature_matching_ = new QAction(QIcon(":/media/feature-matching.png"),
                                         tr("Feature matching"), this);
  connect(action_feature_matching_, &QAction::triggered, this,
          &MainWindow::FeatureMatching);
  blocking_actions_.push_back(action_feature_matching_);

  action_database_management_ =
      new QAction(QIcon(":/media/database-management.png"),
                  tr("Database management"), this);
  connect(action_database_management_, &QAction::triggered, this,
          &MainWindow::DatabaseManagement);
  blocking_actions_.push_back(action_database_management_);

  //////////////////////////////////////////////////////////////////////////////
  // Reconstruction actions
  //////////////////////////////////////////////////////////////////////////////

  action_automatic_reconstruction_ =
      new QAction(QIcon(":/media/automatic-reconstruction.png"),
                  tr("Automatic reconstruction"), this);
  connect(action_automatic_reconstruction_, &QAction::triggered, this,
          &MainWindow::AutomaticReconstruction);
  action_reconstruction_start_ =
      new QAction(QIcon(":/media/reconstruction-start.png"),
                  tr("Start reconstruction"), this);
  connect(action_reconstruction_start_, &QAction::triggered, this,
          &MainWindow::ReconstructionStart);
  blocking_actions_.push_back(action_reconstruction_start_);

  action_reconstruction_step_ =
      new QAction(QIcon(":/media/reconstruction-step.png"),
                  tr("Reconstruct next image"), this);
  connect(action_reconstruction_step_, &QAction::triggered, this,
          &MainWindow::ReconstructionStep);
  blocking_actions_.push_back(action_reconstruction_step_);

  action_reconstruction_pause_ =
      new QAction(QIcon(":/media/reconstruction-pause.png"),
                  tr("Pause reconstruction"), this);
  connect(action_reconstruction_pause_, &QAction::triggered, this,
          &MainWindow::ReconstructionPause);
  action_reconstruction_pause_->setEnabled(false);
  blocking_actions_.push_back(action_reconstruction_pause_);

  action_reconstruction_reset_ =
      new QAction(QIcon(":/media/reconstruction-reset.png"),
                  tr("Reset reconstruction"), this);
  connect(action_reconstruction_reset_, &QAction::triggered, this,
          &MainWindow::ReconstructionOverwrite);

  action_reconstruction_normalize_ =
      new QAction(QIcon(":/media/reconstruction-normalize.png"),
                  tr("Normalize reconstruction"), this);
  connect(action_reconstruction_normalize_, &QAction::triggered, this,
          &MainWindow::ReconstructionNormalize);
  blocking_actions_.push_back(action_reconstruction_normalize_);

  action_reconstruction_options_ =
      new QAction(QIcon(":/media/reconstruction-options.png"),
                  tr("Reconstruction options"), this);
  connect(action_reconstruction_options_, &QAction::triggered, this,
          &MainWindow::ReconstructionOptions);
  blocking_actions_.push_back(action_reconstruction_options_);

  action_bundle_adjustment_ = new QAction(
      QIcon(":/media/bundle-adjustment.png"), tr("Bundle adjustment"), this);
  connect(action_bundle_adjustment_, &QAction::triggered, this,
          &MainWindow::BundleAdjustment);
  action_bundle_adjustment_->setEnabled(false);
  blocking_actions_.push_back(action_bundle_adjustment_);

  action_dense_reconstruction_ =
      new QAction(QIcon(":/media/dense-reconstruction.png"),
                  tr("Dense reconstruction"), this);
  connect(action_dense_reconstruction_, &QAction::triggered, this,
          &MainWindow::DenseReconstruction);

  action_load_lidar_map_ = new QAction(QIcon(":/media/lidar.png"),
                                       tr("Point cloud display on"), this);
  connect(action_load_lidar_map_, &QAction::triggered, this,
          &MainWindow::LoadLidarPoint);

  action_save_image_poses_ =
      new QAction(QIcon(":/media/pose.png"), tr("Save pose file"), this);
  connect(action_save_image_poses_, &QAction::triggered, this,
          &MainWindow::SaveImagePoses);
  //////////////////////////////////////////////////////////////////////////////
  // Render actions
  //////////////////////////////////////////////////////////////////////////////

  action_render_toggle_ = new QAction(QIcon(":/media/render-enabled.png"),
                                      tr("Disable rendering"), this);
  connect(action_render_toggle_, &QAction::triggered, this,
          &MainWindow::RenderToggle);

  action_render_reset_view_ = new QAction(
      QIcon(":/media/render-reset-view.png"), tr("Reset view"), this);
  connect(action_render_reset_view_, &QAction::triggered, model_viewer_widget_,
          &ModelViewerWidget::ResetView);

  action_render_options_ = new QAction(QIcon(":/media/render-options.png"),
                                       tr("Render options"), this);
  connect(action_render_options_, &QAction::triggered, this,
          &MainWindow::RenderOptions);

  connect(
      reconstruction_manager_widget_,
      static_cast<void (QComboBox::*)(int)>(&QComboBox::currentIndexChanged),
      this, &MainWindow::SelectReconstructionIdx);

  //////////////////////////////////////////////////////////////////////////////
  // Extras actions
  //////////////////////////////////////////////////////////////////////////////

  action_reconstruction_stats_ =
      new QAction(QIcon(":/media/reconstruction-stats.png"),
                  tr("Show model statistics"), this);
  connect(action_reconstruction_stats_, &QAction::triggered, this,
          &MainWindow::ReconstructionStats);

  action_match_matrix_ = new QAction(QIcon(":/media/match-matrix.png"),
                                     tr("Show match matrix"), this);
  connect(action_match_matrix_, &QAction::triggered, this,
          &MainWindow::MatchMatrix);

  action_log_show_ =
      new QAction(QIcon(":/media/log.png"), tr("Show log"), this);
  connect(action_log_show_, &QAction::triggered, this, &MainWindow::ShowLog);

  action_grab_image_ =
      new QAction(QIcon(":/media/grab-image.png"), tr("Grab image"), this);
  connect(action_grab_image_, &QAction::triggered, this,
          &MainWindow::GrabImage);

  action_grab_movie_ =
      new QAction(QIcon(":/media/grab-movie.png"), tr("Grab movie"), this);
  connect(action_grab_movie_, &QAction::triggered, model_viewer_widget_,
          &ModelViewerWidget::GrabMovie);

  action_undistort_ =
      new QAction(QIcon(":/media/undistort.png"), tr("Undistortion"), this);
  connect(action_undistort_, &QAction::triggered, this,
          &MainWindow::UndistortImages);
  blocking_actions_.push_back(action_undistort_);

  action_extract_colors_ = new QAction(tr("Extract colors"), this);
  connect(action_extract_colors_, &QAction::triggered, this,
          &MainWindow::ExtractColors);

  action_set_options_ = new QAction(tr("Set options for ..."), this);
  connect(action_set_options_, &QAction::triggered, this,
          &MainWindow::SetOptions);

  action_reset_options_ = new QAction(tr("Set default options"), this);
  connect(action_reset_options_, &QAction::triggered, this,
          &MainWindow::ResetOptions);

  action_load_our_lidar_map_ = new QAction(
      QIcon(":/media/lidar.png"), tr("test Our Point cloud display"), this);
  connect(action_load_our_lidar_map_, &QAction::triggered, this,
          &MainWindow::LoadOurLidarPoint);
  action_register_merge_pcd_ = new QAction(
      QIcon(":/media/lidar.png"), tr("Register & Merge point clouds..."), this);
  connect(action_register_merge_pcd_, &QAction::triggered, this,
          &MainWindow::RegisterAndMergePointClouds);

  //////////////////////////////////////////////////////////////////////////////
  // Misc actions
  //////////////////////////////////////////////////////////////////////////////

  action_render_ = new QAction(tr("Render"), this);
  connect(action_render_, &QAction::triggered, this, &MainWindow::Render,
          Qt::BlockingQueuedConnection);

  action_render_now_ = new QAction(tr("Render now"), this);
  render_options_widget_->action_render_now = action_render_now_;
  connect(action_render_now_, &QAction::triggered, this, &MainWindow::RenderNow,
          Qt::BlockingQueuedConnection);

  action_reconstruction_finish_ =
      new QAction(tr("Finish reconstruction"), this);
  connect(action_reconstruction_finish_, &QAction::triggered, this,
          &MainWindow::ReconstructionFinish, Qt::BlockingQueuedConnection);

  action_about_ = new QAction(tr("About"), this);
  connect(action_about_, &QAction::triggered, this, &MainWindow::About);
  action_documentation_ = new QAction(tr("Documentation"), this);
  connect(action_documentation_, &QAction::triggered, this,
          &MainWindow::Documentation);
  action_support_ = new QAction(tr("Support"), this);
  connect(action_support_, &QAction::triggered, this, &MainWindow::Support);
  action_license_ = new QAction(tr("License"), this);
  connect(action_license_, &QAction::triggered, license_widget_,
          &QTextEdit::show);
}

void MainWindow::CreateMenus() {
  QMenu* file_menu = new QMenu(tr("File"), this);
  file_menu->addAction(action_project_new_);
  file_menu->addAction(action_project_open_);
  file_menu->addAction(action_project_edit_);
  file_menu->addAction(action_project_save_);
  file_menu->addAction(action_project_save_as_);
  file_menu->addSeparator();
  file_menu->addAction(action_import_);
  file_menu->addAction(action_import_from_);
  file_menu->addSeparator();
  file_menu->addAction(action_export_);
  file_menu->addAction(action_export_all_);
  file_menu->addAction(action_export_as_);
  file_menu->addAction(action_export_as_text_);
  file_menu->addSeparator();
  file_menu->addAction(action_quit_);
  menuBar()->addAction(file_menu->menuAction());

  QMenu* preprocessing_menu = new QMenu(tr("Processing"), this);
  preprocessing_menu->addAction(action_feature_extraction_);
  preprocessing_menu->addAction(action_feature_matching_);
  preprocessing_menu->addAction(action_database_management_);
  menuBar()->addAction(preprocessing_menu->menuAction());

  QMenu* reconstruction_menu = new QMenu(tr("Reconstruction"), this);
  reconstruction_menu->addAction(action_automatic_reconstruction_);
  reconstruction_menu->addSeparator();
  reconstruction_menu->addAction(action_reconstruction_start_);
  reconstruction_menu->addAction(action_reconstruction_pause_);
  reconstruction_menu->addAction(action_reconstruction_step_);
  reconstruction_menu->addSeparator();
  reconstruction_menu->addAction(action_reconstruction_reset_);
  reconstruction_menu->addAction(action_reconstruction_normalize_);
  reconstruction_menu->addAction(action_reconstruction_options_);
  reconstruction_menu->addSeparator();
  reconstruction_menu->addAction(action_bundle_adjustment_);
  reconstruction_menu->addAction(action_dense_reconstruction_);
  menuBar()->addAction(reconstruction_menu->menuAction());

  QMenu* render_menu = new QMenu(tr("Render"), this);
  render_menu->addAction(action_render_toggle_);
  render_menu->addAction(action_render_reset_view_);
  render_menu->addAction(action_render_options_);
  menuBar()->addAction(render_menu->menuAction());

  QMenu* extras_menu = new QMenu(tr("Extras"), this);
  extras_menu->addAction(action_log_show_);
  extras_menu->addAction(action_match_matrix_);
  extras_menu->addAction(action_reconstruction_stats_);
  extras_menu->addSeparator();
  extras_menu->addAction(action_grab_image_);
  extras_menu->addAction(action_grab_movie_);
  extras_menu->addSeparator();
  extras_menu->addAction(action_undistort_);
  extras_menu->addAction(action_extract_colors_);
  extras_menu->addSeparator();
  extras_menu->addAction(action_set_options_);
  extras_menu->addAction(action_reset_options_);
  menuBar()->addAction(extras_menu->menuAction());

  QMenu* lidar_menu = new QMenu(tr("Vis"), this);
  lidar_menu->addAction(action_load_our_lidar_map_);
  lidar_menu->addAction(action_register_merge_pcd_);
  menuBar()->addAction(lidar_menu->menuAction());

  /*QMenu* help_menu = new QMenu(tr("Help"), this);
  help_menu->addAction(action_about_);
  help_menu->addAction(action_documentation_);
  help_menu->addAction(action_support_);
  help_menu->addAction(action_license_);
  menuBar()->addAction(help_menu->menuAction());*/

  // TODO: Make the native menu bar work on OSX. Simply setting this to true
  // will result in a menubar which is not clickable until the main window is
  // defocused and refocused.
  menuBar()->setNativeMenuBar(false);
}

void MainWindow::CreateToolbar() {
  file_toolbar_ = addToolBar(tr("File"));
  file_toolbar_->addAction(action_project_new_);
  file_toolbar_->addAction(action_project_open_);
  file_toolbar_->addAction(action_project_edit_);
  file_toolbar_->addAction(action_project_save_);
  file_toolbar_->addAction(action_import_);
  file_toolbar_->addAction(action_export_);
  file_toolbar_->setIconSize(QSize(16, 16));

  preprocessing_toolbar_ = addToolBar(tr("Processing"));
  preprocessing_toolbar_->addAction(action_feature_extraction_);
  preprocessing_toolbar_->addAction(action_feature_matching_);
  preprocessing_toolbar_->addAction(action_database_management_);
  preprocessing_toolbar_->setIconSize(QSize(16, 16));

  reconstruction_toolbar_ = addToolBar(tr("Reconstruction"));
  reconstruction_toolbar_->addAction(action_automatic_reconstruction_);
  reconstruction_toolbar_->addAction(action_reconstruction_start_);
  reconstruction_toolbar_->addAction(action_reconstruction_step_);
  reconstruction_toolbar_->addAction(action_reconstruction_pause_);
  reconstruction_toolbar_->addAction(action_reconstruction_options_);
  reconstruction_toolbar_->addAction(action_bundle_adjustment_);
  reconstruction_toolbar_->addAction(action_dense_reconstruction_);
  reconstruction_toolbar_->addAction(action_load_lidar_map_);
  reconstruction_toolbar_->addAction(action_save_image_poses_);
  reconstruction_toolbar_->setIconSize(QSize(16, 16));

  render_toolbar_ = addToolBar(tr("Render"));
  render_toolbar_->addAction(action_render_toggle_);
  render_toolbar_->addAction(action_render_reset_view_);
  render_toolbar_->addAction(action_render_options_);
  render_toolbar_->addWidget(reconstruction_manager_widget_);
  render_toolbar_->setIconSize(QSize(16, 16));

  extras_toolbar_ = addToolBar(tr("Extras"));
  extras_toolbar_->addAction(action_log_show_);
  extras_toolbar_->addAction(action_match_matrix_);
  extras_toolbar_->addAction(action_reconstruction_stats_);
  extras_toolbar_->addAction(action_grab_image_);
  extras_toolbar_->addAction(action_grab_movie_);
  extras_toolbar_->setIconSize(QSize(16, 16));
}

void MainWindow::CreateStatusbar() {
  QFont font;
  font.setPointSize(11);

  statusbar_timer_label_ = new QLabel("Time 00:00:00:00", this);
  statusbar_timer_label_->setFont(font);
  statusbar_timer_label_->setAlignment(Qt::AlignCenter);
  statusBar()->addWidget(statusbar_timer_label_, 1);
  statusbar_timer_ = new QTimer(this);
  connect(statusbar_timer_, &QTimer::timeout, this, &MainWindow::UpdateTimer);
  statusbar_timer_->start(1000);

  model_viewer_widget_->statusbar_status_label =
      new QLabel("0 Images - 0 Points", this);
  model_viewer_widget_->statusbar_status_label->setFont(font);
  model_viewer_widget_->statusbar_status_label->setAlignment(Qt::AlignCenter);
  statusBar()->addWidget(model_viewer_widget_->statusbar_status_label, 1);
}
void MainWindow::CreateControllers() {
  if (mapper_controller_) {
    mapper_controller_->Stop();
    mapper_controller_->Wait();
  }

  mapper_controller_.reset(new IncrementalMapperController(
      options_.mapper.get(), *options_.image_path, *options_.database_path,
      &reconstruction_manager_));
  mapper_controller_->AddCallback(
      IncrementalMapperController::INITIAL_IMAGE_PAIR_REG_CALLBACK, [this]() {
        // 如果这个线程没有停止
        if (!mapper_controller_->IsStopped()) {
          action_render_now_->trigger();
        }
      });
  mapper_controller_->AddCallback(
      IncrementalMapperController::NEXT_IMAGE_REG_CALLBACK, [this]() {
        if (!mapper_controller_->IsStopped()) {
          action_render_->trigger();
        }
      });
  mapper_controller_->AddCallback(
      IncrementalMapperController::LAST_IMAGE_REG_CALLBACK, [this]() {
        if (!mapper_controller_->IsStopped()) {
          action_render_now_->trigger();
        }
      });
  mapper_controller_->AddCallback(
      IncrementalMapperController::FINISHED_CALLBACK, [this]() {
        if (!mapper_controller_->IsStopped()) {
          action_render_now_->trigger();
          action_reconstruction_finish_->trigger();
        }
        if (reconstruction_manager_.Size() == 0) {
          action_reconstruction_reset_->trigger();
        }
      });
}

void MainWindow::ProjectNew() {
  if (ReconstructionOverwrite()) {
    project_widget_->Reset();
    project_widget_->show();
    project_widget_->raise();
  }
}

bool MainWindow::ProjectOpen() {
  if (!ReconstructionOverwrite()) {
    return false;
  }

  const std::string project_path =
      QFileDialog::getOpenFileName(this, tr("Select project file"), "",
                                   tr("Project file (*.ini)"))
          .toUtf8()
          .constData();
  // If selection not canceled
  if (project_path != "") {
    if (options_.ReRead(project_path)) {
      *options_.project_path = project_path;
      project_widget_->SetDatabasePath(*options_.database_path);
      project_widget_->SetImagePath(*options_.image_path);
      UpdateWindowTitle();
      return true;
    } else {
      ShowInvalidProjectError();
    }
  }

  return false;
}

void MainWindow::ProjectEdit() {
  project_widget_->show();
  project_widget_->raise();
}

void MainWindow::ProjectSave() {
  if (!ExistsFile(*options_.project_path)) {
    std::string project_path =
        QFileDialog::getSaveFileName(this, tr("Select project file"), "",
                                     tr("Project file (*.ini)"))
            .toUtf8()
            .constData();
    // If selection not canceled
    if (project_path != "") {
      if (!HasFileExtension(project_path, ".ini")) {
        project_path += ".ini";
      }
      *options_.project_path = project_path;
      options_.Write(*options_.project_path);
    }
  } else {
    // Project path was chosen previously, either here or via command-line.
    options_.Write(*options_.project_path);
  }

  UpdateWindowTitle();
}

void MainWindow::ProjectSaveAs() {
  const std::string new_project_path =
      QFileDialog::getSaveFileName(this, tr("Select project file"), "",
                                   tr("Project file (*.ini)"))
          .toUtf8()
          .constData();
  if (new_project_path != "") {
    *options_.project_path = new_project_path;
    options_.Write(*options_.project_path);
  }

  UpdateWindowTitle();
}

void MainWindow::Import() {
  const std::string import_path =
      QFileDialog::getExistingDirectory(this, tr("Select source..."), "",
                                        QFileDialog::ShowDirsOnly)
          .toUtf8()
          .constData();

  // Selection canceled?
  if (import_path == "") {
    return;
  }

  const std::string project_path = JoinPaths(import_path, "project.ini");
  const std::string cameras_bin_path = JoinPaths(import_path, "cameras.bin");
  const std::string images_bin_path = JoinPaths(import_path, "images.bin");
  const std::string points3D_bin_path = JoinPaths(import_path, "points3D.bin");
  const std::string cameras_txt_path = JoinPaths(import_path, "cameras.txt");
  const std::string images_txt_path = JoinPaths(import_path, "images.txt");
  const std::string points3D_txt_path = JoinPaths(import_path, "points3D.txt");

  if ((!ExistsFile(cameras_bin_path) || !ExistsFile(images_bin_path) ||
       !ExistsFile(points3D_bin_path)) &&
      (!ExistsFile(cameras_txt_path) || !ExistsFile(images_txt_path) ||
       !ExistsFile(points3D_txt_path))) {
    QMessageBox::critical(this, "",
                          tr("cameras, images, and points3D files do not exist "
                             "in chosen directory."));
    return;
  }

  if (!ReconstructionOverwrite()) {
    return;
  }

  bool edit_project = false;
  if (ExistsFile(project_path)) {
    options_.ReRead(project_path);
  } else {
    QMessageBox::StandardButton reply = QMessageBox::question(
        this, "",
        tr("Directory does not contain a <i>project.ini</i>. To "
           "resume the reconstruction, you need to specify a valid "
           "database and image path. Do you want to select the paths "
           "now (or press <i>No</i> to only visualize the reconstruction)?"),
        QMessageBox::Yes | QMessageBox::No);
    if (reply == QMessageBox::Yes) {
      edit_project = true;
    }
  }

  thread_control_widget_->StartFunction(
      "Importing...", [this, import_path, edit_project]() {
        const size_t idx = reconstruction_manager_.Read(import_path);
        reconstruction_manager_widget_->Update();
        reconstruction_manager_widget_->SelectReconstruction(idx);
        action_bundle_adjustment_->setEnabled(true);
        action_render_now_->trigger();
        if (edit_project) {
          action_project_edit_->trigger();
        }
      });
}

void MainWindow::ImportFrom() {
  const std::string import_path =
      QFileDialog::getOpenFileName(this, tr("Select source..."), "")
          .toUtf8()
          .constData();

  // Selection canceled?
  if (import_path == "") {
    return;
  }

  if (!ExistsFile(import_path)) {
    QMessageBox::critical(this, "", tr("Invalid file"));
    return;
  }

  if (!HasFileExtension(import_path, ".ply")) {
    QMessageBox::critical(this, "",
                          tr("Invalid file format (supported formats: PLY)"));
    return;
  }

  thread_control_widget_->StartFunction("Importing...", [this, import_path]() {
    const size_t reconstruction_idx = reconstruction_manager_.Add();
    reconstruction_manager_.Get(reconstruction_idx).ImportPLY(import_path);
    options_.render->min_track_len = 0;
    reconstruction_manager_widget_->Update();
    reconstruction_manager_widget_->SelectReconstruction(reconstruction_idx);
    action_render_now_->trigger();
  });
}

void MainWindow::Export() {
  if (!IsSelectedReconstructionValid()) {
    return;
  }

  const std::string export_path =
      QFileDialog::getExistingDirectory(this, tr("Select destination..."), "",
                                        QFileDialog::ShowDirsOnly)
          .toUtf8()
          .constData();

  // Selection canceled?
  if (export_path == "") {
    return;
  }

  const std::string cameras_name = "cameras.bin";
  const std::string images_name = "images.bin";
  const std::string points3D_name = "points3D.bin";

  const std::string project_path = JoinPaths(export_path, "project.ini");
  const std::string cameras_path = JoinPaths(export_path, cameras_name);
  const std::string images_path = JoinPaths(export_path, images_name);
  const std::string points3D_path = JoinPaths(export_path, points3D_name);

  if (ExistsFile(cameras_path) || ExistsFile(images_path) ||
      ExistsFile(points3D_path)) {
    QMessageBox::StandardButton reply = QMessageBox::question(
        this, "",
        StringPrintf(
            "The files <i>%s</i>, <i>%s</i>, or <i>%s</i> already "
            "exist in the selected destination. Do you want to overwrite them?",
            cameras_name.c_str(), images_name.c_str(), points3D_name.c_str())
            .c_str(),
        QMessageBox::Yes | QMessageBox::No);
    if (reply == QMessageBox::No) {
      return;
    }
  }

  thread_control_widget_->StartFunction(
      "Exporting...", [this, export_path, project_path]() {
        const auto& reconstruction =
            reconstruction_manager_.Get(SelectedReconstructionIdx());
        reconstruction.WriteBinary(export_path);
        options_.Write(project_path);
      });
}

void MainWindow::ExportAll() {
  if (!IsSelectedReconstructionValid()) {
    return;
  }

  const std::string export_path =
      QFileDialog::getExistingDirectory(this, tr("Select destination..."), "",
                                        QFileDialog::ShowDirsOnly)
          .toUtf8()
          .constData();

  // Selection canceled?
  if (export_path == "") {
    return;
  }

  thread_control_widget_->StartFunction("Exporting...", [this, export_path]() {
    reconstruction_manager_.Write(export_path, &options_);
  });
}

void MainWindow::ExportAs() {
  if (!IsSelectedReconstructionValid()) {
    return;
  }

  QString filter("NVM (*.nvm)");
  const std::string export_path =
      QFileDialog::getSaveFileName(
          this, tr("Select destination..."), "",
          "NVM (*.nvm);;Bundler (*.out);;PLY (*.ply);;VRML (*.wrl)", &filter)
          .toUtf8()
          .constData();

  // Selection canceled?
  if (export_path == "") {
    return;
  }

  thread_control_widget_->StartFunction(
      "Exporting...", [this, export_path, filter]() {
        const Reconstruction& reconstruction =
            reconstruction_manager_.Get(SelectedReconstructionIdx());
        if (filter == "NVM (*.nvm)") {
          reconstruction.ExportNVM(export_path);
        } else if (filter == "Bundler (*.out)") {
          reconstruction.ExportBundler(export_path, export_path + ".list.txt");
        } else if (filter == "PLY (*.ply)") {
          reconstruction.ExportPLY(export_path);
        } else if (filter == "VRML (*.wrl)") {
          const auto base_path =
              export_path.substr(0, export_path.find_last_of("."));
          reconstruction.ExportVRML(base_path + ".images.wrl",
                                    base_path + ".points3D.wrl", 1,
                                    Eigen::Vector3d(1, 0, 0));
        }
      });
}

void MainWindow::ExportAsText() {
  if (!IsSelectedReconstructionValid()) {
    return;
  }

  const std::string export_path =
      QFileDialog::getExistingDirectory(this, tr("Select destination..."), "",
                                        QFileDialog::ShowDirsOnly)
          .toUtf8()
          .constData();

  // Selection canceled?
  if (export_path == "") {
    return;
  }

  const std::string cameras_name = "cameras.txt";
  const std::string images_name = "images.txt";
  const std::string points3D_name = "points3D.txt";

  const std::string project_path = JoinPaths(export_path, "project.ini");
  const std::string cameras_path = JoinPaths(export_path, cameras_name);
  const std::string images_path = JoinPaths(export_path, images_name);
  const std::string points3D_path = JoinPaths(export_path, points3D_name);

  if (ExistsFile(cameras_path) || ExistsFile(images_path) ||
      ExistsFile(points3D_path)) {
    QMessageBox::StandardButton reply = QMessageBox::question(
        this, "",
        StringPrintf(
            "The files <i>%s</i>, <i>%s</i>, or <i>%s</i> already "
            "exist in the selected destination. Do you want to overwrite them?",
            cameras_name.c_str(), images_name.c_str(), points3D_name.c_str())
            .c_str(),
        QMessageBox::Yes | QMessageBox::No);
    if (reply == QMessageBox::No) {
      return;
    }
  }

  thread_control_widget_->StartFunction(
      "Exporting...", [this, export_path, project_path]() {
        const auto& reconstruction =
            reconstruction_manager_.Get(SelectedReconstructionIdx());
        reconstruction.WriteText(export_path);
        options_.Write(project_path);
      });
}

void MainWindow::FeatureExtraction() {
  if (options_.Check()) {
    feature_extraction_widget_->show();
    feature_extraction_widget_->raise();
  } else {
    ShowInvalidProjectError();
  }
}

void MainWindow::FeatureMatching() {
  if (options_.Check()) {
    feature_matching_widget_->show();
    feature_matching_widget_->raise();
  } else {
    ShowInvalidProjectError();
  }
}

void MainWindow::DatabaseManagement() {
  if (options_.Check()) {
    database_management_widget_->show();
    database_management_widget_->raise();
  } else {
    ShowInvalidProjectError();
  }
}

void MainWindow::AutomaticReconstruction() {
  automatic_reconstruction_widget_->show();
  automatic_reconstruction_widget_->raise();
}
void MainWindow::ReconstructionStart() {
  if (!mapper_controller_->IsStarted() && !options_.Check()) {
    ShowInvalidProjectError();
    return;
  }

  if (mapper_controller_->IsFinished() && HasSelectedReconstruction()) {
    QMessageBox::critical(this, "",
                          tr("Reset reconstruction before starting."));
    return;
  }

  if (mapper_controller_->IsStarted()) {
    // Resume existing reconstruction.
    timer_.Resume();
    mapper_controller_->Resume();
  } else {
    // Start new reconstruction.
    CreateControllers();
    timer_.Restart();
    mapper_controller_->Start();
    action_reconstruction_start_->setText(tr("Resume reconstruction"));
  }

  DisableBlockingActions();
  action_reconstruction_pause_->setEnabled(true);
}

void MainWindow::ReconstructionStep() {
  if (mapper_controller_->IsFinished() && HasSelectedReconstruction()) {
    QMessageBox::critical(this, "",
                          tr("Reset reconstruction before starting."));
    return;
  }

  action_reconstruction_step_->setEnabled(false);
  ReconstructionStart();
  ReconstructionPause();
  action_reconstruction_step_->setEnabled(true);
}

void MainWindow::ReconstructionPause() {
  timer_.Pause();
  mapper_controller_->Pause();
  EnableBlockingActions();
  action_reconstruction_pause_->setEnabled(false);
}

void MainWindow::ReconstructionOptions() {
  reconstruction_options_widget_->show();
  reconstruction_options_widget_->raise();
}

void MainWindow::ReconstructionFinish() {
  timer_.Pause();
  mapper_controller_->Stop();
  EnableBlockingActions();
  action_reconstruction_start_->setEnabled(false);
  action_reconstruction_step_->setEnabled(false);
  action_reconstruction_pause_->setEnabled(false);
}

void MainWindow::ReconstructionReset() {
  CreateControllers();

  reconstruction_manager_.Clear();
  reconstruction_manager_widget_->Update();

  timer_.Reset();
  UpdateTimer();

  EnableBlockingActions();
  action_reconstruction_start_->setText(tr("Start reconstruction"));
  action_reconstruction_pause_->setEnabled(false);

  RenderClear();
}

void MainWindow::ReconstructionNormalize() {
  if (!IsSelectedReconstructionValid()) {
    return;
  }
  action_reconstruction_step_->setEnabled(false);
  reconstruction_manager_.Get(SelectedReconstructionIdx()).Normalize();
  action_reconstruction_step_->setEnabled(true);
}

bool MainWindow::ReconstructionOverwrite() {
  if (reconstruction_manager_.Size() == 0) {
    ReconstructionReset();
    return true;
  }

  QMessageBox::StandardButton reply = QMessageBox::question(
      this, "",
      tr("Do you really want to overwrite the existing reconstruction?"),
      QMessageBox::Yes | QMessageBox::No);
  if (reply == QMessageBox::No) {
    return false;
  } else {
    ReconstructionReset();
    return true;
  }
}

void MainWindow::BundleAdjustment() {
  if (!IsSelectedReconstructionValid()) {
    return;
  }

  bundle_adjustment_widget_->Show(
      &reconstruction_manager_.Get(SelectedReconstructionIdx()));
}

void MainWindow::DenseReconstruction() {
  if (HasSelectedReconstruction()) {
    dense_reconstruction_widget_->Show(
        &reconstruction_manager_.Get(SelectedReconstructionIdx()));
  } else {
    dense_reconstruction_widget_->Show(nullptr);
  }
}
void MainWindow::LoadLidarPoint() {
  if (!lidar_map_show_) {
    std::cout << std::endl;
    std::cout << "Point cloud display on" << std::endl;
    std::cout << std::endl;

    model_viewer_widget_->UploadLidarMapData();
    action_load_lidar_map_->setText(tr("Point cloud display off"));
    lidar_map_show_ = true;
  } else {
    std::cout << std::endl;
    std::cout << "Point cloud display off" << std::endl;
    std::cout << std::endl;

    action_load_lidar_map_->setText(tr("Point cloud display on"));
    model_viewer_widget_->RemoveLidarMapData();
    lidar_map_show_ = false;
  }
}

void MainWindow::LoadOurLidarPoint() {
  // Always prompt the user to choose a point-cloud file so the user can
  // explicitly select which file to load (do not reuse a previous selection).
  QString filter = tr("Point Cloud Files (*.ply *.pcd);;All Files (*.*)");
  QString file_path = QFileDialog::getOpenFileName(this, tr("Open point cloud"),
                                                   QString(), filter);

  if (file_path.isEmpty()) {
    // User cancelled the dialog: do nothing.
    return;
  }

  // Store chosen path in options so ModelViewerWidget can find it.
  options_.mapper->our_lidar_pointcloud_path = file_path.toStdString();

  std::cout << std::endl;
  std::cout << "Point cloud display on: "
            << options_.mapper->our_lidar_pointcloud_path << std::endl;
  std::cout << std::endl;

  // Load and upload the chosen point cloud into the viewer.
  model_viewer_widget_->UploadOurLidarMapData();
  action_load_our_lidar_map_->setText(tr("Point cloud display successful"));
  // lidar_map_show_ = true;    不占用开关变量
}

void MainWindow::RegisterAndMergePointClouds() {
  QString filter = tr("Point Cloud Files (*.ply);;All Files (*.*)");
  QStringList files = QFileDialog::getOpenFileNames(
      this, tr("Select point clouds (first frame = world)"), QString(), filter);

  if (files.size() < 2) {
    QMessageBox::warning(this, tr("Select files"),
                         tr("Please select at least two PLY files (frame 0 is "
                            "the world frame)."));
    return;
  }

  QString out_default = QDir::homePath() + "/merged_pcd_teaser.ply";
  std::cout << "Default output merged point cloud path" << std::endl;
  // QString out_path = QFileDialog::getSaveFileName(
  //     this, tr("Save merged point cloud as"), out_default, filter);
  QString out_path = out_default;
  std::cout << "Chosen output merged point cloud path: "
            << out_path.toStdString() << std::endl;

  if (out_path.isEmpty()) {
    std::cout << "Output path is empty. Operation cancelled." << std::endl;
    return;
  }
  std::cout << "Output merged point cloud to: " << out_path.toStdString()
            << std::endl;

  // 将文件列表转换为线程安全的 std::string，避免在后台线程直接使用 Qt 对象。
  std::vector<std::string> file_paths;
  file_paths.reserve(files.size());
  for (const auto& f : files) {
    file_paths.push_back(f.toStdString());
  }

  const std::string out_path_str = out_path.toStdString();
  const double noise_bound = 0.001;
  const double normal_radius = 0.02;
  const double fpfh_radius = 0.04;
  auto show_error = [this](const QString& title, const QString& msg) {
    QMetaObject::invokeMethod(
        this, [this, title, msg]() { QMessageBox::critical(this, title, msg); },
        Qt::QueuedConnection);
  };

  auto show_info = [this](const QString& title, const QString& msg) {
    QMetaObject::invokeMethod(
        this,
        [this, title, msg]() { QMessageBox::information(this, title, msg); },
        Qt::QueuedConnection);
  };
  // 简单体素下采样，体素中心取第一次命中的点。
  auto downsample_cloud = [](const teaser::PointCloud& input,
                             const float voxel_size) {
    struct VKey {
      int x, y, z;
      bool operator==(const VKey& other) const {
        return x == other.x && y == other.y && z == other.z;
      }
    };
    struct VKeyHash {
      size_t operator()(const VKey& k) const {
        const uint64_t hx = static_cast<uint32_t>(k.x);
        const uint64_t hy = static_cast<uint32_t>(k.y);
        const uint64_t hz = static_cast<uint32_t>(k.z);
        return std::hash<uint64_t>{}((hx << 42) ^ (hy << 21) ^ hz);
      }
    };

    std::unordered_map<VKey, teaser::PointXYZ, VKeyHash> voxels;
    voxels.reserve(input.size());

    for (const auto& p : input) {
      const int vx = static_cast<int>(std::floor(p.x / voxel_size));
      const int vy = static_cast<int>(std::floor(p.y / voxel_size));
      const int vz = static_cast<int>(std::floor(p.z / voxel_size));
      voxels.emplace(VKey{vx, vy, vz}, p);
    }

    teaser::PointCloud output;
    output.reserve(voxels.size());
    for (const auto& kv : voxels) {
      output.push_back(kv.second);
    }
    return output;
  };

  // 持有已配准的点云数据（用于直接渲染，不经磁盘）。
  // 使用 shared_ptr 防止 RegisterAndMergePointClouds 返回后被释放。
  auto merged_display_points =
      std::make_shared<std::vector<LidarPointPainter::Data>>();
  // 用线段绘制相机视锥体（替代原先的单点标记）。
  auto pose_frustum_lines = std::make_shared<std::vector<LinePainter::Data>>();
  auto append_pose_marker = [pose_frustum_lines](const Eigen::Matrix4d& T,
                                                 const Eigen::Vector3f& color) {
    auto& lines = *pose_frustum_lines;

    const Eigen::Matrix3d R = T.block<3, 3>(0, 0);
    const Eigen::Vector3d t = T.block<3, 1>(0, 3);

    // 视锥体尺寸（缩小一些以减少遮挡）。
    const float depth = 0.25f;   // 平面距离相机中心
    const float half_w = 0.12f;  // 平面半宽
    const float half_h = 0.09f;  // 平面半高

    // 相机坐标系下的四个角（假设相机前向为 -Z）。
    const Eigen::Vector3d tl(-half_w, half_h, -depth);
    const Eigen::Vector3d tr(half_w, half_h, -depth);
    const Eigen::Vector3d bl(-half_w, -half_h, -depth);
    const Eigen::Vector3d br(half_w, -half_h, -depth);
    const Eigen::Vector3d c(0.0, 0.0, 0.0);

    auto to_world = [&R, &t](const Eigen::Vector3d& p) { return R * p + t; };

    const Eigen::Vector3d tl_w = to_world(tl);
    const Eigen::Vector3d tr_w = to_world(tr);
    const Eigen::Vector3d bl_w = to_world(bl);
    const Eigen::Vector3d br_w = to_world(br);
    const Eigen::Vector3d c_w = to_world(c);

    // 颜色归一化到 [0,1]，否则 30/50/205 会被夹到 1 变成白色。
    const float cr = color.x() / 255.0f;
    const float cg = color.y() / 255.0f;
    const float cb = color.z() / 255.0f;

    auto make_point = [cr, cg, cb](const Eigen::Vector3d& p) {
      return PointPainter::Data(static_cast<float>(p.x()),
                                static_cast<float>(p.y()),
                                static_cast<float>(p.z()), cr, cg, cb, 0.95f);
    };

    auto add_line = [&lines, &make_point](const Eigen::Vector3d& p1,
                                          const Eigen::Vector3d& p2) {
      LinePainter::Data line;
      line.point1 = make_point(p1);
      line.point2 = make_point(p2);
      lines.push_back(line);
    };

    // 四条从相机中心到平面四角的线
    add_line(c_w, tl_w);
    add_line(c_w, tr_w);
    add_line(c_w, bl_w);
    add_line(c_w, br_w);

    // 平面四条边
    add_line(tl_w, tr_w);
    add_line(tr_w, br_w);
    add_line(br_w, bl_w);
    add_line(bl_w, tl_w);

    std::cout << "Added pose frustum at t = [" << c_w.transpose() << "]"
              << std::endl;
    std::cout << "Total pose frustums: " << lines.size() / 8 << std::endl;
  };
  auto append_cloud_to_display = [merged_display_points, &downsample_cloud](
                                     const teaser::PointCloud& cloud) {
    auto& points = *merged_display_points;
    const size_t cur = points.size();
    size_t add = cloud.size();
    const size_t kMaxDisplayPoints = 5'000'000;  // 控制显示容量上限

    const teaser::PointCloud* source = &cloud;
    teaser::PointCloud downsampled;

    if (cur + add > kMaxDisplayPoints) {
      downsampled = downsample_cloud(cloud, 0.005f);  // 1 cm 体素降采样
      source = &downsampled;
      add = source->size();
      if (cur + add > kMaxDisplayPoints) {
        add = kMaxDisplayPoints > cur ? kMaxDisplayPoints - cur : 0;
      }
    }

    if (add == 0) {
      return;
    }

    if (add <= points.max_size() - cur) {
      points.reserve(cur + add);
    }

    size_t appended = 0;
    for (const auto& p : *source) {
      if (appended >= add) {
        break;
      }
      points.emplace_back(p.x, p.y, p.z, 255.0f, 165.0f, 0.0f, 1.0f);
      ++appended;
    }
  };

  auto upload_points = [this](std::vector<LidarPointPainter::Data> data) {
    model_viewer_widget_->UploadLidarPoints(data);
  };

  auto upload_merged_and_poses = [upload_points, merged_display_points,
                                  pose_frustum_lines, this]() {
    // 更新点云
    std::vector<LidarPointPainter::Data> combined_points;
    combined_points.reserve(merged_display_points->size());
    combined_points.insert(combined_points.end(),
                           merged_display_points->begin(),
                           merged_display_points->end());
    upload_points(std::move(combined_points));

    // 更新位姿视锥体线段
    model_viewer_widget_->UploadPoseFrustumLines(*pose_frustum_lines);
  };

  thread_control_widget_->StartFunction("Registering...", [=]() {
    teaser::PLYReader reader;
    teaser::PLYWriter writer;
    teaser::PointCloud base_cloud;

    std::cout << "Reading base frame (0): " << file_paths[0] << std::endl;
    auto status = reader.read(file_paths[0], base_cloud);
    std::cout << "Read status: " << status << std::endl;
    if (status != 0) {
      show_error(
          tr("Read failed"),
          tr("Failed to read %1").arg(QString::fromStdString(file_paths[0])));
      std::cout << "Failed to read base frame." << std::endl;
      return;
    }

    std::cout << "Base frame (0): " << file_paths[0]
              << " | points: " << base_cloud.size() << std::endl;

    const float voxel_size = 0.005f;  // 1 cm 体素
    base_cloud = downsample_cloud(base_cloud, voxel_size);

    teaser::FPFHEstimation fpfh;
    auto base_desc =
        fpfh.computeFPFHFeatures(base_cloud, normal_radius, fpfh_radius);
    append_cloud_to_display(base_cloud);

    const Eigen::Vector3f kBasePoseColor(255.0f, 0.0f, 0.0f);
    const Eigen::Vector3f kPoseColor(30.0f, 144.0f, 255.0f);
    append_pose_marker(Eigen::Matrix4d::Identity(), kBasePoseColor);

    teaser::PointCloud prev_cloud = base_cloud;
    auto prev_desc = base_desc;

    // 初始基准帧先推送一次，方便立即预览。
    QMetaObject::invokeMethod(
        this, [upload_merged_and_poses]() { upload_merged_and_poses(); },
        Qt::QueuedConnection);

    teaser::RobustRegistrationSolver::Params params;
    params.noise_bound = noise_bound;
    params.cbar2 = 1;
    params.estimate_scaling = false;
    params.rotation_max_iterations = 100;
    params.rotation_gnc_factor = 1.4;
    params.rotation_estimation_algorithm = teaser::RobustRegistrationSolver::
        ROTATION_ESTIMATION_ALGORITHM::GNC_TLS;
    params.rotation_cost_threshold = 0.005;

    std::vector<Eigen::Matrix4d> transforms;
    transforms.emplace_back(Eigen::Matrix4d::Identity());

    teaser::PointCloud merged = base_cloud;

    std::string poses_path = out_path_str + ".poses.txt";
    std::ofstream tf(poses_path.c_str());
    if (tf.is_open()) {
      tf << "Frame_i_to_base T (row-major)" << std::endl;
      tf << "Frame 0" << std::endl << Eigen::Matrix4d::Identity() << std::endl;
    }

    for (size_t i = 1; i < file_paths.size(); ++i) {
      teaser::PointCloud cur;
      if (reader.read(file_paths[i], cur) != 0) {
        show_error(
            tr("Read failed"),
            tr("Failed to read %1").arg(QString::fromStdString(file_paths[i])));
        std::cout << "Failed to read frame " << i << std::endl;
        return;
      }

      cur = downsample_cloud(cur, voxel_size);
      std::cout << "Frame " << i << " | downsampled points: " << cur.size()
                << std::endl;

      auto cur_desc = fpfh.computeFPFHFeatures(cur, normal_radius, fpfh_radius);

      teaser::Matcher matcher;
      auto corrs = matcher.calculateCorrespondences(
          cur, prev_cloud, *cur_desc, *prev_desc, false, true, false, 0.95);
      if (corrs.size() > 6500) {
        std::cout << "two much correspondences" << std::endl;
        corrs.resize(6500);
      }

      teaser::RobustRegistrationSolver solver(params);
      solver.solve(cur, prev_cloud, corrs);
      auto sol = solver.getSolution();

      const Eigen::Matrix4d& T_prev = transforms.back();
      const Eigen::Matrix3d R_prev = T_prev.block<3, 3>(0, 0);
      const Eigen::Vector3d t_prev = T_prev.block<3, 1>(0, 3);

      const Eigen::Matrix3d R_abs = R_prev * sol.rotation;
      const Eigen::Vector3d t_abs = R_prev * sol.translation + t_prev;

      Eigen::Matrix4d T = RtToT(R_abs, t_abs);
      transforms.push_back(T);

      std::cout << "Frame " << i << " -> base" << std::endl;
      std::cout << "R:\n" << sol.rotation << std::endl;
      std::cout << "t:\n" << sol.translation.transpose() << std::endl;
      std::cout << "T:\n" << T << std::endl;

      if (tf.is_open()) {
        tf << "Frame " << i << std::endl << T << std::endl;
      }

      teaser::PointCloud cur_aligned = cur;  // copy
      TransformInPlace(cur_aligned, R_abs, t_abs);
      for (const auto& point : cur_aligned) {
        merged.push_back(point);
      }
      append_cloud_to_display(cur_aligned);
      append_pose_marker(T, kPoseColor);

      // 更新上一帧用于下一次配准（使用原始坐标系的下采样云与特征）。
      prev_cloud = cur;
      prev_desc = cur_desc;

      // 直接把当前累计点云发到 UI 线程渲染，不经磁盘。
      QMetaObject::invokeMethod(
          this, [upload_merged_and_poses]() { upload_merged_and_poses(); },
          Qt::QueuedConnection);
      // std::this_thread::sleep_for(std::chrono::seconds(3));
    }

    // if (writer.write(out_path_str, merged) != 0) {
    //   show_error(tr("Write failed"),
    //              tr("Failed to write merged point cloud to %1")
    //                  .arg(QString::fromStdString(out_path_str)));
    //   return;
    // }

    if (tf.is_open()) {
      tf.close();
    }

    QMetaObject::invokeMethod(
        this, [upload_merged_and_poses]() { upload_merged_and_poses(); },
        Qt::QueuedConnection);

    const QString out_path_q = QString::fromStdString(out_path_str);
    show_info(tr("Done"),
              tr("Registered %1 frames.\nMerged cloud: %2\nPoses: %3")
                  .arg(static_cast<int>(file_paths.size()))
                  .arg(out_path_q)
                  .arg(out_path_q + ".poses.txt"));
  });
}

void MainWindow::SaveImagePoses() {
  if (!mapper_controller_->IsStarted() && !options_.Check()) {
    ShowInvalidProjectError();
    return;
  }
  if (mapper_controller_->IsStarted() || mapper_controller_->IsFinished()) {
    if (!HasSelectedReconstruction()) {
      std::cout << "No useful reconstruction result" << std::endl;
      return;
    }
  }

  if (options_.mapper->image_pose_save_folder == "") {
    std::cout << "Pose file path undefined" << std::endl;
  }

  const Reconstruction& reconstruction =
      reconstruction_manager_.Get(SelectedReconstructionIdx());
  std::string traj_path =
      options_.mapper->image_pose_save_folder + "/" + "pose.ply";
  std::ofstream traj_writeout;
  traj_writeout.open(traj_path, std::ios::out);
  if (!traj_writeout) {
    std::cout << "Write out traj fail" << std::endl;
    return;
  }

  // int image_num = mapper_controller_->database_cache_.NumImages();
  // std::vector<std::string> image_list = (options_.image_reader)->image_list;
  // int image_num = image_list.size();

  // std::unique_ptr<IncrementalMapperController> mapper_controller_
  int image_num = mapper_controller_->OriginImagesNum();
  // database_management_widget_-> NumImages();

  traj_writeout << "ply" << std::endl
                << "format ascii 1.0" << std::endl
                << "element vertex " << image_num << std::endl
                << "property float x" << std::endl
                << "property float y" << std::endl
                << "property float z" << std::endl
                << "property float roll" << std::endl
                << "property float pitch" << std::endl
                << "property float yaw" << std::endl
                << "end_header" << std::endl;

  const EIGEN_STL_UMAP(image_t, class Image) images = reconstruction.Images();
  for (int i = 1; i <= image_num; i++) {
    image_t image_id = i;
    auto iter = images.find(image_id);
    if (iter == images.end()) {
      traj_writeout << "nan" << " "
                    << "nan" << " "
                    << "nan" << " "
                    << "nan" << " "
                    << "nan" << " "
                    << "nan" << std::endl;
    } else {
      Image image = iter->second;
      const Eigen::Vector3d t_cw = image.Tvec();
      const Eigen::Vector4d q_cw = image.Qvec();

      Eigen::Quaterniond quaternion(q_cw(0), q_cw(1), q_cw(2), q_cw(3));
      Eigen::Matrix3d R_cw = quaternion.matrix();

      Eigen::Matrix3d R_wc = R_cw.transpose();
      Eigen::Vector3d t_wc = -R_wc * t_cw;
      // eular angle is radian[rad]
      Eigen::Vector3d euler_angle = R_wc.eulerAngles(1, 0, 2);
      double roll = euler_angle(2);
      double pitch = -euler_angle(1);
      double yaw = -euler_angle(0);

      if (pitch < -M_PI / 2 || pitch > M_PI / 2) {
        roll += M_PI;
        pitch = M_PI - pitch;
        yaw += M_PI;
      }

      if (roll < -M_PI)
        roll += 2 * M_PI;
      else if (roll > M_PI)
        roll -= 2 * M_PI;
      if (pitch < -M_PI)
        pitch += 2 * M_PI;
      else if (pitch > M_PI)
        pitch -= 2 * M_PI;
      if (yaw < -M_PI)
        yaw += 2 * M_PI;
      else if (yaw > M_PI)
        yaw -= 2 * M_PI;

      double tx = t_wc(2);
      double ty = -t_wc(0);
      double tz = -t_wc(1);
      traj_writeout << static_cast<float>(tx) << " " << static_cast<float>(ty)
                    << " " << static_cast<float>(tz) << " "
                    << static_cast<float>(roll) << " "
                    << static_cast<float>(pitch) << " "
                    << static_cast<float>(yaw) << std::endl;
    }
  }

  traj_writeout.close();

  std::cout << std::endl;
  std::cout << "Pose file saved to " << std::endl << traj_path << std::endl;
  std::cout << std::endl;
}

void MainWindow::Render() {
  if (reconstruction_manager_.Size() == 0) {
    return;
  }

  const Reconstruction& reconstruction =
      reconstruction_manager_.Get(SelectedReconstructionIdx());

  int refresh_rate;
  if (options_.render->adapt_refresh_rate) {
    refresh_rate = static_cast<int>(reconstruction.NumRegImages() / 50 + 1);
  } else {
    refresh_rate = options_.render->refresh_rate;
  }

  if (!render_options_widget_->automatic_update ||
      render_options_widget_->counter % refresh_rate != 0) {
    render_options_widget_->counter += 1;
    return;
  }

  render_options_widget_->counter += 1;

  RenderNow();
}

void MainWindow::RenderNow() {
  reconstruction_manager_widget_->Update();
  RenderSelectedReconstruction();
}
void MainWindow::RenderSelectedReconstruction() {
  if (reconstruction_manager_.Size() == 0) {
    RenderClear();
    return;
  }
  const size_t reconstruction_idx = SelectedReconstructionIdx();
  model_viewer_widget_->reconstruction =
      &reconstruction_manager_.Get(reconstruction_idx);
  model_viewer_widget_->ReloadReconstruction();
}

void MainWindow::RenderClear() {
  reconstruction_manager_widget_->SelectReconstruction(
      ReconstructionManagerWidget::kNewestReconstructionIdx);
  model_viewer_widget_->ClearReconstruction();
}

void MainWindow::RenderOptions() {
  render_options_widget_->show();
  render_options_widget_->raise();
}

void MainWindow::SelectReconstructionIdx(const size_t) {
  RenderSelectedReconstruction();
}

size_t MainWindow::SelectedReconstructionIdx() {
  size_t reconstruction_idx =
      reconstruction_manager_widget_->SelectedReconstructionIdx();
  if (reconstruction_idx ==
      ReconstructionManagerWidget::kNewestReconstructionIdx) {
    if (reconstruction_manager_.Size() > 0) {
      reconstruction_idx = reconstruction_manager_.Size() - 1;
    }
  }
  return reconstruction_idx;
}

bool MainWindow::HasSelectedReconstruction() {
  const size_t reconstruction_idx =
      reconstruction_manager_widget_->SelectedReconstructionIdx();
  if (reconstruction_idx ==
      ReconstructionManagerWidget::kNewestReconstructionIdx) {
    if (reconstruction_manager_.Size() == 0) {
      return false;
    }
  }
  return true;
}

bool MainWindow::IsSelectedReconstructionValid() {
  if (!HasSelectedReconstruction()) {
    QMessageBox::critical(this, "", tr("No reconstruction selected"));
    return false;
  }
  return true;
}

void MainWindow::GrabImage() {
  QString file_name = QFileDialog::getSaveFileName(this, tr("Save image"), "",
                                                   tr("Images (*.png *.jpg)"));
  if (file_name != "") {
    if (!HasFileExtension(file_name.toUtf8().constData(), ".png") &&
        !HasFileExtension(file_name.toUtf8().constData(), ".jpg")) {
      file_name += ".png";
    }
    QImage image = model_viewer_widget_->GrabImage();
    image.save(file_name);
  }
}

void MainWindow::UndistortImages() {
  if (!IsSelectedReconstructionValid()) {
    return;
  }
  undistortion_widget_->Show(
      reconstruction_manager_.Get(SelectedReconstructionIdx()));
}

void MainWindow::ReconstructionStats() {
  if (!IsSelectedReconstructionValid()) {
    return;
  }
  reconstruction_stats_widget_->show();
  reconstruction_stats_widget_->raise();
  reconstruction_stats_widget_->Show(
      reconstruction_manager_.Get(SelectedReconstructionIdx()));
}

void MainWindow::MatchMatrix() { match_matrix_widget_->Show(); }

void MainWindow::ShowLog() {
  log_widget_->show();
  log_widget_->raise();
  dock_log_widget_->show();
  dock_log_widget_->raise();
}

void MainWindow::ExtractColors() {
  if (!IsSelectedReconstructionValid()) {
    return;
  }

  thread_control_widget_->StartFunction("Extracting colors...", [this]() {
    auto& reconstruction =
        reconstruction_manager_.Get(SelectedReconstructionIdx());
    reconstruction.ExtractColorsForAllImages(*options_.image_path);
  });
}

void MainWindow::SetOptions() {
  QStringList data_items;
  data_items << "Individual images"
             << "Video frames"
             << "Internet images";
  bool data_ok;
  const QString data_item =
      QInputDialog::getItem(this, "", "Data:", data_items, 0, false, &data_ok);
  if (!data_ok) {
    return;
  }

  QStringList quality_items;
  quality_items << "Low"
                << "Medium"
                << "High"
                << "Extreme";
  bool quality_ok;
  const QString quality_item = QInputDialog::getItem(
      this, "", "Quality:", quality_items, 2, false, &quality_ok);
  if (!quality_ok) {
    return;
  }

  const bool kResetPaths = false;
  options_.ResetOptions(kResetPaths);

  if (data_item == "Individual images") {
    options_.ModifyForIndividualData();
  } else if (data_item == "Video frames") {
    options_.ModifyForVideoData();
  } else if (data_item == "Internet images") {
    options_.ModifyForInternetData();
  } else {
    LOG(FATAL) << "Data type does not exist";
  }

  if (quality_item == "Low") {
    options_.ModifyForLowQuality();
  } else if (quality_item == "Medium") {
    options_.ModifyForMediumQuality();
  } else if (quality_item == "High") {
    options_.ModifyForHighQuality();
  } else if (quality_item == "Extreme") {
    options_.ModifyForExtremeQuality();
  } else {
    LOG(FATAL) << "Quality level does not exist";
  }
}

void MainWindow::ResetOptions() {
  const bool kResetPaths = false;
  options_.ResetOptions(kResetPaths);
}

void MainWindow::About() {
  QMessageBox::about(
      this, tr("About"),
      QString().asprintf("<span style='font-weight:normal'><b>%s</b><br />"
                         "<small>(%s)</small><br /><br />"
                         "<b>Author:</b> Johannes L. Schönberger<br /><br />"
                         "<b>Email:</b> jsch-at-demuc-dot-de</span>",
                         GetVersionInfo().c_str(), GetBuildInfo().c_str()));
}

void MainWindow::Documentation() {
  QDesktopServices::openUrl(QUrl("https://colmap.github.io/"));
}

void MainWindow::Support() {
  QDesktopServices::openUrl(
      QUrl("https://groups.google.com/forum/#!forum/colmap"));
}

void MainWindow::RenderToggle() {
  if (render_options_widget_->automatic_update) {
    render_options_widget_->automatic_update = false;
    render_options_widget_->counter = 0;
    action_render_toggle_->setIcon(QIcon(":/media/render-disabled.png"));
    action_render_toggle_->setText(tr("Enable rendering"));
  } else {
    render_options_widget_->automatic_update = true;
    render_options_widget_->counter = 0;
    Render();
    action_render_toggle_->setIcon(QIcon(":/media/render-enabled.png"));
    action_render_toggle_->setText(tr("Disable rendering"));
  }
}

void MainWindow::UpdateTimer() {
  const int elapsed_time = static_cast<int>(timer_.ElapsedSeconds());
  const int seconds = elapsed_time % 60;
  const int minutes = (elapsed_time / 60) % 60;
  const int hours = (elapsed_time / 3600) % 24;
  const int days = elapsed_time / 86400;
  statusbar_timer_label_->setText(QString().asprintf(
      "Time %02d:%02d:%02d:%02d", days, hours, minutes, seconds));
}

void MainWindow::ShowInvalidProjectError() {
  QMessageBox::critical(this, "",
                        tr("You must create a valid project using: <i>File > "
                           "New project</i> or <i>File > Edit project</i>"));
}

void MainWindow::EnableBlockingActions() {
  for (auto& action : blocking_actions_) {
    action->setEnabled(true);
  }
}

void MainWindow::DisableBlockingActions() {
  for (auto& action : blocking_actions_) {
    action->setDisabled(true);
  }
}

void MainWindow::UpdateWindowTitle() {
  if (*options_.project_path == "") {
    setWindowTitle(QString::fromStdString("Colmap-PCD"));
  } else {
    std::string project_title = *options_.project_path;
    if (project_title.size() > 80) {
      project_title =
          "..." + project_title.substr(project_title.size() - 77, 77);
    }
    setWindowTitle(QString::fromStdString("Colmap-PCD - " + project_title));
  }
}

}  // namespace colmap
