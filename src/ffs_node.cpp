// Fast-FoundationStereo GPU node (ROS 1 / catkin): TensorRT on NVIDIA or MIGraphX on AMD.
// Subscribes to a rectified stereo pair (ApproximateTime sync) + right CameraInfo, runs one or more
// chained inference engines, publishes disparity (px) and depth (m, 32FC1, NaN = invalid).
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <cv_bridge/cv_bridge.h>
#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/synchronizer.h>
#include <ros/ros.h>
#include <sensor_msgs/CameraInfo.h>
#include <sensor_msgs/Image.h>
#include <geometry_msgs/PoseStamped.h>
#include <sensor_msgs/image_encodings.h>
#include <opencv2/imgproc.hpp>

#include "ffs_xgpu_ros/engine_factory.hpp"

class FfsNode {
public:
  FfsNode(ros::NodeHandle& nh, ros::NodeHandle& pnh) {
    std::vector<std::string> engine_paths, links;
    pnh.getParam("engine_paths", engine_paths);
    pnh.getParam("links", links);
    pnh.param<std::string>("left_input_name", left_name_, "");
    pnh.param<std::string>("right_input_name", right_name_, "");
    pnh.param<std::string>("disparity_output_name", disp_name_, "");
    pnh.param("min_disparity", min_disp_, 0.5);
    pnh.param("max_depth", max_depth_, 20.0);
    pnh.param("fx", fx_, 0.0);
    pnh.param("baseline", baseline_, 0.0);
    double slop;
    pnh.param("sync_slop", slop, 0.01);
    std::string left_topic, right_topic, info_topic, depth_topic, disp_topic, image_topic, camera_pose_topic;
    pnh.param<std::string>("left_image_topic", left_topic, "left/image_rect");
    pnh.param<std::string>("right_image_topic", right_topic,
                           "right/image_rect");
    pnh.param<std::string>("right_camera_info_topic", info_topic,
                           "right/camera_info");
    pnh.param<std::string>("depth_topic", depth_topic, "depth/image");
    pnh.param<std::string>("disparity_topic", disp_topic, "disparity/image");
    pnh.param<std::string>("left_image_resized", image_topic, "/image");
    pnh.param<std::string>("pose_topic", camera_pose_topic, "camera_pose");

    if (engine_paths.empty())
      throw std::runtime_error("parameter engine_paths is empty");
    for (const auto& p : engine_paths)
      engines_.push_back(ffs_xgpu::makeEngine(p));
    // engine wiring: connect outputs of earlier engines to inputs of later engines based on links
    wire(links);
    allocHost();  // allocate pinned host memory for input/output tensors
    FFS_GPU_CHECK(gpuStreamCreate(&stream_));

    if (fx_ > 0.0 && baseline_ > 0.0)
      have_info_ = true;
    info_sub_ = nh.subscribe(info_topic, 1, &FfsNode::onInfo, this);
    depth_pub_ = nh.advertise<sensor_msgs::Image>(depth_topic, 1);
    disp_pub_ = nh.advertise<sensor_msgs::Image>(disp_topic, 1);
    img_pub_ = nh.advertise<sensor_msgs::Image>(image_topic, 1);

    left_sub_.reset(
      new message_filters::Subscriber<sensor_msgs::Image>(nh, left_topic, 2));
    right_sub_.reset(
      new message_filters::Subscriber<sensor_msgs::Image>(nh, right_topic, 2));
    pose_sub_.reset(
      new message_filters::Subscriber<geometry_msgs::PoseStamped>(nh, camera_pose_topic, 2));
    sync_.reset(new Sync(SyncPolicy(5), *left_sub_, *right_sub_, *pose_sub_));
    sync_->setMaxIntervalDuration(ros::Duration(slop));
    sync_->registerCallback(&FfsNode::onPair, this);

    warmup();
    ROS_INFO("ready (%s): engine input %dx%d (WxH)", ffs_xgpu::kBackendName, W_, H_);
  }

  ~FfsNode() {
    if (stream_) {
      gpuStreamSynchronize(stream_);
      gpuStreamDestroy(stream_);
    }
    if (h_left_)
      gpuFreeHost(h_left_);
    if (h_right_)
      gpuFreeHost(h_right_);
    if (h_disp_)
      gpuFreeHost(h_disp_);
  }

private:
  using SyncPolicy = message_filters::sync_policies::ApproximateTime<
    sensor_msgs::Image, sensor_msgs::Image, geometry_msgs::PoseStamped>;
  using Sync = message_filters::Synchronizer<SyncPolicy>;

  void onInfo(const sensor_msgs::CameraInfoConstPtr& m) {
    if (have_info_ || m->P[0] <= 0.0)
      return;
    const double b = std::abs(m->P[3] / m->P[0]);
    if (b <= 0.0)
      return;  // not a right-camera P matrix
    fx_ = m->P[0];
    baseline_ = b;
    have_info_ = true;
    ROS_INFO("intrinsics: fx=%.3f baseline=%.4f m", fx_, baseline_);
  }

  // ---- engine wiring ------------------------------------------------------------------
  void wire(const std::vector<std::string>& links) {
    std::map<std::string, std::string>
      link_for_input;  // later-engine input -> earlier output
    for (const auto& l : links) {
      const auto p = l.find(':');
      if (p == std::string::npos)
        throw std::runtime_error("bad link '" + l + "', expected out:in");
      link_for_input[l.substr(p + 1)] = l.substr(0, p);
    }

    for (size_t k = 0; k < engines_.size(); ++k)
      for (const auto& t : engines_[k]->tensors()) {
        std::string dims;
        for (size_t d = 0; d < t.dims.size(); ++d)
          dims += (d ? "x" : "") + std::to_string(t.dims[d]);
        ROS_INFO("engine %zu %s '%s' [%s] dtype=%s", k,
                 t.is_input ? "IN " : "OUT", t.name.c_str(), dims.c_str(),
                 ffs_xgpu::dtypeName(t.type));
      }

    auto& e0 = *engines_[0];
    std::vector<std::string> ins;
    for (const auto& t : e0.tensors())
      if (t.is_input)
        ins.push_back(t.name);
    if (left_name_.empty() || right_name_.empty()) {
      if (ins.size() < 2)
        throw std::runtime_error("engine 0 needs >=2 inputs (left,right)");
      left_name_ = ins[0];
      right_name_ = ins[1];
      ROS_WARN("left/right input names not set; assuming '%s' / '%s'",
               left_name_.c_str(), right_name_.c_str());
    }
    left_t_ = e0.find(left_name_);
    right_t_ = e0.find(right_name_);
    if (!left_t_ || !right_t_)
      throw std::runtime_error("left/right input name not found in engine 0");

    for (size_t k = 1; k < engines_.size(); ++k) {
      for (auto& t : engines_[k]->tensors()) {
        if (!t.is_input)
          continue;
        const auto it = link_for_input.find(t.name);
        const std::string want =
          it != link_for_input.end() ? it->second : t.name;
        void* src = nullptr;
        size_t bytes = 0;
        for (size_t j = 0; j < k && !src; ++j)
          if (auto* o = engines_[j]->find(want); o && !o->is_input) {
            src = o->dev;
            bytes = o->bytes;
          }
        if (!src)
          if (auto* i0 = e0.find(want);
              i0 && i0->is_input) {  // e.g. image reused by a later stage
            src = i0->dev;
            bytes = i0->bytes;
          }
        if (!src)
          throw std::runtime_error(
            "engine " + std::to_string(k) + " input '" + t.name +
            "' has no source; set the 'links' param (see logged tensor names)");
        if (bytes != t.bytes)
          throw std::runtime_error("size mismatch linking '" + want + "' -> '" +
                                   t.name + "'");
        engines_[k]->alias(t.name, src);
      }
    }

    auto& last = *engines_.back();
    if (disp_name_.empty()) {
      for (const auto& t : last.tensors())
        if (!t.is_input) {
          disp_name_ = t.name;
          break;
        }
      ROS_WARN("disparity_output_name not set; assuming '%s'",
               disp_name_.c_str());
    }
    disp_t_ = last.find(disp_name_);
    if (!disp_t_)
      throw std::runtime_error("disparity output not found: " + disp_name_);

    for (auto* t : {left_t_, right_t_, disp_t_})
      if (t->type != ffs_xgpu::DType::kFloat)
        throw std::runtime_error("I/O tensor '" + t->name +
                                 "' is not FP32 (build engine with FP32 I/O)");
    if (left_t_->dims.size() != 4 || left_t_->dims[1] != 3)
      throw std::runtime_error("expected left input NCHW with C=3");
    H_ = static_cast<int>(left_t_->dims[2]);
    W_ = static_cast<int>(left_t_->dims[3]);
    if (disp_t_->count != static_cast<size_t>(H_) * W_)
      throw std::runtime_error("disparity output element count != H*W");
  }

  void allocHost() {
    FFS_GPU_CHECK(
      gpuMallocHost(reinterpret_cast<void**>(&h_left_), left_t_->bytes));
    FFS_GPU_CHECK(
      gpuMallocHost(reinterpret_cast<void**>(&h_right_), right_t_->bytes));
    FFS_GPU_CHECK(
      gpuMallocHost(reinterpret_cast<void**>(&h_disp_), disp_t_->bytes));
  }

  // ---- inference ----------------------------------------------------------------------
  void preprocess(const cv::Mat& rgb, float* dst) const {
    // Matches the repo's run_demo_single_trt.py: RGB, INTER_LINEAR resize,
    // then ImageNet normalisation (img/255 - mean) / std, planar CHW.
    cv::Mat resized;
    cv::resize(rgb, resized, cv::Size(W_, H_), 0, 0, cv::INTER_LINEAR);
    static const float mean[3] = {0.485f, 0.456f, 0.406f}; // ImageNet mean for RGB channels
    static const float stdv[3] = {0.229f, 0.224f, 0.225f}; // ImageNet std for RGB channels
    cv::Mat ch[3];
    cv::split(resized, ch);  // 8-bit planes R, G, B
    for (int c = 0; c < 3; ++c) {
      cv::Mat out(H_, W_, CV_32F,
                  dst + static_cast<size_t>(c) * H_ * W_);  // pinned buffer
      ch[c].convertTo(out, CV_32F, 1.0 / (255.0 * stdv[c]), -mean[c] / stdv[c]);
    }
  }

  void infer() {
    FFS_GPU_CHECK(gpuMemcpyAsync(left_t_->dev, h_left_, left_t_->bytes,
                                   gpuMemcpyHostToDevice, stream_));
    FFS_GPU_CHECK(gpuMemcpyAsync(right_t_->dev, h_right_, right_t_->bytes,
                                   gpuMemcpyHostToDevice, stream_));
    for (auto& e : engines_)
      if (!e->enqueue(stream_))
        throw std::runtime_error("engine enqueue failed");
    FFS_GPU_CHECK(gpuMemcpyAsync(h_disp_, disp_t_->dev, disp_t_->bytes,
                                   gpuMemcpyDeviceToHost, stream_));
    FFS_GPU_CHECK(gpuStreamSynchronize(stream_));
  }

  void warmup() {
    std::fill(h_left_, h_left_ + left_t_->count, 0.f);
    std::fill(h_right_, h_right_ + right_t_->count, 0.f);
    for (int i = 0; i < 2; ++i)
      infer();
  }

  void onPair(const sensor_msgs::ImageConstPtr& l,
              const sensor_msgs::ImageConstPtr& r,
              const geometry_msgs::PoseStampedConstPtr& pose) {
    if (!have_info_) {
      ROS_WARN_THROTTLE(2.0, "waiting for camera_info (or fx/baseline params)");
      return;
    }
    try {
      const cv::Mat L =
        cv_bridge::toCvShare(l, sensor_msgs::image_encodings::RGB8)->image;
      const cv::Mat R =
        cv_bridge::toCvShare(r, sensor_msgs::image_encodings::RGB8)->image;
      if (L.size() != R.size()) {
        ROS_WARN_THROTTLE(2.0, "left/right size mismatch");
        return;
      }
      preprocess(L, h_left_);
      preprocess(R, h_right_);
      infer();

      // Disparity back to input resolution; the horizontal scale applies to disparity values.
      const cv::Mat disp_e(H_, W_, CV_32F, h_disp_);
      cv::Mat disp;
      cv::resize(disp_e, disp, L.size(), 0, 0, cv::INTER_LINEAR);
      disp *= static_cast<float>(L.cols) / static_cast<float>(W_);

      cv::Mat depth(L.size(), CV_32F);
      const float nan = std::numeric_limits<float>::quiet_NaN();
      const float num = static_cast<float>(fx_ * baseline_);
      const float md = static_cast<float>(min_disp_),
                  zmax = static_cast<float>(max_depth_);
      for (int y = 0; y < disp.rows; ++y) {
        const float* d = disp.ptr<float>(y);
        float* z = depth.ptr<float>(y);
        for (int x = 0; x < disp.cols; ++x) {
          const float zz = d[x] > md ? num / d[x] : nan;
          z[x] = (zz > zmax) ? nan : zz;
        }
      }
      // img_pub_.publish(cv_bridge::CvImage(l->header, "rgb8", ));
      depth_pub_.publish(
        cv_bridge::CvImage(l->header, "32FC1", depth).toImageMsg());
      disp_pub_.publish(
        cv_bridge::CvImage(l->header, "32FC1", disp).toImageMsg());
    } catch (const std::exception& e) {
      ROS_ERROR("inference failed: %s", e.what());
    }
  }
  
private:
  std::vector<std::unique_ptr<ffs_xgpu::InferEngine>> engines_;
  ffs_xgpu::IOTensor *left_t_{nullptr}, *right_t_{nullptr}, *disp_t_{nullptr};
  std::string left_name_, right_name_, disp_name_;
  int H_{0}, W_{0};
  float *h_left_{nullptr}, *h_right_{nullptr}, *h_disp_{nullptr};
  gpuStream_t stream_{nullptr};

  double fx_{0}, baseline_{0}, min_disp_{0.5}, max_depth_{20.0};
  bool have_info_{false};

  ros::Subscriber info_sub_;
  ros::Publisher depth_pub_, disp_pub_, img_pub_;
  std::unique_ptr<message_filters::Subscriber<sensor_msgs::Image>> left_sub_,
    right_sub_;
  std::unique_ptr<message_filters::Subscriber<geometry_msgs::PoseStamped>> pose_sub_;
  std::unique_ptr<Sync> sync_;
};

int main(int argc, char** argv) {
  ros::init(argc, argv, "ffs_stereo");
  ros::NodeHandle nh, pnh("~");
  try {
    FfsNode node(nh, pnh);
    ros::spin();
  } catch (const std::exception& e) {
    ROS_FATAL("%s", e.what());
    return 1;
  }
  return 0;
}
