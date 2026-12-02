// face_detector.h
//
// FaceDetector runs YuNet continuously on a background thread, reading frames
// from the camera opened in init(). The thread publishes its most recent
// result, which the owner reads with getLatestDetection()/getLatestImage().
//
// Usage:
// FaceDetector detector;
// if (!detector.init("models/face_detection_yunet_2023mar.onnx", 0,
//                    cv::Size(640, 480), cv::Rect()))
//     return false;
// ...
// const std::vector<Detection> faces = detector.getLatestDetection();
// detector.release();

#ifndef __FACE_DETECTOR_H__
#define __FACE_DETECTOR_H__

#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

#include "yunet.h"

class FaceDetector {
public:
    FaceDetector() = default;
    ~FaceDetector();

    FaceDetector(const FaceDetector&) = delete;
    FaceDetector& operator=(const FaceDetector&) = delete;

    // Loads the YuNet model, opens the camera (negative index: no camera, the
    // thread idles) and starts the detection thread. Only roi of each camera
    // frame is fed to YuNet; an empty rect means the whole frame. Detections
    // are still reported in full-frame coordinates. Returns false on error.
    bool init(const std::string& modelPath, int cameraIndex,
              const cv::Size& inputSize, const cv::Rect& roi);

    // Stops the detection thread, then releases the camera and the model.
    // Safe to call more than once and without a successful init().
    void release();

    // Returns a copy of the detections produced by the last processed frame.
    std::vector<Detection> getLatestDetection();

    // Returns a copy of the frame the latest detections were computed on.
    // Empty until the first frame has been processed.
    cv::Mat getLatestImage();

private:
    void detectionLoop();

    YuNet yunet_;
    cv::VideoCapture camera_;
    cv::Rect roi_;                    // camera pixels fed to YuNet; empty = all

    std::thread thread_;
    std::mutex mutex_;
    std::condition_variable wakeup_;
    bool running_ = false;
    bool frameSizeChecked_ = false;   // detection thread only
    bool roiWarned_ = false;          // detection thread only

    // Guarded by mutex_.
    std::vector<Detection> latestDetections_;
    cv::Mat latestImage_;
};

#endif // __FACE_DETECTOR_H__