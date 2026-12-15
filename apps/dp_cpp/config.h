#ifndef __CONFIG_H__
#define __CONFIG_H__

#include <opencv2/core.hpp>

struct Projector {
    static constexpr int width = 1920;
    static constexpr int height = 1080;
};

struct Camera {
    static const int width;
    static const int height;
    static const int index;
};

struct Roi {
    static const cv::Rect calib_fp;
    static const cv::Rect calib_gp;
    static const cv::Rect autofocus;
};

struct Demura {
    static const int lut_width  = 128;
    static const int lut_height = 72;
    static const int lut_depth  = 33;
};

#endif