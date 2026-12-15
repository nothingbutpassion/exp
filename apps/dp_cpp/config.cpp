#include "config.h"

// const int Camera::width = 640;
// const int Camera::height = 480;
// const int Camera::index = 1;
// const cv::Rect Roi::calib_fp = { 640/4, 480/4, 640/2, 480/2 }; 
// const cv::Rect Roi::calib_gp = { 640/4, 480/4, 640/2, 480/2 };
// const cv::Rect Roi::autofocus = { 640/4, 480/4, 640/2, 480/2 }; 

const int Camera::width = 1920;
const int Camera::height = 1080;
const int Camera::index = 1;
const cv::Rect Roi::calib_fp = { 0, 0, 1920, 1080 };
const cv::Rect Roi::calib_gp = { 0, 0, 1920, 1080 };
const cv::Rect Roi::autofocus = { 1920/4, 1080/4, 1920/2, 1080/2 };
