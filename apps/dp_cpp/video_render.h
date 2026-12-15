#ifndef __VIDEO_RENDER__
#define __VIDEO_RENDER__

#include <vector>
#include <opencv2/core.hpp>
#include "gl_shader.h"

struct CalibParameters;
struct GLFWwindow;
class VideoRender {
public:
    ~VideoRender() { release(); }
    bool init();
    void release();
    void show();
    void hide();
    void setParameters(const CalibParameters& params);
    void setFrame(const cv::Mat& image);
    // Upload a per-display 3D texture (e.g. a color LUT).
    // lut is a continuous CV_32FC3 Mat with sizes {depth, height, width}.
    bool setTexture3D(int display, const cv::Mat& lut);
    // Same, loaded from a headerless raw file: depth slices of
    // Projector::width x Projector::height CV_32FC3 texels. The depth is
    // inferred from the file size.
    bool setTexture3D(int display, const char* path);
    void drawFrame();

private:
    bool initGL();
    void releaseGL();
public:
    void pollEvents(double timeout);
private:
    std::vector<GLFWwindow*> windows_;
    std::vector<unsigned> vaos_;
    unsigned vbo_ = 0;
    unsigned texture_ = 0;
    unsigned texture_3d_[2] = {0, 0};
    GLShader shader_;
    
    int overlap_ = 0;
    cv::Mat H_p2b_[2];
    cv::Size video_size_;
};



#endif // __VIDEO_RENDER__