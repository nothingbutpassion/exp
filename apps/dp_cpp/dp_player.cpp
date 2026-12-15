#include <opencv2/videoio.hpp>
#include "video_render.h"
#include "calib_parameters.h"
#include "log.h"

using namespace std;
using namespace cv;

int main(int argc, char* argv[]) {
    if (argc < 3) {
        LOGE("Usage %s <param-path> <video_path> [left-demura-lut-path] [right-demura-lut-path] [fps]", argv[0]);
        return -1;
    }

    const char* param_path = argv[1];
    const char* video_path = argv[2];
    const char* left_lut = argc > 3 ? argv[3] : nullptr;
    const char* right_lut = argc > 4 ? argv[4] : nullptr;
    int fps = argc > 5 ? stoi(argv[5]) : 30;
    if (fps < 1)
        fps = 1;
    const double inv_fps = 1.0/fps;

    CalibParameters params;
    if (!params.load(param_path)) {
        LOGE("load calib params from %s failed", param_path);
        return -1;
    }

    VideoRender render;
    render.init();
    render.setParameters(params);
    if (left_lut && right_lut) {
        if (!render.setTexture3D(0, left_lut)) {
            LOGE("load left demura LUT from %s failed", left_lut);
            return -1;
        }
        if (!render.setTexture3D(1, right_lut)) {
            LOGE("load right demura LUT from %s failed", right_lut);
            return -1;
        }
    }

    VideoCapture cap(video_path); 
    Mat frame;
    int64 n_frames = 0;
    double duration = 0;
    while (cap.isOpened()) {
        auto start = getTickCount();
        if (!cap.read(frame)) {
            LOGE("read frame failed");
            break;
        }
        render.setFrame(frame);
        render.drawFrame();
        auto seconds = double(getTickCount() - start)/getTickFrequency();
        if (inv_fps > seconds)
            render.pollEvents(inv_fps - seconds);
        duration += seconds;
        n_frames += 1;
        if (duration > 1) {
            LOGD("fps: %.2f", double(n_frames)/duration);
            duration = 0;
            n_frames = 0;
        }
    }
}