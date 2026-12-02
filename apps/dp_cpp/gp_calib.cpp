#include <opencv2/videoio.hpp>
#include <opencv2/objdetect.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/highgui.hpp>

#include "config.h"
#include "calib_parameters.h"
#include "display_helper.h"
#include "dual_projection.h"
#include "log.h"

#ifdef USE_CIRCLE_CALIBRATOR
#include "circle_calibrator.h"
using Calibrator = CircleCalibrator;
#else
#include "chessboard_calibrator.h"
using Calibrator = ChessboardCalibrator;
#endif

using namespace cv;
using namespace std;

namespace {

Mat demoImage(int w, int h) {
    Mat img = Mat::zeros(h, w, CV_8UC3);
    int d = 4;
    img(Rect(0,   0,   w,   d)).setTo(Scalar(0, 0, 255));
    img(Rect(0,   h-d, w,   d)).setTo(Scalar(0, 0, 255));
    img(Rect(0,   0,   d,   h)).setTo(Scalar(0, 255, 0));
    img(Rect(w-d, 0,   d,   h)).setTo(Scalar(0, 255, 0));
    for (int i=1; i < 4; i++) {
        img(Rect(0, i*h/4-d/2, w, d)).setTo(Scalar(0, 255, 255));
        img(Rect(i*w/4-d/2, 0, d, h)).setTo(Scalar(0, 255, 255));
    }
    int r1 = min(w/2, h/2) - d;
    int r2 = min(w/4, h/4) - d;
    circle(img, Point(w/2, h/2), r1, Scalar(255, 255, 0), d, LINE_AA);
    circle(img, Point(w/2, h/2), r2, Scalar(255, 255, 0), d, LINE_AA);
    return img;
}

Mat loadImage(const char* path, int w, int h) {
    Mat img = imread(path);
    if (img.data && (img.cols != w || img.rows != h)) {
        resize(img, img, Size(w, h));
    }
    return img;
}

Mat smoothStepMask(int width, int height, int edge0, int edge1) {
    Mat x(1, width, CV_32FC3);
    for (int c = 0; c < width; c++)
        x.at<Point3f>(0, c) = Point3f(float(c), float(c), float(c));

    // t = clamp((x - edge0) / (edge1 - edge0), 0, 1)
    Mat t = (x - edge0) * (1.0f / (edge1 - edge0));
    cv::max(t, 0.0f, t);
    cv::min(t, 1.0f, t);

    // smoothstep: t*t*(3 - 2t)
    Mat row = t.mul(t).mul(3.0f - 2.0f*t);

    // tile 1 x width to height x width
    Mat mask;
    repeat(row, height, 1, mask);
    return mask;
}

void splitBuffers(const Mat& src, int buf_w, int prj_w, int prj_h,  Mat& left, Mat& right) {
    Mat buffer = src;
    if (buffer.cols != buf_w || buffer.rows != Projector::height)
        resize(buffer, buffer, Size(buf_w, Projector::height));
    Mat img1, img2;
    buffer(Rect(0, 0, prj_w, prj_h)).copyTo(img1);
    buffer(Rect(buf_w-prj_w, 0, prj_w, prj_h)).copyTo(img2);
    int overlap_w = prj_w*2 - buf_w;
    Mat mask1 = smoothStepMask(prj_w, prj_h, prj_w, prj_w-overlap_w);
    Mat mask2 = smoothStepMask(prj_w, prj_h, 0, overlap_w);
    img1.convertTo(img1, CV_32F);
    img2.convertTo(img2, CV_32F);
    multiply(img1, mask1, left);
    multiply(img2, mask2, right);
    left.convertTo(left, CV_8U);
    right.convertTo(right, CV_8U);
}


bool initCamera(VideoCapture& capture, int cameraIndex=1) {
    if (!capture.open(cameraIndex)) {
        LOGE("can't open camera %d", cameraIndex);
        return false;
    }
    if (Camera::width >= 1920 || Camera::height >= 1080)
        capture.set(CAP_PROP_FOURCC, VideoWriter::fourcc('M', 'J', 'P', 'G'));
    capture.set(CAP_PROP_FRAME_WIDTH, Camera::width);
    capture.set(CAP_PROP_FRAME_HEIGHT, Camera::height);
    int w = (int) capture.get(CAP_PROP_FRAME_WIDTH);
    int h = (int) capture.get(CAP_PROP_FRAME_HEIGHT);
    if (w != Camera::width || h != Camera::height) {
        LOGE("camera frame size: %d x %d, expected: %d x %d", w, h, Camera::width, Camera::height); 
        return false;
    }
    LOGI("camera frame size: %d x %d", w, h); 
    return true;
}

Mat grabCameraFrame(VideoCapture& capture) {
    Mat cap;
    for (int i=0; i < 5; i++)
        capture.read(cap);
    return cap;
}

bool showCameaView(VideoCapture& capture, const Rect& roi) {
    bool calib = false;
    Mat img;
    while (capture.read(img)) {
        rectangle(img, roi, Scalar(0, 255, 0), 2, LINE_AA);
        if (Camera::width >= 1920 || Camera::height >= 1080)
            resize(img, img, Size(), 0.5, 0.5);
        putText(img, "Press Esc to exit application", Point(10, 30), FONT_HERSHEY_SIMPLEX, 1.0, Scalar(0, 255, 0), 2);
        putText(img, "Press Enter to start calibration", Point(10, 60), FONT_HERSHEY_SIMPLEX, 1.0, Scalar(0, 255, 0), 2);
        imshow("Dual-projector calibrator", img);
        auto key = waitKey(30);
        if (key == 27)      // ESC 
            break;
        if (key == 13) {    // Enter
            calib = true;
            break;
        }
    }
    destroyAllWindows();
    return calib;
}

bool computeHomographyC2S(const Mat& image, const Rect& roi, Mat& H_c2g) {
    // FIXME: Use real pattern/cell size and offset
    const Size patternSize(5, 3);
    const Size2f cellSize(10, 10);
    const Point2f offset(0, 0);
    const int N = patternSize.width * patternSize.height;

    // Compute groud points
    vector<Point2f> dst;
    dst.reserve(N);
    for (int i=0; i < patternSize.height; i++) {
        for (int j=0; j < patternSize.width; j++) {
            float x = offset.x + i*cellSize.width;
            float y = offset.y + j*cellSize.height;
            dst.push_back(Point2f(x, y));
        }
    }
    
    Mat gray;
    if (image.channels() > 1)
        cvtColor(image(roi), gray, COLOR_BGR2GRAY);
    else
        image(roi).copyTo(gray);
    // medianBlur(gray, gray, 3);
    // GaussianBlur(gray, gray, Size(5, 5), 1.0);
    // NOTES:
    // CALIB_CB_NORMALIZE_IMAGE - Use adaptive thresholding to convert image to black/white
    // CALIB_CB_EXHAUSTIVE      - Run an exhaustive search to improve detection rate.
    // CALIB_CB_ACCURACY        - Up sample input image to improve sub-pixel accuracy due to aliasing effects
    // int flags = CALIB_CB_NORMALIZE_IMAGE | CALIB_CB_EXHAUSTIVE | CALIB_CB_ACCURACY;
    vector<Point2f> src;
    bool found = findChessboardCornersSB(gray, patternSize, src);
    if (!found || src.size() != N) {
        LOGE("findChessboardCornersSB failed");
        return false;
    }
    TermCriteria criteria(TermCriteria::MAX_ITER|TermCriteria::EPS, 30, 0.001);
    cornerSubPix(gray, src, Size(11, 11), Size(-1, -1), criteria);
    for (auto& p: src)
        p += Point2f(float(roi.x), float(roi.y));

    // NOTES: Make sure the corners are ordered from top-left to bottom-righ
    auto w = patternSize.width;
    auto h = patternSize.height;
    auto s = src[0];
    auto e = src[w*h-1];
    if (s.y > e.y || s.x > e.x) {
        int row_start = s.y > e.y ? h-1 : 0;
        int row_end   = s.y > e.y ? -1  : h;
        int row_step  = s.y > e.y ? -1  : 1;
        int col_start = s.x > e.x ? w-1 : 0;
        int col_end   = s.x > e.x ? -1  : w;
        int col_step  = s.x > e.x ? -1  : 1;
        vector<Point2f> ordered;
        for (int r=row_start; r != row_end; r += row_step) {
            for (int c=col_start; c != col_end; c += col_step) {
                ordered.push_back(src[r*w+c]);
            }
        }
        src.swap(ordered);
    }

    Mat H = findHomography(src, dst);
    if (H.empty()) {
        LOGE("findHomography failed");
        return false;
    }
    H.copyTo(H_c2g);
    return true;
};

} // namespace


int main(int argc, char* argv[]) {
    if (argc < 2) {
        LOGE("Usage: %s <param_path> [image_path]", argv[0]);
        return -1;
    }
    const char* param_path = argv[1];
    const char* image_path = argc > 2 ? argv[2]: nullptr;

    VideoCapture capture;
    if (!initCamera(capture))
        return -1;
    if (!showCameaView(capture, Roi::calib_gp))
        return -1;
    
    // Blank the projectors
    DisplayHelper displayer;
    displayer.init();
    Mat blackImage = Mat::zeros(Projector::height, Projector::width, CV_8UC3);
    displayer.setImages(blackImage, blackImage);
    displayer.showImages(3);

    // Grab latest frame from camera
    Mat cap = grabCameraFrame(capture);

    // Compute homography from camera to screen
    Mat H_c2s;
    if (!computeHomographyC2S(cap, Roi::calib_gp, H_c2s))
        return -1; 

    Calibrator calibrator;
    calibrator.setHomographyC2S(H_c2s);

    Mat pattern = calibrator.getPatternImage();
    displayer.setImages(pattern, blackImage);
    displayer.showImages(5);
    Mat cap1 = grabCameraFrame(capture);

    displayer.setImages(blackImage, pattern);
    displayer.showImages(3);
    Mat cap2 = grabCameraFrame(capture);

    CalibParameters params;
    if (!calibrator.calibrate(cap1, cap2, Roi::calib_gp, params)) {
        LOGE("calibration failed");
        return -1;
    }
    // Modify calib type
    params.type = 2;
    LOGI("calibration ok");
    if (!params.save(param_path)) {
        LOGE("save calib params to %s failed", param_path);
        return -1;
    }
    if (!params.load(param_path)) {
        LOGE("load calib params from %s failed", param_path);
        return -1;
    }
    int buf_w = 2*Projector::width - params.overlap;
    Mat image;
    if (image_path)
        image = loadImage(image_path, buf_w, Projector::height);
    else
        image = demoImage(buf_w, Projector::height);
    Mat buf1, buf2;
    splitBuffers(image, buf_w, Projector::width, Projector::height, buf1, buf2);
    Mat left, right;
    warpPerspective(buf1, left,  params.h_p2b[0], buf1.size(), WARP_INVERSE_MAP);
    warpPerspective(buf2, right, params.h_p2b[1], buf2.size(), WARP_INVERSE_MAP);
    displayer.setImages(left, right);
    displayer.showImages(3);
    displayer.release();
    capture.release();
    return 0;
}


