#include <thread>
#include <fstream>
#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include "video_render.h"
#include "config.h"
#include "calib_parameters.h"
#include "log.h"

using namespace std;
using namespace cv;

namespace {

const char* kVertexShaderSrc =
R"(#version 330 core
    layout (location = 0) in vec3 aPos;
    void main() {
        gl_Position = vec4(aPos, 1.0);
    };
)";

const char* kFragmentShaderSrc =
R"(#version 330 core
    out vec4 FragColor;
    uniform sampler2D uTexture;
    uniform sampler3D uTexture3D;
    uniform bool uLeft;
    uniform float uOverlap;
    uniform vec2 uDisplaySize;
    uniform vec2 uVideoOffset;
    uniform vec2 uVideoSize;
    uniform mat3 uH;

    vec4 demura(vec4 color) {
        vec2 uv = vec2(gl_FragCoord.x/uDisplaySize.x, gl_FragCoord.y/uDisplaySize.y);
        float r = texture(uTexture3D, vec3(uv, color.r)).r;
        float g = texture(uTexture3D, vec3(uv, color.g)).g;
        float b = texture(uTexture3D, vec3(uv, color.b)).b;
        return vec4(r, g, b, color.a);
    }

    void main() {
        vec4 fragColor;
        vec3 xyw1 = vec3(gl_FragCoord.x, uDisplaySize.y - gl_FragCoord.y, 1.0);
        vec3 xyw2 = uH * xyw1;
        vec2 xy2 = vec2(xyw2.x/xyw2.z, xyw2.y/xyw2.z);
        if (0 < xy2.x && xy2.x < uDisplaySize.x && 0 < xy2.y && xy2.y < uDisplaySize.y) {
            float s = uLeft ? uDisplaySize.x : 0.0;
            float e = uLeft ? uDisplaySize.x - uOverlap : uOverlap;
            float t = clamp((xy2.x - s)/(e - s), 0.0, 1.0);
            float alpha = t*t*(3.0 - 2.0*t);
            vec2 xy3 = uLeft ? xy2 : vec2(xy2.x + uDisplaySize.x - uOverlap, xy2.y);
            vec2 uv = vec2((xy3.x - uVideoOffset.x)/uVideoSize.x, (xy3.y - uVideoOffset.y)/uVideoSize.y);
            fragColor = alpha*texture(uTexture, uv).bgra;
        } else {
            fragColor = vec4(0.0, 0.0, 0.0, 1.0);
        }
        FragColor = demura(fragColor);
    };
)";

void checkGLError() {
    GLenum code;
    while ((code = glGetError()) != GL_NO_ERROR) {
        LOGE("OpenGL error: 0x%x", code);
    }
}

void dumpMonitors() {
    int count = 0;
    GLFWmonitor** monitors = glfwGetMonitors(&count);
    for (int i=0; i < count; i++) {
        const char* name = glfwGetMonitorName(monitors[i]);
        LOGI("monitor %d: name=%s", i, name);

        int xpos = -1, ypos = -1;
        glfwGetMonitorPos(monitors[i], &xpos, &ypos);
        LOGI("monitor %d: xpos=%d, ypos=%d", i, xpos, ypos);

        int width = 0, height = 0;
        glfwGetMonitorPhysicalSize(monitors[i], &width, &height);
        LOGI("monitor %d: physical_size=%dmm x %dmm", i, width, height);

        float xscale = 0, yscale = 0;
        glfwGetMonitorContentScale(monitors[i], &xscale, &yscale);
        LOGI("monitor %d: xscale=%.2f, yscale=%.2f", i, xscale, yscale);

        int x = -1, y = -1, w = 0, h = 0;
        glfwGetMonitorWorkarea(monitors[i], &x, &y, &w, &h);
        LOGI("monitor %d: work_area=(%d, %d, %d, %d)", i, x, y, w, h);

        const GLFWvidmode* mode = glfwGetVideoMode(monitors[i]);
        LOGI("monitor %d: resolution=%d x %d", i, mode->width, mode->height);
        LOGI("monitor %d: refresh=%dHz", i, mode->refreshRate);
    }
}


} // namespace


bool VideoRender::init() {
    if (GLFW_TRUE != glfwInit()) {
        LOGE("glfwInit failed");
        return false;
    }
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_DECORATED, GLFW_FALSE);
    glfwWindowHint(GLFW_AUTO_ICONIFY, GLFW_FALSE);
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);

    dumpMonitors();
    int count = 0;
    GLFWmonitor** monitors = glfwGetMonitors(&count);
    vector<int> slave_coords;
    vector<GLFWmonitor*> slave_monitors;
    for (int i=0; i < count; i++) {
        const GLFWvidmode* mode = glfwGetVideoMode(monitors[i]);
        int xpos = -1, ypos = -1;
        glfwGetMonitorPos(monitors[i], &xpos, &ypos);
        if (xpos == 0 && ypos == 0)     // exclude main display
            continue;
        slave_monitors.push_back(monitors[i]);
        slave_coords.push_back(xpos);
    }
    if (slave_monitors.size() == 0) {
        LOGE("no extral displayer found");
        return false;
    }
    auto index = (std::min_element(slave_coords.begin(), slave_coords.end()) - slave_coords.begin());
    if (index != 0)
        swap(slave_monitors[index], slave_monitors[0]);
    for (int i = 0; i < slave_monitors.size(); i++) {
        const GLFWvidmode* mode = glfwGetVideoMode(slave_monitors[i]);
        // first window's GL context can be shared
        GLFWwindow* share = windows_.empty() ? nullptr : windows_[0];
        GLFWwindow* win = glfwCreateWindow(
            mode->width, mode->height,      // full native resolution of this monitor
            "fullscreen",
            slave_monitors[i],              // monitor = fullscreen on that display
            share);
        if (!win) {
            LOGE("glfwCreateWindow failed: monitor=%d", i);
            continue;
        }

        // Disable the cursor
        // glfwSetInputMode(win, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
        // glfwSetInputMode(win, GLFW_CURSOR, GLFW_CURSOR_HIDDEN);
        windows_.push_back(win);
    }
    if (windows_.size() == 0) {
        LOGE("%llu GLFW window created", windows_.size());
        return false;
    }

    // Make the first window's context current to initialize GLAD
    glfwMakeContextCurrent(windows_[0]);
    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)) {
        LOGE("gladLoadGLLoader failed");
        return false;
    }
    if (!initGL())
        return false;

    // Set pixel unpack alignment to 1, as we will upload tightly packed textures (e.g. 3-channel RGB).
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);

    // Initialize a 3D LUT with a linear ramp for testing. The LUT is a 3D texture of size D x H x W, 
    // where each voxel contains a Vec3f (RGB) value. The values are set to a linear ramp based on the depth index.
    int D = 256, H = 4,  W = 4;
    int sz[3] = { D, H, W };
    cv::Mat lut(3, sz, CV_32FC3, cv::Scalar(0.0, 0.0, 0.0));
    for (int d = 0; d < D; d++)
    for (int y = 0; y < H; y++)
    for (int x = 0; x < W; x++) {
        Vec3f& p = lut.at<Vec3f>(d, y, x);
        p = Vec3f(float(d)/(D-1), float(d)/(D-1), float(d)/(D-1));
    }
    if (!setTexture3D(0, lut) || !setTexture3D(1, lut)) {
        LOGE("set initial 3d lut failed");
        return false;
    }
    LOGI("display helper is initialized");
    return true;
    
}

void VideoRender::release() {
    releaseGL();
    for (auto window : windows_)
        glfwDestroyWindow(window);
    windows_.clear();
    
    // No effect if GLFW is not initialized.
    glfwTerminate();

    overlap_ = 0;
    H_p2b_[0] = Mat();
    H_p2b_[1] = Mat();
    video_size_ = Size();
    LOGI("display helper is released");
}


void VideoRender::show() {
    for (auto win: windows_) {
        glfwShowWindow(win);
        glfwRestoreWindow(win);
    }
}


void VideoRender::hide() {
    for (auto win: windows_) {
        glfwHideWindow(win);
    }
}

bool VideoRender::initGL() {
    // Shared shader program
    if (!shader_.build(kVertexShaderSrc, kFragmentShaderSrc))
        return false;

    // Shared texture
    glGenTextures(1, &texture_);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, texture_);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);

    // Per-display 3D texture (one per projector); storage is uploaded later.
    glGenTextures(2, texture_3d_);
    for (int i = 0; i < 2; i++) {
        glActiveTexture(i == 0 ? GL_TEXTURE1: GL_TEXTURE2);
        glBindTexture(GL_TEXTURE_3D, texture_3d_[i]);
        glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    }
    glBindTexture(GL_TEXTURE_3D, 0);

    // Shared VBO
    // Perimeter order (TL, BL, BR, TR): consistent CCW winding for both
    // GL_TRIANGLE_STRIP and GL_TRIANGLE_FAN.
    float vertices[] = {
        -1.0f,  1.0f, 0.0f,
        -1.0f, -1.0f, 0.0f,
         1.0f, -1.0f, 0.0f,
         1.0f,  1.0f, 0.0f
    };
    glGenBuffers(1, &vbo_);
    glBindBuffer(GL_ARRAY_BUFFER, vbo_);
    glBufferData(GL_ARRAY_BUFFER, sizeof(vertices), vertices, GL_STATIC_DRAW);

    // VAOs is not shared for each window
    for (size_t i = 0; i < windows_.size(); ++i) {
        glfwMakeContextCurrent(windows_[i]);
        unsigned vao = 0;
        glGenVertexArrays(1, &vao);
        glBindVertexArray(vao);
        glBindBuffer(GL_ARRAY_BUFFER, vbo_);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3*sizeof(float), (void*)0);
        glEnableVertexAttribArray(0);
        glBindVertexArray(0);
        vaos_.push_back(vao);
    }
    checkGLError();
    return true;
}

void VideoRender::releaseGL() {
    if (texture_) {
        glDeleteTextures(1, &texture_);
        texture_ = 0;
    }
    glDeleteTextures(2, texture_3d_);
    texture_3d_[0] = texture_3d_[1] = 0;
    if (vbo_) {
        glDeleteBuffers(1, &vbo_);
        vbo_ = 0;
    }
    for (auto vao: vaos_)
        glDeleteVertexArrays(1, &vao);
    vaos_.clear();
    shader_.release();
}

void VideoRender::setParameters(const CalibParameters& params) {
    overlap_ = params.overlap;
    for (int i = 0; i < 2; i++) {
        if (params.h_p2b[i].empty())
            H_p2b_[i]= Mat::eye(3, 3, CV_32F);
        else
            params.h_p2b[i].convertTo(H_p2b_[i], CV_32F);
    }
}

void VideoRender::setFrame(const cv::Mat& image) {
    if (windows_.size() > 0) {
        glfwMakeContextCurrent(windows_[0]);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, texture_);
        GLenum format = (image.channels() == 4) ? GL_RGBA : (image.channels() == 3) ? GL_RGB : GL_ALPHA;
        glTexImage2D(GL_TEXTURE_2D, 0, format, image.cols, image.rows, 0, format, GL_UNSIGNED_BYTE, image.data);
        video_size_ = image.size();
        checkGLError();
    }
}

bool VideoRender::setTexture3D(int display, const cv::Mat& lut) {
    if (display < 0 || display > 1) {
        LOGE("setTexture3D: invalid display index: %d", display);
        return false;
    }
    if (windows_.empty()) {
        LOGE("setTexture3D: display helper is not initialized");
        return false;
    }
    if (lut.empty() || lut.dims != 3 || lut.type() != CV_32FC3) {
        LOGE("setTexture3D: lut must be a 3D CV_32FC3 Mat: dims=%d, type=%d", lut.dims, lut.type());
        return false;
    }
    if (!lut.isContinuous()) {
        LOGE("setTexture3D: lut must be continuous");
        return false;
    }

    glfwMakeContextCurrent(windows_[0]);
    glActiveTexture(display == 0 ? GL_TEXTURE1: GL_TEXTURE2);
    glBindTexture(GL_TEXTURE_3D, texture_3d_[display]);
    // OpenCV's fastest-varying dimension is size[2], matching GL's width.
    glTexImage3D(GL_TEXTURE_3D, 0, GL_RGB32F, lut.size[2], lut.size[1], lut.size[0],
                0, GL_RGB, GL_FLOAT, lut.data);
    checkGLError();
    return true;
}

bool VideoRender::setTexture3D(int display, const char* path) {
    if (display < 0 || display > 1) {
        LOGE("setTexture3D: invalid display index: %d", display);
        return false;
    }
    if (!path || !*path) {
        LOGE("setTexture3D: empty path");
        return false;
    }
    const size_t expected_bytes = size_t(Demura::lut_depth)*Demura::lut_height*Demura::lut_width*sizeof(float)*3;
    ifstream file(path, ios::binary | ios::ate);
    if (!file) {
        LOGE("setTexture3D: failed to open %s", path);
        return false;
    }
    streamoff bytes = file.tellg();
    if (bytes != streamoff(expected_bytes)) {
        LOGE("setTexture3D: %s is %lld bytes, expected %lld for a %dx%dx%d float3 LUT",
             path, (long long)bytes, (long long)expected_bytes, Demura::lut_depth, Demura::lut_height, Demura::lut_width);
        return false;
    }
    Mat lut;
    int sizes[3] = { Demura::lut_depth, Demura::lut_height, Demura::lut_width };
    lut.create(3, sizes, CV_32FC3);
    file.seekg(0, ios::beg);
    file.read(reinterpret_cast<char*>(lut.data), bytes);
    if (file.gcount() != bytes) {
        LOGE("setTexture3D: short read on %s: %lld of %lld bytes", path, (long long)file.gcount(), (long long)bytes);
        return false;
    }
    LOGI("setTexture3D: loaded %s as a %dx%dx%d LUT", path, Demura::lut_depth, Demura::lut_height, Demura::lut_width);
    return setTexture3D(display, lut);
}

void VideoRender::drawFrame() {
    for (int i = 0; i < windows_.size(); i++) {
        glfwMakeContextCurrent(windows_[i]);
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);

        shader_.use();
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, texture_);
        glActiveTexture(i == 0 ? GL_TEXTURE1 : GL_TEXTURE2);
        glBindTexture(GL_TEXTURE_3D, texture_3d_[i]);
        glUniform1i(shader_.location("uTexture"), 0);
        glUniform1i(shader_.location("uTexture3D"), i == 0 ? 1: 2);
        glUniform1i(shader_.location("uLeft"), i == 0 ? 1 : 0);
        glUniform1f(shader_.location("uOverlap"), float(overlap_));
        glUniform2f(shader_.location("uDisplaySize"), Projector::width, Projector::height);
        // compute video region
        float buf_w = float(2*Projector::width - overlap_);
        float sw = buf_w/video_size_.width;
        float sh = float(Projector::height)/video_size_.height;
        float s = min(sw, sh);
        float vw = s*video_size_.width;
        float vh = s*video_size_.height;
        float vx = 0.5f*(buf_w - vw);
        float vy = 0.5f*(Projector::height - vh);
        glUniform2f(shader_.location("uVideoSize"), vw, vh);
        glUniform2f(shader_.location("uVideoOffset"), vx, vy);
        // Set H matrix for GL shader, 
        Mat H = Mat::eye(3, 3, CV_32F);
        if (!H_p2b_[i].empty()) {
            // OpenGL expects column-major.
            transpose(H_p2b_[i], H);
        }
        glUniformMatrix3fv(shader_.location("uH"), 1, GL_FALSE, (const GLfloat*)H.data);
        glBindVertexArray(vaos_[i]);
        glDrawArrays(GL_TRIANGLE_FAN, 0, 4);  
    }
    glFinish();
    for (int i = 0; i < windows_.size(); i++) {
        glfwMakeContextCurrent(windows_[i]);
        glfwSwapBuffers(windows_[i]);
        this_thread::sleep_for(chrono::microseconds(16));
    }
}

void VideoRender::pollEvents(double timeout) {
    auto start = getTickCount();
    auto duration = double(getTickCount() - start)/getTickFrequency();
    while (duration < timeout) {
        if (timeout - duration > 0.001)
            this_thread::sleep_for(chrono::microseconds(1));
        for (auto window: windows_) {
            if (glfwWindowShouldClose(window) || glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS)
                break;
        }
        glfwPollEvents();
        duration = double(getTickCount() - start)/getTickFrequency();
    }
}



