/*agroadas_inference/
├── CMakeLists.txt
├── camera/
│   └── camera.h
│   └── camera.cpp
├── inference/
│   ├── inference.h
│   ├── inference.cpp
├── model/
│   └── agroadas.pth
│   └── model_info.json
├── src/
│   └── main.cpp
└── third_party/
    └── libtorch/*/

#include "../inference/inference.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <opencv2/opencv.hpp>
#include <sstream>
#include <thread>
#include <utility>
#include <vector>

#if not TEST_MODE

#include "camera.h"

cv::Mat latestFrame;
std::mutex frameMutex;

void getLatestFrame(RaspiCamera& cam)
{
    cv::Mat tmp;
    while(true)
    {
        if (cam.getFrame(tmp)) 
        {
            std::lock_guard<std::mutex> lock(frameMutex);
            latestFrame = tmp.clone();
        }
    }
}

cv::Mat colorizeSegmentationMask(const cv::Mat& mask)
{
    cv::Mat colored(mask.size(), CV_8UC3, cv::Scalar(0, 0, 0));
    colored.setTo(cv::Scalar(25, 25, 25), mask == 0);
    colored.setTo(cv::Scalar(0, 180, 0), mask == 1);
    return colored;
}

void overlaySegmentation(cv::Mat& image, const cv::Mat& mask)
{
    if (mask.empty())
        return;

    cv::Mat resizedMask;
    if (mask.size() != image.size())
        cv::resize(mask, resizedMask, image.size(), 0, 0, cv::INTER_NEAREST);
    else
        resizedMask = mask;

    cv::Mat colored = colorizeSegmentationMask(resizedMask);
    cv::addWeighted(image, 0.70, colored, 0.30, 0.0, image);
}

void drawWaypoints(cv::Mat& image, const std::vector<cv::Point2f>& waypoints)
{
    for (size_t i = 0; i < waypoints.size(); ++i)
    {
        const cv::Point center(
            static_cast<int>(std::round(waypoints[i].x)),
            static_cast<int>(std::round(waypoints[i].y))
        );

        cv::circle(image, center, 6, cv::Scalar(0, 0, 255), -1, cv::LINE_AA);
        cv::putText(
            image,
            std::to_string(i),
            center + cv::Point(8, -8),
            cv::FONT_HERSHEY_SIMPLEX,
            0.5,
            cv::Scalar(255, 255, 255),
            1,
            cv::LINE_AA
        );

        if (i > 0)
        {
            const cv::Point previous(
                static_cast<int>(std::round(waypoints[i - 1].x)),
                static_cast<int>(std::round(waypoints[i - 1].y))
            );
            cv::line(image, previous, center, cv::Scalar(255, 0, 0), 2, cv::LINE_AA);
        }
    }
}

std::filesystem::path getOutputImagePath()
{
    std::filesystem::path basePath = "output";
    std::filesystem::create_directories(basePath);
    return basePath / "latest_inference.jpg";
}

void saveLatestFrame(const cv::Mat& frame)
{
    static const std::filesystem::path outputPath = getOutputImagePath();

    const bool ok = cv::imwrite(outputPath.string(), frame);
    if (!ok)
        std::cerr << "Failed saving image: " << outputPath << std::endl;
}

bool loadFirstAvailableModel(InferenceEngine& engine)
{
    std::vector<std::string> candidates;
    if (engine.modelInfo.quantized)
    {
        candidates = {
            "model/agroadas_q.ts",
            "model/agroadas_q.pth",
            "model/cgtat_q.pth"
        };
    }
    else
    {
        candidates = {
            "model/agroadas.ts",
            "model/agroadas.pth",
            "model/cgtat.pth"
        };
    }

    for (const auto& path : candidates)
    {
        if (std::filesystem::exists(path) && engine.loadModel(path))
        {
            std::cout << "Loaded model: " << path << "\n";
            return true;
        }
    }

    return false;
}

bool isDaylight(const cv::Mat& frame)
{
    std::vector<uchar> pixels;
    pixels.assign(frame.datastart, frame.dataend);

    // Median
    size_t mid = pixels.size() / 2;
    std::nth_element(pixels.begin(), pixels.begin() + mid, pixels.end());
    double median = pixels[mid];

    return median > 20.0;
}

int main() {
    using clock = std::chrono::high_resolution_clock;

    RaspiCamera cam;
    InferenceEngine engine;

    engine.loadModelInfo("model/model_info.json");
    if(engine.modelInfo.quantized)
    {
        torch::globalContext().setQEngine(at::QEngine::QNNPACK);

        torch::jit::setGraphExecutorOptimize(false);
    }

    if (!loadFirstAvailableModel(engine))
    {
        std::cerr << "No compatible TorchScript model found in model/.\n";
        return -1;
    }

    if (!cam.start()) {
        std::cerr << "Failed to start camera\n";
        return -1;
    }

    std::thread camThread(getLatestFrame, std::ref(cam));

    while (true) 
    {
        cv::Mat frame;
        {
            std::lock_guard<std::mutex> lock(frameMutex);

            if(latestFrame.empty())
                continue;

            frame = latestFrame.clone();
        }

        if(frame.empty() || !isDaylight(frame))
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }

        auto start = clock::now();
        InferenceResult inference = engine.run(frame);
        auto end = clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

        cv::Mat visualization = frame.clone();
        overlaySegmentation(visualization, inference.segmentationMask);
        drawWaypoints(visualization, inference.waypoints);
        saveLatestFrame(visualization);

        std::cout
            << "Inference time: " << duration.count() << " ms"
            << " | mask: " << inference.segmentationMask.cols << "x" << inference.segmentationMask.rows
            << " | waypoints: " << inference.waypoints.size()
            << "\n";
    }

    cam.stop();
    camThread.join();
    return 0;
}
#else

#include "../test/test.hpp"
int main()
{
    std::string data_path = "test/test_data/";
    Test test;
    test.runStressTest(data_path);
}

#endif