#include "test.hpp"
#include "../inference/inference.h"
#include <cassert>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <opencv2/opencv.hpp>

namespace fs = std::filesystem;

void Test::runStressTest(std::string& testDataPath)
{
    using clock = std::chrono::high_resolution_clock;

    int validOutputs = 0;
    int processed = 0;
    double totalMs = 0.0;
    InferenceEngine engine;
    engine.loadModelInfo("model/model_info.json");
    if(engine.modelInfo.quantized)
    {
        torch::globalContext().setQEngine(at::QEngine::QNNPACK);

        torch::jit::setGraphExecutorOptimize(false);

        engine.loadModel("model/agroadas_q.pth");
    }
    else
    {
        engine.loadModel("model/agroadas.pth");
    }

    for (const auto& entry : fs::directory_iterator(testDataPath)) {
        if (!entry.is_regular_file())
            continue;

        std::string filename = entry.path().filename().string();
        cv::Mat img = cv::imread(entry.path().string());
        if (img.empty()) {
            std::cerr << "Failed to load " << entry.path() << "\n";
            continue;
        }  
        
        auto t0 = clock::now();
        InferenceResult inference = engine.run(img);
        auto t1 = clock::now();

        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        totalMs += ms;
        processed++;

        if (!inference.segmentationMask.empty())
            validOutputs++;

        std::cout << "[TEST] " << entry.path().filename()
                  << " -> " << ms << " ms"
                  << " mask: " << inference.segmentationMask.cols << "x" << inference.segmentationMask.rows
                  << " waypoints: " << inference.waypoints.size() << "\n";
    }

    std::cout << "\n===== STRESS TEST RESULT =====\n";
    std::cout << "Valid outputs: " << validOutputs << "\n";
    std::cout << "Avg inference: " << (processed > 0 ? totalMs / processed : 0.0) << " ms\n";
    std::cout << "================================\n";

    assert(validOutputs > 0);
}
