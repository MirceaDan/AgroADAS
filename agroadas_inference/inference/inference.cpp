#include "inference.h"

namespace {

torch::Tensor prepareInputTensor(const cv::Mat& frame, const ModelInfo& info)
{
    const int inputWidth = info.input_width > 0 ? info.input_width : frame.cols;
    const int inputHeight = info.input_height > 0 ? info.input_height : frame.rows;

    cv::Mat resized;
    cv::resize(frame, resized, cv::Size(inputWidth, inputHeight));

    cv::Mat rgb;
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);

    cv::Mat imgF32;
    rgb.convertTo(imgF32, CV_32F, 1.0 / 255.0);

    torch::Tensor inputTensor = torch::from_blob(
        imgF32.data,
        {1, imgF32.rows, imgF32.cols, 3},
        torch::kFloat32
    ).clone();

    inputTensor = inputTensor.permute({0, 3, 1, 2});

    if (info.normalization_enabled && info.mean.size() >= 3 && info.std.size() >= 3)
    {
        for (int c = 0; c < 3; ++c)
        {
            inputTensor[0][c] = inputTensor[0][c].sub(info.mean[c]).div(info.std[c]);
        }
    }

    return inputTensor;
}

cv::Mat decodeSegmentationMask(const torch::Tensor& segTensor)
{
    if (!segTensor.defined())
        throw std::runtime_error("Segmentation tensor is undefined");

    torch::Tensor seg = segTensor.to(torch::kCPU);
    if (seg.dim() == 4 && seg.size(0) == 1)
        seg = seg.squeeze(0);

    torch::Tensor labels;
    if (seg.dim() == 3)
    {
        if (seg.size(0) > 1)
            labels = seg.argmax(0);
        else
            labels = (torch::sigmoid(seg.squeeze(0)) > 0.5);
    }
    else if (seg.dim() == 2)
    {
        labels = (torch::sigmoid(seg) > 0.5);
    }
    else
    {
        throw std::runtime_error("Unexpected segmentation tensor shape");
    }

    labels = labels.to(torch::kUInt8).contiguous();

    const int height = static_cast<int>(labels.size(0));
    const int width = static_cast<int>(labels.size(1));

    cv::Mat mask(height, width, CV_8UC1, labels.data_ptr<uint8_t>());
    return mask.clone();
}

std::vector<cv::Point2f> decodeWaypoints(
    const torch::Tensor& waypointTensor,
    int modelInputWidth,
    int modelInputHeight,
    const cv::Size& targetSize)
{
    std::vector<cv::Point2f> points;

    if (!waypointTensor.defined())
        return points;

    torch::Tensor flat = waypointTensor.to(torch::kCPU).to(torch::kFloat32).contiguous().flatten();
    if (flat.numel() < 2)
        return points;

    const int numCoords = static_cast<int>(flat.numel());
    const int numPoints = numCoords / 2;
    const float* data = flat.data_ptr<float>();

    const float sx = modelInputWidth > 0 ? static_cast<float>(targetSize.width) / static_cast<float>(modelInputWidth) : 1.0f;
    const float sy = modelInputHeight > 0 ? static_cast<float>(targetSize.height) / static_cast<float>(modelInputHeight) : 1.0f;

    for (int i = 0; i < numPoints; ++i)
    {
        float x = data[2 * i + 0];
        float y = data[2 * i + 1];

        if (modelInputWidth > 0)
            x = std::clamp(x, 0.0f, static_cast<float>(modelInputWidth - 1));
        if (modelInputHeight > 0)
            y = std::clamp(y, 0.0f, static_cast<float>(modelInputHeight - 1));

        points.emplace_back(x * sx, y * sy);
    }

    return points;
}

} // namespace

bool InferenceEngine::loadModel(const std::string &modelPath)
{
    try {
        model = torch::jit::load(modelPath, torch::kCPU);
        model.eval();
        return true;
    } catch (const c10::Error& e) {
        std::cerr << "Failed to load model from " << modelPath << ": " << e.what() << "\n";
        return false;
    } catch (const std::exception& e) {
        std::cerr << "Failed to load model from " << modelPath << ": " << e.what() << "\n";
        return false;
    }
}

InferenceResult InferenceEngine::run(const cv::Mat& frame)
{
    if (frame.empty())
        throw std::runtime_error("Empty frame");

    const torch::Tensor inputTensor = prepareInputTensor(frame, modelInfo);

    std::vector<torch::jit::IValue> inputs;
    inputs.push_back(inputTensor);

    torch::IValue rawOutput = model.forward(inputs);

    torch::Tensor segTensor;
    torch::Tensor waypointTensor;

    if (rawOutput.isTuple())
    {
        const auto& elems = rawOutput.toTuple()->elements();
        if (elems.size() < 2)
            throw std::runtime_error("Model tuple output must contain [segmentation, waypoints]");

        segTensor = elems[0].toTensor();
        waypointTensor = elems[1].toTensor();
    }
    else if (rawOutput.isTensor())
    {
        // Backward compatibility for segmentation-only TorchScript exports.
        segTensor = rawOutput.toTensor();
    }
    else
    {
        throw std::runtime_error("Unsupported model output type");
    }

    InferenceResult result;
    result.segmentationMask = decodeSegmentationMask(segTensor);
    result.waypoints = decodeWaypoints(
        waypointTensor,
        modelInfo.input_width,
        modelInfo.input_height,
        frame.size()
    );

    return result;
}

void InferenceEngine::loadModelInfo(const std::string &path) 
{
    std::ifstream file(path);
    if (!file.is_open())
        throw std::runtime_error("Cannot open model_info.json");

    Json::Value root;
    file >> root;

    ModelInfo info;

    info.model_name = root["model_name"].asString();
    info.format     = root["format"].asString();
    info.quantized  = root["quantized"].asBool();

    const auto &input = root["input"];
    info.input_width    = input["width"].asInt();
    info.input_height   = input["height"].asInt();
    info.input_channels = input["channels"].asInt();
    info.input_layout   = input["layout"].asString();
    info.input_dtype    = input["dtype"].asString();

    const auto &norm = root["normalization"];
    info.normalization_enabled = norm["enabled"].asBool();

    info.mean.clear();
    info.std.clear();
    for (const auto &v : norm["mean"])
        info.mean.push_back(v.asFloat());
    for (const auto &v : norm["std"])
        info.std.push_back(v.asFloat());

    info.classes.clear();
    for (const auto &c : root["classes"])
        info.classes.push_back(c.asString());

    if (root.isMember("output"))
    {
        const auto& output = root["output"];
        info.output_type = output.get("type", "tuple(segmentation,waypoints)").asString();
        info.apply_softmax = output.get("apply_softmax", false).asBool();
    }
    else
    {
        info.output_type = "tuple(segmentation,waypoints)";
        info.apply_softmax = false;
    }

    modelInfo = info;
}
