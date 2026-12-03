#pragma once

#include "agroadas/types.hpp"

#include <string>
#include <vector>

namespace agroadas {

// Neural-network-independent typed perception interfaces.
// Models (PyTorch, ONNX, Hailo, classical CV, or simulated) publish into these types.

struct BoundingBox2D {
    float x{0.0f};
    float y{0.0f};
    float width{0.0f};
    float height{0.0f};
};

struct TrackedPerson {
    int track_id{-1};
    BoundingBox2D bbox{};
    double estimated_distance_m{-1.0};
    double distance_uncertainty_m{1.0};
    double bearing_rad{0.0};
    double velocity_mps{0.0};
    double confidence{0.0};
    bool is_stationary{false};
    TimestampMs last_seen_ms{0};
};

enum class HandGestureType {
    NONE = 0,
    FOLLOW_ACTIVATE = 1,
    OPEN_PALM_STOP = 2
};

struct HandGestureEvent {
    HandGestureType gesture{HandGestureType::NONE};
    int associated_track_id{-1};
    double confidence{0.0};
    TimestampMs timestamp_ms{0};
};

enum class VoiceCommandType {
    NONE = 0,
    STOP = 1
};

struct VoiceCommandEvent {
    VoiceCommandType command{VoiceCommandType::NONE};
    double confidence{0.0};
    TimestampMs timestamp_ms{0};
};

enum class TerrainClass : uint8_t {
    BACKGROUND = 0,
    UNPLOWED = 1,
    PLOWED = 2,
    LAWN_UNCUT = 3,
    LAWN_CUT = 4,
    SNOW_COVERED = 5,
    SNOW_CLEARED = 6,
    OBSTACLE = 7
};

struct SemanticTerrainSummary {
    double unplowed_ratio{0.0};
    double plowed_ratio{0.0};
    double lawn_uncut_ratio{0.0};
    double snow_covered_ratio{0.0};
    double obstacle_ratio{0.0};
    std::vector<Point2D> boundary_waypoints_img; // From existing AgroADAS SBCWL head
    bool valid{false};
    TimestampMs timestamp_ms{0};
};

struct DepthSummary {
    double min_forward_distance_m{-1.0};
    double mean_uncertainty_m{1.0};
    ScaleMode scale_mode{ScaleMode::RELATIVE};
    bool valid{false};
    TimestampMs timestamp_ms{0};
};

struct PerceptionBundle {
    TimestampMs timestamp_ms{0};
    bool valid{false};
    std::vector<TrackedPerson> persons;
    std::vector<HandGestureEvent> gestures;
    std::vector<VoiceCommandEvent> voice_commands;
    std::vector<Obstacle2D> obstacles;
    SemanticTerrainSummary terrain{};
    DepthSummary depth{};
};

// Abstract perception provider interface so models can be swapped independently.
class IPerceptionProvider {
public:
    virtual ~IPerceptionProvider() = default;
    virtual bool fetchLatest(PerceptionBundle& out_bundle) = 0;
    virtual std::string backendName() const = 0;
};

} // namespace agroadas
