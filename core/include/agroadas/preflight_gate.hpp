#pragma once

#include "agroadas/coverage_planner.hpp"
#include "agroadas/rssi_localizer.hpp"
#include "agroadas/types.hpp"

#include <string>
#include <vector>

namespace agroadas {

// Explicit preflight safety gate states (States A through E).
enum class PreflightState {
    ROBOT_DISCONNECTED = 0,          // State A: TCP / robot not connected
    ROBOT_POSITION_UNKNOWN = 1,      // State B: Connected, no usable RSSI / localization
    LOCALIZATION_UNCERTAIN = 2,      // State C: RSSI available, but noisy/stale/uncalibrated/low confidence
    ROBOT_OUTSIDE_WORK_ZONE = 3,     // State D: Distance to work area exceeds configurable threshold (default 10m)
    WORK_AREA_INVALID = 4,           // Polygon invalid or coverage planning failed
    TRANSIT_NOT_AVAILABLE = 5,       // Valid localization/coverage, but 2D pose or verified transit unavailable
    READY_FOR_USER_AUTHORIZATION = 6 // State E: All checks pass; still requires explicit user start
};

inline const char* to_string(PreflightState s) {
    switch (s) {
        case PreflightState::ROBOT_DISCONNECTED: return "ROBOT DISCONNECTED";
        case PreflightState::ROBOT_POSITION_UNKNOWN: return "ROBOT POSITION UNKNOWN";
        case PreflightState::LOCALIZATION_UNCERTAIN: return "LOCALIZATION UNCERTAIN";
        case PreflightState::ROBOT_OUTSIDE_WORK_ZONE: return "ROBOT OUTSIDE WORK ZONE";
        case PreflightState::WORK_AREA_INVALID: return "WORK AREA INVALID";
        case PreflightState::TRANSIT_NOT_AVAILABLE: return "TRANSIT PATH NOT AVAILABLE";
        case PreflightState::READY_FOR_USER_AUTHORIZATION: return "READY FOR USER AUTHORIZATION";
    }
    return "UNKNOWN";
}

struct PreflightConfig {
    double max_approach_distance_m{10.0}; // Configurable 10-metre initial approach threshold
    double min_localization_confidence{0.40};
    bool require_2d_pose_for_autonomous_work{true};
    bool require_verified_obstacle_map_for_transit{true};
};

struct PhoneWorkAreaContext {
    // Optional context relating the phone's GPS to the target work area.
    // Used when only phone-to-robot scalar RSSI distance is available so the gate
    // never blindly equates phone-to-robot distance with robot-to-work-area distance.
    bool phone_gps_available{false};
    double phone_to_work_area_min_m{0.0};
    double phone_to_work_area_max_m{0.0};
    double phone_gps_uncertainty_m{0.0};
};

struct PreflightInput {
    bool robot_connected{false};
    bool stop_latched{false};
    bool fault_active{false};
    LocalizationResult localization{};
    Polygon2D work_area{};
    CoverageTaskConfig coverage_config{};
    PhoneWorkAreaContext phone_context{};
    std::vector<Obstacle2D> known_obstacles;
    bool obstacle_map_verified{false};
};

struct PreflightReport {
    PreflightState state{PreflightState::ROBOT_DISCONNECTED};
    bool authorized_to_start{false};
    bool work_area_valid{false};
    bool coverage_plan_valid{false};
    bool transit_plan_valid{false};
    bool has_distance_to_work_area{false};
    double estimated_distance_to_work_area_m{0.0};
    double distance_uncertainty_m{0.0};
    std::string status_banner;
    std::string detail;
    CoveragePlan coverage_plan{};
    TransitPlan transit_plan{};
};

class PreflightGate {
public:
    explicit PreflightGate(PreflightConfig config = {});

    const PreflightConfig& config() const { return config_; }
    void setConfig(const PreflightConfig& cfg) { config_ = cfg; }

    PreflightReport evaluate(const PreflightInput& input) const;

private:
    static double distancePointToPolygon(const Point2D& p, const Polygon2D& poly);

    PreflightConfig config_;
    CoveragePlanner planner_;
};

} // namespace agroadas
