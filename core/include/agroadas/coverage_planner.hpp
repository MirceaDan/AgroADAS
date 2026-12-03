#pragma once

#include "agroadas/types.hpp"

#include <vector>

namespace agroadas {

struct CoverageTaskConfig {
    TaskType task_type{TaskType::PLOWING};
    ToolType required_tool{ToolType::PLOW};
    double swath_width_m{0.60};
    double overlap_ratio{0.10};
    double boundary_margin_m{0.25};
    double work_speed_mps{0.55};
    double turn_speed_mps{0.30};
    double waypoint_spacing_m{0.75};
    double tool_intensity{0.85};
    double tool_height_m{0.05};
    double pass_heading_rad{0.0}; // Preferred pass orientation
    bool require_metric_scale{true};

    static CoverageTaskConfig PlowingDefault();
    static CoverageTaskConfig MowingDefault();
    static CoverageTaskConfig SnowRemovalDefault();
};

struct CoveragePlan {
    TaskType task_type{TaskType::NONE};
    ToolType tool_type{ToolType::NONE};
    Polygon2D boundary{};
    std::vector<Waypoint2D> waypoints;
    int total_passes{0};
    double estimated_length_m{0.0};
    double estimated_area_m2{0.0};
    bool valid{false};
    std::string error_message;
};

class CoveragePlanner {
public:
    // Generates deterministic parallel boustrophedon passes with headland turns
    // inside a user-selected or mapped polygon boundary.
    CoveragePlan generatePlan(const Polygon2D& boundary, const CoverageTaskConfig& config) const;

    // Pure-pursuit / deterministic waypoint tracker producing bounded motion commands.
    VelocityCommand computeTrackingCommand(const Pose2D& robot_pose,
                                           const Waypoint2D& target_wp,
                                           double max_linear_mps,
                                           double max_angular_radps,
                                           TimestampMs now_ms) const;
};

} // namespace agroadas
