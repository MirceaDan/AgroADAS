#pragma once

#include "agroadas/rssi_localizer.hpp"
#include "agroadas/types.hpp"

#include <string>
#include <vector>

namespace agroadas {

struct CoverageTaskConfig {
    TaskType task_type{TaskType::PLOWING};
    ToolType required_tool{ToolType::PLOW};
    double swath_width_m{0.60};
    double overlap_ratio{0.10};
    double boundary_margin_m{0.25};
    double min_segment_length_m{0.35};
    double min_turn_radius_m{0.0};        // 0.0 = point-turn capable; >0 enforces minimum turning feasibility
    double boundary_tolerance_m{0.05};    // Numerical containment verification tolerance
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
    Point2D entry_point{};
    bool has_entry_point{false};
    int total_passes{0};
    double estimated_length_m{0.0};
    double estimated_area_m2{0.0};
    bool valid{false};
    std::string error_message;
};

struct TransitPlan {
    bool valid{false};
    bool executable{false};
    bool obstacles_verified{false};
    Point2D start_point{};
    Point2D entry_point{};
    std::vector<Waypoint2D> waypoints; // tool_active is ALWAYS false for transit
    double estimated_length_m{0.0};
    std::string reason;
};

class CoveragePlanner {
public:
    // Validates polygon geometry (vertex count, finiteness, non-self-intersection, non-degenerate area).
    static bool validatePolygon(const Polygon2D& boundary, double min_area_m2, std::string& out_error);

    // Point-in-polygon check with numerical boundary tolerance (supports concave & irregular polygons).
    static bool isPointInsidePolygon(const Point2D& p, const Polygon2D& boundary, double tolerance_m = 0.05);

    // Generates deterministic polygon-clipped parallel passes (supporting concave & irregular polygons)
    // with explicit transitions and post-generation containment verification.
    CoveragePlan generatePlan(const Polygon2D& boundary, const CoverageTaskConfig& config) const;

    // Separate transit planner: plans from an observed 2D robot pose to the coverage entry point.
    // Never invents a starting pose from the polygon and never enables the work tool during transit.
    TransitPlan planTransit(const LocalizationResult& localization,
                            const CoveragePlan& coverage_plan,
                            const std::vector<Obstacle2D>& obstacles,
                            bool obstacle_map_verified,
                            double transit_speed_mps = 0.40,
                            double obstacle_clearance_m = 0.60) const;

    // Pure-pursuit / deterministic waypoint tracker producing bounded motion commands.
    VelocityCommand computeTrackingCommand(const Pose2D& robot_pose,
                                           const Waypoint2D& target_wp,
                                           double max_linear_mps,
                                           double max_angular_radps,
                                           TimestampMs now_ms) const;
};

} // namespace agroadas
