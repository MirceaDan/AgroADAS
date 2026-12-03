#include "agroadas/coverage_planner.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace agroadas {

namespace {

Point2D rotatePoint(const Point2D& p, double angle_rad) {
    const double c = std::cos(angle_rad);
    const double s = std::sin(angle_rad);
    return {p.x * c - p.y * s, p.x * s + p.y * c};
}

double normalizeAngle(double a) {
    constexpr double kPi = 3.14159265358979323846;
    while (a > kPi) a -= 2.0 * kPi;
    while (a < -kPi) a += 2.0 * kPi;
    return a;
}

double polygonArea(const Polygon2D& poly) {
    if (!poly.valid()) return 0.0;
    double area2 = 0.0;
    const size_t n = poly.vertices.size();
    for (size_t i = 0; i < n; ++i) {
        const auto& a = poly.vertices[i];
        const auto& b = poly.vertices[(i + 1) % n];
        area2 += (a.x * b.y - b.x * a.y);
    }
    return 0.5 * std::abs(area2);
}

} // namespace

CoverageTaskConfig CoverageTaskConfig::PlowingDefault() {
    CoverageTaskConfig cfg;
    cfg.task_type = TaskType::PLOWING;
    cfg.required_tool = ToolType::PLOW;
    cfg.swath_width_m = 0.50;
    cfg.overlap_ratio = 0.08;
    cfg.boundary_margin_m = 0.25;
    cfg.work_speed_mps = 0.45;
    cfg.turn_speed_mps = 0.25;
    cfg.waypoint_spacing_m = 0.75;
    cfg.tool_intensity = 0.90;
    cfg.tool_height_m = -0.10; // Ground-engaging plow depth
    return cfg;
}

CoverageTaskConfig CoverageTaskConfig::MowingDefault() {
    CoverageTaskConfig cfg;
    cfg.task_type = TaskType::MOWING;
    cfg.required_tool = ToolType::MOWER;
    cfg.swath_width_m = 0.65;
    cfg.overlap_ratio = 0.15;
    cfg.boundary_margin_m = 0.20;
    cfg.work_speed_mps = 0.70;
    cfg.turn_speed_mps = 0.35;
    cfg.waypoint_spacing_m = 0.80;
    cfg.tool_intensity = 1.00;
    cfg.tool_height_m = 0.05; // 5 cm grass cut height
    return cfg;
}

CoverageTaskConfig CoverageTaskConfig::SnowRemovalDefault() {
    CoverageTaskConfig cfg;
    cfg.task_type = TaskType::SNOW_REMOVAL;
    cfg.required_tool = ToolType::SNOW_PLOW;
    cfg.swath_width_m = 0.80;
    cfg.overlap_ratio = 0.12;
    cfg.boundary_margin_m = 0.20;
    cfg.work_speed_mps = 0.50;
    cfg.turn_speed_mps = 0.25;
    cfg.waypoint_spacing_m = 0.75;
    cfg.tool_intensity = 0.85;
    cfg.tool_height_m = 0.02; // 2 cm blade clearance above driveway
    return cfg;
}

CoveragePlan CoveragePlanner::generatePlan(const Polygon2D& boundary, const CoverageTaskConfig& config) const {
    CoveragePlan plan{};
    plan.task_type = config.task_type;
    plan.tool_type = config.required_tool;
    plan.boundary = boundary;

    if (!boundary.valid()) {
        plan.error_message = "Work area polygon must have at least 3 vertices";
        return plan;
    }
    if (config.swath_width_m <= 0.05 || config.overlap_ratio < 0.0 || config.overlap_ratio >= 0.9) {
        plan.error_message = "Invalid swath width or overlap ratio";
        return plan;
    }

    plan.estimated_area_m2 = polygonArea(boundary);
    if (plan.estimated_area_m2 < 0.5) {
        plan.error_message = "Work area polygon is too small (< 0.5 m^2)";
        return plan;
    }

    // Rotate polygon into pass-aligned frame (passes run along X, stepped along Y)
    std::vector<Point2D> rot;
    rot.reserve(boundary.vertices.size());
    double min_y = std::numeric_limits<double>::infinity();
    double max_y = -std::numeric_limits<double>::infinity();
    for (const auto& v : boundary.vertices) {
        Point2D r = rotatePoint(v, -config.pass_heading_rad);
        min_y = std::min(min_y, r.y);
        max_y = std::max(max_y, r.y);
        rot.push_back(r);
    }

    const double effective_step = config.swath_width_m * (1.0 - config.overlap_ratio);
    const double start_y = min_y + config.boundary_margin_m;
    const double end_y = max_y - config.boundary_margin_m;
    if (start_y > end_y) {
        plan.error_message = "Boundary margin exceeds polygon width";
        return plan;
    }

    int pass_idx = 0;
    const size_t n = rot.size();

    for (double y = start_y; y <= end_y + 1e-6; y += effective_step) {
        std::vector<double> intersections_x;
        for (size_t i = 0; i < n; ++i) {
            const auto& a = rot[i];
            const auto& b = rot[(i + 1) % n];
            if ((a.y <= y && b.y > y) || (b.y <= y && a.y > y)) {
                const double t = (y - a.y) / (b.y - a.y);
                intersections_x.push_back(a.x + t * (b.x - a.x));
            }
        }
        std::sort(intersections_x.begin(), intersections_x.end());
        if (intersections_x.size() < 2) {
            continue;
        }

        double x0 = intersections_x.front() + config.boundary_margin_m;
        double x1 = intersections_x.back() - config.boundary_margin_m;
        if (x1 <= x0) {
            continue;
        }

        const bool reverse = (pass_idx % 2 == 1);
        const double sx = reverse ? x1 : x0;
        const double ex = reverse ? x0 : x1;

        // Add headland turn waypoint (tool disengaged) between passes
        if (!plan.waypoints.empty()) {
            Point2D entry_world = rotatePoint({sx, y}, config.pass_heading_rad);
            Waypoint2D turn_wp{};
            turn_wp.x = entry_world.x;
            turn_wp.y = entry_world.y;
            turn_wp.target_speed_mps = config.turn_speed_mps;
            turn_wp.tool_active = false;
            turn_wp.pass_index = pass_idx;
            plan.waypoints.push_back(turn_wp);
        }

        // Sample waypoints along the active working pass
        const double pass_len = std::abs(ex - sx);
        const int segments = std::max(1, static_cast<int>(std::ceil(pass_len / std::max(0.2, config.waypoint_spacing_m))));
        for (int k = 0; k <= segments; ++k) {
            const double frac = static_cast<double>(k) / static_cast<double>(segments);
            const double x = sx + frac * (ex - sx);
            Point2D world_pt = rotatePoint({x, y}, config.pass_heading_rad);
            Waypoint2D wp{};
            wp.x = world_pt.x;
            wp.y = world_pt.y;
            wp.target_speed_mps = config.work_speed_mps;
            wp.tool_active = true;
            wp.pass_index = pass_idx;
            plan.waypoints.push_back(wp);
        }
        ++pass_idx;
    }

    if (plan.waypoints.empty()) {
        plan.error_message = "No valid coverage passes fit inside polygon";
        return plan;
    }

    double total_len = 0.0;
    for (size_t i = 1; i < plan.waypoints.size(); ++i) {
        total_len += std::hypot(plan.waypoints[i].x - plan.waypoints[i - 1].x,
                                plan.waypoints[i].y - plan.waypoints[i - 1].y);
    }

    plan.total_passes = pass_idx;
    plan.estimated_length_m = total_len;
    plan.valid = true;
    return plan;
}

VelocityCommand CoveragePlanner::computeTrackingCommand(const Pose2D& robot_pose,
                                                        const Waypoint2D& target_wp,
                                                        double max_linear_mps,
                                                        double max_angular_radps,
                                                        TimestampMs now_ms) const {
    const double dx = target_wp.x - robot_pose.x;
    const double dy = target_wp.y - robot_pose.y;
    const double dist = std::hypot(dx, dy);
    if (dist < 0.05) {
        return VelocityCommand::Zero(now_ms);
    }

    const double desired_yaw = std::atan2(dy, dx);
    const double yaw_err = normalizeAngle(desired_yaw - robot_pose.yaw);

    const double angular = std::clamp(1.5 * yaw_err, -max_angular_radps, max_angular_radps);
    // Slow down sharply when turning to avoid wide arcs or skidding
    const double heading_scale = std::max(0.0, std::cos(yaw_err));
    const double linear = std::clamp(std::min(target_wp.target_speed_mps, dist) * heading_scale,
                                     0.0,
                                     max_linear_mps);

    return VelocityCommand{linear, angular, std::clamp(yaw_err, -0.6, 0.6), now_ms};
}

} // namespace agroadas
