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

double orient2D(const Point2D& a, const Point2D& b, const Point2D& c) {
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

bool onSegment(const Point2D& a, const Point2D& b, const Point2D& p, double eps = 1e-6) {
    return p.x <= std::max(a.x, b.x) + eps && p.x >= std::min(a.x, b.x) - eps &&
           p.y <= std::max(a.y, b.y) + eps && p.y >= std::min(a.y, b.y) - eps;
}

bool segmentsIntersect(const Point2D& p1, const Point2D& p2, const Point2D& q1, const Point2D& q2) {
    const double o1 = orient2D(p1, p2, q1);
    const double o2 = orient2D(p1, p2, q2);
    const double o3 = orient2D(q1, q2, p1);
    const double o4 = orient2D(q1, q2, p2);

    if (((o1 > 1e-9 && o2 < -1e-9) || (o1 < -1e-9 && o2 > 1e-9)) &&
        ((o3 > 1e-9 && o4 < -1e-9) || (o3 < -1e-9 && o4 > 1e-9))) {
        return true;
    }
    if (std::abs(o1) <= 1e-9 && onSegment(p1, p2, q1)) return true;
    if (std::abs(o2) <= 1e-9 && onSegment(p1, p2, q2)) return true;
    if (std::abs(o3) <= 1e-9 && onSegment(q1, q2, p1)) return true;
    if (std::abs(o4) <= 1e-9 && onSegment(q1, q2, p2)) return true;
    return false;
}

double pointToSegmentDistance(const Point2D& p, const Point2D& a, const Point2D& b) {
    const double dx = b.x - a.x;
    const double dy = b.y - a.y;
    const double len2 = dx * dx + dy * dy;
    if (len2 < 1e-12) return std::hypot(p.x - a.x, p.y - a.y);
    const double t = std::clamp(((p.x - a.x) * dx + (p.y - a.y) * dy) / len2, 0.0, 1.0);
    const double px = a.x + t * dx;
    const double py = a.y + t * dy;
    return std::hypot(p.x - px, p.y - py);
}

struct ClippedSegment {
    Point2D start{};
    Point2D end{};
    int row_index{0};
};

} // namespace

bool CoveragePlanner::validatePolygon(const Polygon2D& boundary, double min_area_m2, std::string& out_error) {
    if (boundary.vertices.size() < 3) {
        out_error = "Work area polygon must have at least 3 vertices";
        return false;
    }
    for (const auto& v : boundary.vertices) {
        if (!std::isfinite(v.x) || !std::isfinite(v.y)) {
            out_error = "Work area polygon contains non-finite coordinates";
            return false;
        }
    }

    const size_t n = boundary.vertices.size();
    for (size_t i = 0; i < n; ++i) {
        const auto& a1 = boundary.vertices[i];
        const auto& a2 = boundary.vertices[(i + 1) % n];
        if (std::hypot(a2.x - a1.x, a2.y - a1.y) < 1e-6) {
            out_error = "Work area polygon contains duplicate/zero-length edge";
            return false;
        }
        for (size_t j = i + 2; j < n; ++j) {
            if (i == 0 && j == n - 1) continue; // adjacent closing edge
            const auto& b1 = boundary.vertices[j];
            const auto& b2 = boundary.vertices[(j + 1) % n];
            if (segmentsIntersect(a1, a2, b1, b2)) {
                out_error = "Work area polygon is self-intersecting";
                return false;
            }
        }
    }

    const double area = polygonArea(boundary);
    if (area < min_area_m2) {
        out_error = "Work area polygon is too small or degenerate (< 0.5 m^2)";
        return false;
    }
    return true;
}

bool CoveragePlanner::isPointInsidePolygon(const Point2D& p, const Polygon2D& boundary, double tolerance_m) {
    const size_t n = boundary.vertices.size();
    if (n < 3) return false;

    // Boundary tolerance band
    for (size_t i = 0; i < n; ++i) {
        if (pointToSegmentDistance(p, boundary.vertices[i], boundary.vertices[(i + 1) % n]) <= tolerance_m) {
            return true;
        }
    }

    // Ray-casting even-odd rule (works for concave & irregular polygons)
    bool inside = false;
    for (size_t i = 0, j = n - 1; i < n; j = i++) {
        const auto& vi = boundary.vertices[i];
        const auto& vj = boundary.vertices[j];
        const bool intersects = ((vi.y > p.y) != (vj.y > p.y)) &&
                                (p.x < (vj.x - vi.x) * (p.y - vi.y) / (vj.y - vi.y) + vi.x);
        if (intersects) inside = !inside;
    }
    return inside;
}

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

    std::string poly_err;
    if (!validatePolygon(boundary, 0.5, poly_err)) {
        plan.error_message = poly_err;
        return plan;
    }
    if (config.swath_width_m <= 0.05 || config.overlap_ratio < 0.0 || config.overlap_ratio >= 0.9) {
        plan.error_message = "Invalid swath width or overlap ratio";
        return plan;
    }
    if (config.boundary_margin_m < 0.0 || config.min_segment_length_m < 0.0 || config.min_turn_radius_m < 0.0) {
        plan.error_message = "Invalid negative margin, segment length, or turn radius";
        return plan;
    }

    plan.estimated_area_m2 = polygonArea(boundary);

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

    // Check turning feasibility if vehicle has a non-zero minimum turning radius.
    // A 180-degree U-turn between adjacent parallel passes requires at least 2*R_min
    // of lateral clearance inside the polygon width (or headland space).
    const double polygon_width = max_y - min_y;
    if (config.min_turn_radius_m > 0.0 && (2.0 * config.min_turn_radius_m) > polygon_width + 1e-6) {
        plan.error_message = "Infeasible turning constraint: polygon width is narrower than minimum turning diameter";
        return plan;
    }

    // Clip every parallel scanline against ALL polygon edges (even-odd pairing supports concave polygons!)
    std::vector<ClippedSegment> segments;
    const size_t n = rot.size();
    int row_idx = 0;

    for (double y = start_y; y <= end_y + 1e-6; y += effective_step, ++row_idx) {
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

        // Pair consecutive intersections [2k, 2k+1] — interior intervals only!
        for (size_t k = 0; k + 1 < intersections_x.size(); k += 2) {
            const double x0 = intersections_x[k] + config.boundary_margin_m;
            const double x1 = intersections_x[k + 1] - config.boundary_margin_m;
            if ((x1 - x0) < std::max(0.05, config.min_segment_length_m)) {
                continue;
            }

            Point2D w0 = rotatePoint({x0, y}, config.pass_heading_rad);
            Point2D w1 = rotatePoint({x1, y}, config.pass_heading_rad);

            // Verify clipped segment lies inside polygon (guards grazing/concave edge cases)
            Point2D mid{0.5 * (w0.x + w1.x), 0.5 * (w0.y + w1.y)};
            if (!isPointInsidePolygon(w0, boundary, config.boundary_tolerance_m) ||
                !isPointInsidePolygon(mid, boundary, config.boundary_tolerance_m) ||
                !isPointInsidePolygon(w1, boundary, config.boundary_tolerance_m)) {
                continue;
            }
            segments.push_back({w0, w1, row_idx});
        }
    }

    if (segments.empty()) {
        plan.error_message = "No valid coverage passes fit inside polygon";
        return plan;
    }

    // Order segments to reduce unnecessary travel (nearest-endpoint greedy ordering from first segment)
    std::vector<bool> used(segments.size(), false);
    std::vector<std::pair<Point2D, Point2D>> ordered;
    ordered.reserve(segments.size());

    used[0] = true;
    ordered.emplace_back(segments[0].start, segments[0].end);
    Point2D current_end = segments[0].end;

    for (size_t count = 1; count < segments.size(); ++count) {
        size_t best_idx = 0;
        bool flip = false;
        double best_dist = std::numeric_limits<double>::infinity();

        for (size_t i = 0; i < segments.size(); ++i) {
            if (used[i]) continue;
            const double d_start = std::hypot(segments[i].start.x - current_end.x,
                                              segments[i].start.y - current_end.y);
            if (d_start < best_dist) {
                best_dist = d_start;
                best_idx = i;
                flip = false;
            }
            const double d_end = std::hypot(segments[i].end.x - current_end.x,
                                            segments[i].end.y - current_end.y);
            if (d_end < best_dist) {
                best_dist = d_end;
                best_idx = i;
                flip = true;
            }
        }
        used[best_idx] = true;
        Point2D s = flip ? segments[best_idx].end : segments[best_idx].start;
        Point2D e = flip ? segments[best_idx].start : segments[best_idx].end;
        ordered.emplace_back(s, e);
        current_end = e;
    }

    // Emit waypoints with explicit disengaged transition waypoints between passes
    int pass_idx = 0;
    for (const auto& seg : ordered) {
        const Point2D& s = seg.first;
        const Point2D& e = seg.second;

        if (!plan.waypoints.empty()) {
            // Disengaged headland/transition waypoint to start of next pass
            Waypoint2D turn_wp{};
            turn_wp.x = s.x;
            turn_wp.y = s.y;
            turn_wp.target_speed_mps = config.turn_speed_mps;
            turn_wp.tool_active = false;
            turn_wp.pass_index = pass_idx;
            plan.waypoints.push_back(turn_wp);
        }

        const double pass_len = std::hypot(e.x - s.x, e.y - s.y);
        const int steps = std::max(1, static_cast<int>(std::ceil(pass_len / std::max(0.2, config.waypoint_spacing_m))));
        for (int k = 0; k <= steps; ++k) {
            const double frac = static_cast<double>(k) / static_cast<double>(steps);
            Point2D wp_pt{s.x + frac * (e.x - s.x), s.y + frac * (e.y - s.y)};
            if (!isPointInsidePolygon(wp_pt, boundary, config.boundary_tolerance_m)) {
                plan.waypoints.clear();
                plan.error_message = "Generated coverage waypoint fell outside permitted polygon";
                return plan;
            }
            Waypoint2D wp{};
            wp.x = wp_pt.x;
            wp.y = wp_pt.y;
            wp.target_speed_mps = config.work_speed_mps;
            wp.tool_active = true;
            wp.pass_index = pass_idx;
            plan.waypoints.push_back(wp);
        }
        ++pass_idx;
    }

    double total_len = 0.0;
    for (size_t i = 1; i < plan.waypoints.size(); ++i) {
        total_len += std::hypot(plan.waypoints[i].x - plan.waypoints[i - 1].x,
                                plan.waypoints[i].y - plan.waypoints[i - 1].y);
    }

    plan.entry_point = {plan.waypoints.front().x, plan.waypoints.front().y};
    plan.has_entry_point = true;
    plan.total_passes = pass_idx;
    plan.estimated_length_m = total_len;
    plan.valid = true;
    return plan;
}

TransitPlan CoveragePlanner::planTransit(const LocalizationResult& localization,
                                         const CoveragePlan& coverage_plan,
                                         const std::vector<Obstacle2D>& obstacles,
                                         bool obstacle_map_verified,
                                         double transit_speed_mps,
                                         double obstacle_clearance_m) const {
    TransitPlan transit{};
    transit.obstacles_verified = obstacle_map_verified;

    if (!coverage_plan.valid || !coverage_plan.has_entry_point) {
        transit.reason = "TRANSIT PATH NOT AVAILABLE: coverage plan has no valid entry point";
        return transit;
    }
    transit.entry_point = coverage_plan.entry_point;

    if (localization.status == LocalizationStatus::DISCONNECTED) {
        transit.reason = "ROBOT DISCONNECTED";
        return transit;
    }
    if (!localization.has_pose_2d || localization.status != LocalizationStatus::RELATIVE_POSE_2D) {
        transit.reason = "TRANSIT PATH NOT AVAILABLE: 2D robot pose not observable (single-link RSSI provides scalar distance only)";
        return transit;
    }

    transit.start_point = {localization.relative_pose.x, localization.relative_pose.y};

    // Check straight-line corridor against known obstacles
    for (const auto& obs : obstacles) {
        const double d = pointToSegmentDistance(obs.position, transit.start_point, transit.entry_point);
        if (d < (obs.radius_m + obstacle_clearance_m)) {
            transit.reason = "TRANSIT PATH NOT AVAILABLE: known obstacle blocks direct approach to work area entry";
            return transit;
        }
    }

    const double dist = std::hypot(transit.entry_point.x - transit.start_point.x,
                                   transit.entry_point.y - transit.start_point.y);
    const int steps = std::max(1, static_cast<int>(std::ceil(dist / 0.75)));
    for (int k = 0; k <= steps; ++k) {
        const double frac = static_cast<double>(k) / static_cast<double>(steps);
        Waypoint2D wp{};
        wp.x = transit.start_point.x + frac * (transit.entry_point.x - transit.start_point.x);
        wp.y = transit.start_point.y + frac * (transit.entry_point.y - transit.start_point.y);
        wp.target_speed_mps = std::max(0.1, transit_speed_mps);
        wp.tool_active = false; // NEVER engage tool during transit
        wp.pass_index = -1;
        transit.waypoints.push_back(wp);
    }

    transit.estimated_length_m = dist;
    transit.valid = true;
    transit.executable = obstacle_map_verified;
    transit.reason = obstacle_map_verified
                         ? "Transit path validated (tool disengaged during transit)"
                         : "UNVERIFIED TRANSIT PATH: obstacle-free corridor not verified on hardware";
    return transit;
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
