#include "agroadas/preflight_gate.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>

namespace agroadas {

namespace {

double pointToSegDist(const Point2D& p, const Point2D& a, const Point2D& b) {
    const double dx = b.x - a.x;
    const double dy = b.y - a.y;
    const double len2 = dx * dx + dy * dy;
    if (len2 < 1e-12) return std::hypot(p.x - a.x, p.y - a.y);
    const double t = std::clamp(((p.x - a.x) * dx + (p.y - a.y) * dy) / len2, 0.0, 1.0);
    return std::hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy));
}

} // namespace

PreflightGate::PreflightGate(PreflightConfig config) : config_(config) {}

double PreflightGate::distancePointToPolygon(const Point2D& p, const Polygon2D& poly) {
    if (CoveragePlanner::isPointInsidePolygon(p, poly, 0.0)) {
        return 0.0;
    }
    double best = std::numeric_limits<double>::infinity();
    const size_t n = poly.vertices.size();
    for (size_t i = 0; i < n; ++i) {
        best = std::min(best, pointToSegDist(p, poly.vertices[i], poly.vertices[(i + 1) % n]));
    }
    return best;
}

PreflightReport PreflightGate::evaluate(const PreflightInput& input) const {
    PreflightReport report{};

    // Always validate work area & coverage independently so the user can inspect/edit it safely.
    std::string poly_err;
    report.work_area_valid = CoveragePlanner::validatePolygon(input.work_area, 0.5, poly_err);
    if (report.work_area_valid) {
        report.coverage_plan = planner_.generatePlan(input.work_area, input.coverage_config);
        report.coverage_plan_valid = report.coverage_plan.valid;
    }

    // State A — Robot disconnected
    if (!input.robot_connected || input.localization.status == LocalizationStatus::DISCONNECTED) {
        report.state = PreflightState::ROBOT_DISCONNECTED;
        report.authorized_to_start = false;
        report.status_banner = "ROBOT DISCONNECTED";
        report.detail = "Connect to the Raspberry Pi over local Wi-Fi/TCP before starting autonomous work.";
        return report;
    }

    // Safety latch / fault guard (STOP overrides all planning and execution states)
    if (input.stop_latched || input.fault_active) {
        report.state = PreflightState::ROBOT_POSITION_UNKNOWN;
        report.authorized_to_start = false;
        report.status_banner = input.stop_latched ? "STOP LATCHED" : "SAFETY FAULT ACTIVE";
        report.detail = "Clear the STOP latch via authorized restart before starting any task.";
        return report;
    }

    // State B — Connected, but localization unavailable
    if (input.localization.status == LocalizationStatus::UNAVAILABLE) {
        report.state = PreflightState::ROBOT_POSITION_UNKNOWN;
        report.authorized_to_start = false;
        report.status_banner = "ROBOT POSITION UNKNOWN";
        report.detail = input.localization.reason.empty()
                            ? "WAITING FOR RSSI MEASUREMENTS — cannot authorize autonomous work without localization."
                            : input.localization.reason;
        return report;
    }

    // State C — RSSI available, but confidence / freshness / calibration insufficient
    if (input.localization.status == LocalizationStatus::UNCERTAIN ||
        !input.localization.fresh ||
        !input.localization.measurement_valid ||
        input.localization.confidence < config_.min_localization_confidence) {
        report.state = PreflightState::LOCALIZATION_UNCERTAIN;
        report.authorized_to_start = false;
        report.status_banner = "LOCALIZATION UNCERTAIN";
        report.detail = input.localization.reason.empty()
                            ? "RSSI measurements are too noisy, stale, or uncalibrated to authorize movement."
                            : input.localization.reason;
        return report;
    }

    // Validate work area before distance / transit checks
    if (!report.work_area_valid || !report.coverage_plan_valid) {
        report.state = PreflightState::WORK_AREA_INVALID;
        report.authorized_to_start = false;
        report.status_banner = "WORK AREA INVALID";
        report.detail = !report.work_area_valid ? poly_err : report.coverage_plan.error_message;
        return report;
    }

    // State D — Check configurable approach threshold (default 10 m)
    if (input.localization.has_pose_2d &&
        input.localization.status == LocalizationStatus::RELATIVE_POSE_2D) {
        const Point2D rpt{input.localization.relative_pose.x, input.localization.relative_pose.y};
        const double dist_to_area = distancePointToPolygon(rpt, input.work_area);
        report.has_distance_to_work_area = true;
        report.estimated_distance_to_work_area_m = dist_to_area;
        report.distance_uncertainty_m = input.localization.distance_uncertainty_m;

        if (dist_to_area > config_.max_approach_distance_m) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(1)
                << "Estimated robot-to-work-area distance " << dist_to_area << "m (±"
                << report.distance_uncertainty_m << "m) exceeds "
                << config_.max_approach_distance_m << "m threshold.";
            report.state = PreflightState::ROBOT_OUTSIDE_WORK_ZONE;
            report.authorized_to_start = false;
            report.status_banner = "ROBOT OUTSIDE WORK ZONE";
            report.detail = oss.str();
            return report;
        }
    } else if (input.localization.has_relative_distance) {
        // Only scalar phone-to-robot RSSI distance is known.
        // Do NOT blindly equate phone-to-robot distance with robot-to-work-area distance:
        // combine with phone-to-work-area distance & uncertainty via triangle inequality!
        const double d_pr = input.localization.estimated_distance_m;
        const double unc_pr = input.localization.distance_uncertainty_m;

        if (input.phone_context.phone_gps_available) {
            // Lower bound on robot-to-work-area distance via reverse triangle inequality:
            // If phone is near work area (phone_to_work_area_max_m small) and robot is far from phone,
            // or if phone is far from work area and robot is close to phone, compute conservative lower bound.
            const double d_pw_min = input.phone_context.phone_to_work_area_min_m;
            const double d_pw_max = input.phone_context.phone_to_work_area_max_m;
            const double unc_total = unc_pr + input.phone_context.phone_gps_uncertainty_m;

            double min_possible_robot_to_area = 0.0;
            if (d_pr > d_pw_max) {
                min_possible_robot_to_area = d_pr - d_pw_max;
            } else if (d_pw_min > d_pr) {
                min_possible_robot_to_area = d_pw_min - d_pr;
            }
            const double est_upper_or_center = std::max(min_possible_robot_to_area, std::abs(d_pr - d_pw_min));

            report.has_distance_to_work_area = true;
            report.estimated_distance_to_work_area_m = est_upper_or_center;
            report.distance_uncertainty_m = unc_total;

            if (min_possible_robot_to_area > config_.max_approach_distance_m) {
                std::ostringstream oss;
                oss << std::fixed << std::setprecision(1)
                    << "Robot-to-work-area lower bound ~" << min_possible_robot_to_area
                    << "m (phone-to-robot " << d_pr << "m ±" << unc_pr
                    << "m, phone-to-area " << d_pw_min << "m ±"
                    << input.phone_context.phone_gps_uncertainty_m
                    << "m) exceeds " << config_.max_approach_distance_m << "m threshold.";
                report.state = PreflightState::ROBOT_OUTSIDE_WORK_ZONE;
                report.authorized_to_start = false;
                report.status_banner = "ROBOT OUTSIDE WORK ZONE";
                report.detail = oss.str();
                return report;
            }
        } else if (d_pr > config_.max_approach_distance_m) {
            report.has_distance_to_work_area = false;
            report.estimated_distance_to_work_area_m = d_pr;
            report.distance_uncertainty_m = unc_pr;
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(1)
                << "Phone-to-robot RSSI distance ~" << d_pr << "m (±" << unc_pr
                << "m) exceeds " << config_.max_approach_distance_m << "m threshold.";
            report.state = PreflightState::ROBOT_OUTSIDE_WORK_ZONE;
            report.authorized_to_start = false;
            report.status_banner = "ROBOT OUTSIDE WORK ZONE";
            report.detail = oss.str();
            return report;
        }
    }

    // Evaluate separate transit plan
    report.transit_plan = planner_.planTransit(
        input.localization,
        report.coverage_plan,
        input.known_obstacles,
        input.obstacle_map_verified);
    report.transit_plan_valid = report.transit_plan.valid &&
                                (!config_.require_verified_obstacle_map_for_transit || report.transit_plan.executable);

    if (config_.require_2d_pose_for_autonomous_work && !input.localization.has_pose_2d) {
        report.state = PreflightState::TRANSIT_NOT_AVAILABLE;
        report.authorized_to_start = false;
        report.status_banner = "TRANSIT PATH NOT AVAILABLE";
        report.detail = "Valid scalar RSSI distance only; 2D robot pose is required before authorizing autonomous transit/work.";
        return report;
    }

    if (!report.transit_plan_valid) {
        report.state = PreflightState::TRANSIT_NOT_AVAILABLE;
        report.authorized_to_start = false;
        report.status_banner = "TRANSIT PATH NOT AVAILABLE";
        report.detail = report.transit_plan.reason;
        return report;
    }

    // State E — All preflight checks valid; wait for explicit user authorization
    report.state = PreflightState::READY_FOR_USER_AUTHORIZATION;
    report.authorized_to_start = true;
    report.status_banner = "READY FOR USER AUTHORIZATION";
    report.detail = "Work area, coverage path, transit path, and localization validated. Waiting for explicit user start.";
    return report;
}

} // namespace agroadas
