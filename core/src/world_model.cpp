#include "agroadas/world_model.hpp"

#include <cmath>
#include <limits>

namespace agroadas {

void WorldModel::updatePose(const RobotPoseEstimate& pose) {
    pose_ = pose;
}

void WorldModel::updatePerception(const PerceptionBundle& bundle) {
    perception_ = bundle;
}

void WorldModel::updateBattery(const BatteryState& battery) {
    battery_ = battery;
}

void WorldModel::setMappedBoundaries(const std::vector<Polygon2D>& boundaries) {
    mapped_boundaries_ = boundaries;
}

void WorldModel::setWorkArea(const Polygon2D& area) {
    work_progress_.boundary = area;
    work_progress_.area_m2 = computePolygonArea(area);
}

void WorldModel::setPlannedRoute(const std::vector<Waypoint2D>& route) {
    work_progress_.planned_route = route;
    work_progress_.completed_waypoints = 0;
}

void WorldModel::setCompletedWaypoints(size_t count) {
    work_progress_.completed_waypoints = std::min(count, work_progress_.planned_route.size());
}

std::optional<TrackedPerson> WorldModel::findPersonById(int track_id) const {
    for (const auto& p : perception_.persons) {
        if (p.track_id == track_id) {
            return p;
        }
    }
    return std::nullopt;
}

double WorldModel::nearestObstacleDistanceM() const {
    double min_dist = std::numeric_limits<double>::infinity();
    for (const auto& obs : perception_.obstacles) {
        if (obs.confidence < 0.3) continue;
        const double dx = obs.position.x - pose_.pose.x;
        const double dy = obs.position.y - pose_.pose.y;
        const double d = std::max(0.0, std::hypot(dx, dy) - obs.radius_m);
        if (d < min_dist) {
            min_dist = d;
        }
    }
    if (perception_.depth.valid && perception_.depth.min_forward_distance_m > 0.0) {
        min_dist = std::min(min_dist, perception_.depth.min_forward_distance_m);
    }
    return min_dist;
}

double WorldModel::computePolygonArea(const Polygon2D& poly) {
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

} // namespace agroadas
