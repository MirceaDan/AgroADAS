#pragma once

#include "agroadas/perception_types.hpp"
#include "agroadas/sensors.hpp"
#include "agroadas/types.hpp"

#include <optional>
#include <vector>

namespace agroadas {

struct WorkAreaProgress {
    Polygon2D boundary{};
    std::vector<Waypoint2D> planned_route;
    size_t completed_waypoints{0};
    double area_m2{0.0};
    double completion_percent() const {
        if (planned_route.empty()) return 0.0;
        return 100.0 * static_cast<double>(completed_waypoints) / static_cast<double>(planned_route.size());
    }
};

class WorldModel {
public:
    void updatePose(const RobotPoseEstimate& pose);
    void updatePerception(const PerceptionBundle& bundle);
    void updateBattery(const BatteryState& battery);
    void setMappedBoundaries(const std::vector<Polygon2D>& boundaries);
    void setWorkArea(const Polygon2D& area);
    void setPlannedRoute(const std::vector<Waypoint2D>& route);
    void setCompletedWaypoints(size_t count);

    const RobotPoseEstimate& pose() const { return pose_; }
    const PerceptionBundle& latestPerception() const { return perception_; }
    const BatteryState& battery() const { return battery_; }
    const std::vector<Polygon2D>& mappedBoundaries() const { return mapped_boundaries_; }
    const WorkAreaProgress& workProgress() const { return work_progress_; }

    std::optional<TrackedPerson> findPersonById(int track_id) const;
    double nearestObstacleDistanceM() const;

private:
    static double computePolygonArea(const Polygon2D& poly);

    RobotPoseEstimate pose_{};
    PerceptionBundle perception_{};
    BatteryState battery_{};
    std::vector<Polygon2D> mapped_boundaries_;
    WorkAreaProgress work_progress_{};
};

} // namespace agroadas
