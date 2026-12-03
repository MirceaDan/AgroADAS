#pragma once

#include "agroadas/types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace agroadas {

struct CameraIntrinsics {
    int width{640};
    int height{480};
    double fx{320.0};
    double fy{320.0};
    double cx{320.0};
    double cy{240.0};
    // Radial (k1, k2, k3) and tangential (p1, p2) distortion for wide-angle lens
    std::array<double, 5> distortion{0.0, 0.0, 0.0, 0.0, 0.0};
    bool is_ir_mode{false};
};

struct CameraFrameMeta {
    uint64_t frame_id{0};
    TimestampMs timestamp_ms{0};
    int width{0};
    int height{0};
    int channels{3};
    bool ir_active{false};
    bool valid{false};
};

struct WheelOdometry {
    double left_wheel_rad{0.0};
    double right_wheel_rad{0.0};
    double linear_velocity_mps{0.0};
    double angular_velocity_radps{0.0};
    TimestampMs timestamp_ms{0};
    bool valid{false};
};

struct ImuMeasurement {
    double accel_x_mps2{0.0};
    double accel_y_mps2{0.0};
    double accel_z_mps2{9.81};
    double gyro_x_radps{0.0};
    double gyro_y_radps{0.0};
    double gyro_z_radps{0.0};
    TimestampMs timestamp_ms{0};
    bool valid{false};
};

struct SensorSnapshot {
    CameraFrameMeta camera{};
    WheelOdometry wheel_odom{};
    ImuMeasurement imu{};
    BatteryState battery{};
    bool hardware_estop_engaged{false};
    TimestampMs mcu_heartbeat_ms{0};
};

// Abstract sensor ingestion interface (Raspberry Pi camera + MCU serial, or Replay/Sim).
class ISensorSource {
public:
    virtual ~ISensorSource() = default;
    virtual bool start() = 0;
    virtual void stop() = 0;
    virtual bool poll(SensorSnapshot& out_snapshot) = 0;
    virtual CameraIntrinsics intrinsics() const = 0;
};

} // namespace agroadas
