#pragma once

#include "agroadas/types.hpp"

#include <deque>
#include <string>

namespace agroadas {

enum class LocalizationSource {
    NONE = 0,
    WIFI_RSSI = 1,
    SIMULATED_LOCAL_ODOM = 2
};

// Five distinct localization states that must never be conflated.
enum class LocalizationStatus {
    DISCONNECTED = 0,           // No robot connection
    UNAVAILABLE = 1,            // Connected, but no usable RSSI data
    UNCERTAIN = 2,              // RSSI available, but stale/noisy/uncalibrated/inconsistent
    RELATIVE_DISTANCE_ONLY = 3, // Valid scalar distance + uncertainty, NO 2D pose
    RELATIVE_POSE_2D = 4        // Valid 2D relative pose supported by multi-observation geometry
};

inline const char* to_string(LocalizationSource s) {
    switch (s) {
        case LocalizationSource::NONE: return "NONE";
        case LocalizationSource::WIFI_RSSI: return "WIFI_RSSI";
        case LocalizationSource::SIMULATED_LOCAL_ODOM: return "SIMULATED_LOCAL_ODOM";
    }
    return "UNKNOWN";
}

inline const char* to_string(LocalizationStatus s) {
    switch (s) {
        case LocalizationStatus::DISCONNECTED: return "DISCONNECTED";
        case LocalizationStatus::UNAVAILABLE: return "UNAVAILABLE";
        case LocalizationStatus::UNCERTAIN: return "UNCERTAIN";
        case LocalizationStatus::RELATIVE_DISTANCE_ONLY: return "RELATIVE_DISTANCE_ONLY";
        case LocalizationStatus::RELATIVE_POSE_2D: return "RELATIVE_POSE_2D";
    }
    return "UNKNOWN";
}

struct RssiMeasurement {
    TimestampMs timestamp_ms{0};
    double rssi_dbm{0.0};
    bool available{false};
    std::string interface_name{"wlan0"};
    std::string source{"linux_wifi"};
    std::string error;
};

struct RssiCalibrationConfig {
    // Log-distance path-loss model: RSSI(d) = p0_dbm - 10 * path_loss_exponent * log10(d / d0_m)
    // Sensible initial outdoor defaults; must be calibrated physically before trusting distances.
    double p0_dbm{-45.0};
    double path_loss_exponent{2.2};
    double d0_m{1.0};
    bool calibrated{false};

    // Filtering & quality thresholds
    size_t median_window_size{7};
    double ema_alpha{0.35};
    size_t min_samples{3};
    TimestampMs max_age_ms{3000};
    double min_valid_rssi_dbm{-100.0};
    double max_valid_rssi_dbm{-10.0};
    double max_rssi_std_dbm{6.0};
    double max_distance_uncertainty_m{5.0};
    double max_step_jump_dbm{18.0}; // Detects inconsistent/corrupted measurement jumps
    int max_consecutive_jumps{2};
};

struct LocalizationResult {
    TimestampMs timestamp_ms{0};
    LocalizationSource source{LocalizationSource::NONE};
    LocalizationStatus status{LocalizationStatus::UNAVAILABLE};
    bool measurement_valid{false};
    bool has_relative_distance{false};
    double estimated_distance_m{0.0};
    double distance_uncertainty_m{0.0};

    // A single RSSI link CANNOT establish a unique 2D position or bearing.
    // has_pose_2d remains false unless explicitly supported by multi-reference / motion observations.
    bool has_pose_2d{false};
    Pose2D relative_pose{};

    double confidence{0.0}; // [0.0 .. 1.0]
    bool fresh{false};
    TimestampMs age_ms{0};
    bool calibrated{false};
    double filtered_rssi_dbm{0.0};
    double rssi_variance_dbm2{0.0};
    size_t sample_count{0};
    std::string interface_name;
    std::string reason;
};

class RssiLocalizer {
public:
    explicit RssiLocalizer(RssiCalibrationConfig config = {});

    void setConfig(const RssiCalibrationConfig& config);
    const RssiCalibrationConfig& config() const { return config_; }
    void reset();

    // Load calibration parameters (p0_dbm, path_loss_exponent, d0_m, calibrated) from JSON file.
    static bool loadCalibrationJson(const std::string& path, RssiCalibrationConfig& out_cfg);

    // Ingest a timestamped Wi-Fi RSSI observation. Never fabricates 2D coordinates.
    void ingestMeasurement(const RssiMeasurement& measurement);

    // Evaluate current localization state at `now_ms`, explicitly distinguishing disconnected,
    // unavailable, uncertain, scalar-distance-only, and 2D-pose states.
    LocalizationResult evaluate(TimestampMs now_ms, bool robot_connected) const;

    // Pure parsers exposed for deterministic unit testing of Linux wireless outputs.
    static RssiMeasurement parseProcNetWireless(const std::string& content,
                                                const std::string& interface_name,
                                                TimestampMs now_ms);
    static RssiMeasurement parseIwLinkOutput(const std::string& output,
                                             const std::string& interface_name,
                                             TimestampMs now_ms);

    // Reads real Wi-Fi RSSI on Linux / Raspberry Pi via /proc/net/wireless or `iw dev <iface> link`.
    // Never fabricates RSSI when wireless hardware or association is unavailable.
    static RssiMeasurement readLinuxWifiRssi(const std::string& interface_name, TimestampMs now_ms);

private:
    RssiCalibrationConfig config_;
    std::deque<double> window_;
    bool has_ema_{false};
    double ema_rssi_{0.0};
    bool has_last_raw_{false};
    double last_raw_rssi_{0.0};
    int consecutive_jumps_{0};
    bool inconsistent_sequence_{false};
    TimestampMs last_valid_ts_ms_{0};
    size_t total_valid_samples_{0};
    std::string last_interface_{"wlan0"};
    std::string last_error_;
};

} // namespace agroadas
