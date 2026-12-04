#pragma once

#include "agroadas/hardware_abstraction.hpp"
#include "agroadas/preflight_gate.hpp"
#include "agroadas/protocol.hpp"
#include "agroadas/rssi_localizer.hpp"
#include "agroadas/task_manager.hpp"

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace agroadas {

constexpr uint16_t kDefaultServerPort = 8765;

struct RobotServerConfig {
    std::string bind_host{"0.0.0.0"};
    uint16_t port{kDefaultServerPort};
    ToolType attached_tool{ToolType::MOWER};
    int telemetry_period_ms{100}; // 10 Hz
    bool require_comms{true};
    bool simulated_backend{true};
    std::string rssi_interface{"wlan0"};
    int rssi_poll_period_ms{500};
    bool require_rssi_preflight{false}; // Enable on physical Raspberry Pi to enforce server-side RSSI preflight gate
    RssiCalibrationConfig rssi_cfg{};
    PreflightConfig preflight_cfg{};
    std::string capture_python_bin{"python3"};
    std::string capture_script_path{"scripts/capture.py"};
    std::string capture_output_dir{"data/captures"};
    int capture_timeout_ms{15000};
    int recording_stop_timeout_ms{5000};
    SafetyConfig safety_cfg{};
    FollowMeConfig follow_cfg{};
};

/**
 * Line-delimited UTF-8 JSON TCP server speaking AgroADAS Protocol v1.0.
 *
 * Integrates directly with TaskManager, SafetySupervisor, CoveragePlanner,
 * FollowMeController, and SimulatedVehicleController/SimulatedToolController
 * (until physical MCU/sensor drivers are connected).
 */
class RobotTcpServer {
public:
    explicit RobotTcpServer(RobotServerConfig config = {});
    ~RobotTcpServer();

    RobotTcpServer(const RobotTcpServer&) = delete;
    RobotTcpServer& operator=(const RobotTcpServer&) = delete;

    // Bind and listen on configured host:port (port 0 selects an ephemeral port).
    bool start(std::string& out_error);

    // Stop server, trigger safe stop on TaskManager, and close sockets.
    void stop();

    // Blocking event loop until stop() is called or SIGINT/SIGTERM is received.
    void run();

    // Single poll + tick iteration (useful for deterministic testing).
    void pollOnce(int timeout_ms);

    uint16_t boundPort() const { return bound_port_; }
    bool isRunning() const { return running_.load(); }
    size_t connectedClientCount() const;

    // Load bind_host / port from a simple JSON config file (e.g. config/network.json).
    static bool loadNetworkConfigFile(const std::string& path, RobotServerConfig& cfg);

private:
    struct ClientConn {
        int fd{-1};
        std::string read_buffer;
        TimestampMs last_rx_ms{0};
    };

    struct ActiveCaptureJob {
        bool active{false};
        int pid{-1};
        int stdout_fd{-1};
        int stderr_fd{-1};
        std::string request_id;
        TimestampMs started_ms{0};
        std::string stdout_buf;
        std::string stderr_buf;
    };

    struct ActiveRecordingJob {
        bool active{false};
        bool stop_requested{false};
        int pid{-1};
        int stdout_fd{-1};
        int stderr_fd{-1};
        std::string request_id;
        TimestampMs started_ms{0};
        TimestampMs stop_requested_ms{0};
        std::string stdout_buf;
        std::string stderr_buf;
    };

    static TimestampMs monotonicNowMs();
    static bool sendAll(int fd, const std::string& data);

    void acceptPendingClients(TimestampMs now_ms);
    void readFromClients(TimestampMs now_ms);
    void handleCommandLine(ClientConn& client, const std::string& line, TimestampMs now_ms);
    bool startCaptureJob(const std::string& request_id, TimestampMs now_ms, std::string& out_error);
    void handleFetchImage(ClientConn& client, const std::string& request_id, TimestampMs now_ms);
    void pollCaptureJob(TimestampMs now_ms);
    void cleanupCaptureJob(bool force_kill);
    bool startRecordingJob(const std::string& request_id, TimestampMs now_ms, std::string& out_error);
    bool requestStopRecordingJob(TimestampMs now_ms, std::string& out_request_id, std::string& out_error);
    void pollRecordingJob(TimestampMs now_ms);
    void cleanupRecordingJob(bool force_kill);
    void broadcastRawLine(const std::string& line);
    void stepControlLoop(TimestampMs now_ms);
    void broadcastTelemetry(TimestampMs now_ms);
    void closeClient(size_t index);

    RobotServerConfig config_;
    SimulatedVehicleController vehicle_;
    SimulatedToolController tool_;
    TaskManager task_manager_;
    RssiLocalizer rssi_localizer_;
    PreflightGate preflight_gate_;

    int listen_fd_{-1};
    uint16_t bound_port_{0};
    std::atomic<bool> running_{false};
    std::vector<ClientConn> clients_;
    ActiveCaptureJob capture_job_{};
    ActiveRecordingJob recording_job_{};
    std::vector<std::pair<std::string, std::string>> completed_captures_;

    RobotPoseEstimate sim_pose_{};
    TimestampMs last_tick_ms_{0};
    TimestampMs last_rssi_poll_ms_{0};
    TimestampMs last_comms_ms_{0};
    bool client_ever_connected_{false};
    double battery_pct_{86.0};
};

} // namespace agroadas
