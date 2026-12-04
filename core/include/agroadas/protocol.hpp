#pragma once

#include "agroadas/task_manager.hpp"
#include "agroadas/types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace agroadas {

constexpr const char* PROTOCOL_VERSION = "1.0";

enum class AndroidCommandType {
    UNKNOWN = 0,
    HEARTBEAT = 1,
    STOP = 2,
    START_FOLLOW_ME = 3,
    START_COVERAGE = 4,
    PAUSE = 5,
    RESUME = 6,
    CANCEL = 7,
    AUTHORIZED_RESTART = 8,
    CAPTURE_IMAGE = 9,
    FETCH_IMAGE = 10,
    START_RECORDING = 11,
    STOP_RECORDING = 12
};

struct AndroidCommand {
    std::string version{PROTOCOL_VERSION};
    AndroidCommandType type{AndroidCommandType::UNKNOWN};
    TaskType task_type{TaskType::NONE};
    Polygon2D work_area{};
    std::string auth_key;
    std::string request_id;
    TimestampMs timestamp_ms{0};
};

// Serialize telemetry + world map summary to versioned JSON for Android client.
std::string serializeTelemetryJson(const SystemTelemetry& telemetry, const WorldModel& world);

// Parse an incoming versioned JSON command line from Android client.
bool parseAndroidCommandJson(const std::string& json_line, AndroidCommand& out_cmd, std::string& out_error);

// Compact checksummed ASCII frame for C++ Core <-> Microcontroller link:
// $AGRO,v1,<seq>,<linear_mmps>,<angular_mradps>,<tool_id>,<tool_engage>,<estop>*<XOR_HEX>\n
std::string encodeMcuCommandFrame(uint32_t seq,
                                  const VelocityCommand& vel,
                                  const ToolCommand& tool,
                                  bool emergency_stop);

bool verifyMcuFrameChecksum(const std::string& frame);

} // namespace agroadas
