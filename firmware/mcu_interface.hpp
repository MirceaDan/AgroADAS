#pragma once

#include <cstdint>

namespace agroadas_mcu {

// Microcontroller low-level command decoded from $AGRO,v1,...*CS frames.
struct McuActuatorCommand {
    uint32_t seq{0};
    int32_t linear_mmps{0};
    int32_t angular_mradps{0};
    uint8_t tool_id{0};
    bool tool_engage{false};
    bool host_estop{true};
    bool valid{false};
};

// Hardware-independent safety invariants enforced on the MCU:
// 1. Physical NC (normally-closed) E-STOP switch cuts motor & tool relay power directly
//    in hardware AND pulls the MCU E-STOP GPIO active.
// 2. If no valid checksummed host frame arrives within kHostWatchdogTimeoutMs, the MCU
//    zeros drive PWM and de-energizes the tool actuator regardless of Linux/Android state.
constexpr uint32_t kHostWatchdogTimeoutMs = 400;

struct McuSafetyOutput {
    int32_t motor_linear_mmps{0};
    int32_t motor_angular_mradps{0};
    bool tool_relay_energized{false};
    bool safe_state_active{true};
};

inline McuSafetyOutput evaluateMcuSafety(uint32_t now_ms,
                                         uint32_t last_valid_cmd_ms,
                                         bool physical_estop_active,
                                         const McuActuatorCommand& cmd) {
    McuSafetyOutput out{};
    const bool watchdog_expired = (now_ms - last_valid_cmd_ms) > kHostWatchdogTimeoutMs;
    if (physical_estop_active || watchdog_expired || !cmd.valid || cmd.host_estop) {
        out.motor_linear_mmps = 0;
        out.motor_angular_mradps = 0;
        out.tool_relay_energized = false;
        out.safe_state_active = true;
        return out;
    }
    out.motor_linear_mmps = cmd.linear_mmps;
    out.motor_angular_mradps = cmd.angular_mradps;
    out.tool_relay_energized = cmd.tool_engage;
    out.safe_state_active = false;
    return out;
}

} // namespace agroadas_mcu
