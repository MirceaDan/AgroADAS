#pragma once

#include "agroadas/types.hpp"

#include <string>

namespace agroadas {

// Deterministic vehicle-control abstraction.
// No neural network or LLM is permitted to call this directly; commands must pass
// through TaskManager and SafetySupervisor.
class IVehicleController {
public:
    virtual ~IVehicleController() = default;
    virtual bool applyVelocityCommand(const VelocityCommand& cmd) = 0;
    virtual bool emergencyStop(TimestampMs now_ms) = 0;
    virtual VelocityCommand lastAppliedCommand() const = 0;
    virtual bool isStopped() const = 0;
};

// Tool-control abstraction acknowledging non-zero mechanical stopping time.
class IToolController {
public:
    virtual ~IToolController() = default;
    virtual bool applyToolCommand(const ToolCommand& cmd, TimestampMs now_ms) = 0;
    virtual bool requestSafeShutdown(TimestampMs now_ms) = 0;
    virtual void tick(TimestampMs now_ms) = 0;
    virtual ToolType attachedTool() const = 0;
    virtual ToolState state() const = 0;
    virtual int64_t stoppingTimeMs() const = 0;
};

// Reference deterministic software implementation for simulation & hardware-adapter base.
class SimulatedVehicleController : public IVehicleController {
public:
    explicit SimulatedVehicleController(double max_linear_mps = 1.5, double max_angular_radps = 1.2);
    bool applyVelocityCommand(const VelocityCommand& cmd) override;
    bool emergencyStop(TimestampMs now_ms) override;
    VelocityCommand lastAppliedCommand() const override { return last_cmd_; }
    bool isStopped() const override;

private:
    double max_linear_mps_;
    double max_angular_radps_;
    VelocityCommand last_cmd_{};
};

class SimulatedToolController : public IToolController {
public:
    SimulatedToolController(ToolType tool, int64_t mechanical_stopping_time_ms);
    bool applyToolCommand(const ToolCommand& cmd, TimestampMs now_ms) override;
    bool requestSafeShutdown(TimestampMs now_ms) override;
    void tick(TimestampMs now_ms) override;
    ToolType attachedTool() const override { return tool_; }
    ToolState state() const override { return state_; }
    int64_t stoppingTimeMs() const override { return stopping_time_ms_; }
    void injectFault();
    void clearFault();

private:
    ToolType tool_;
    int64_t stopping_time_ms_;
    ToolState state_{ToolState::SAFE_STOPPED};
    TimestampMs stop_initiated_ms_{0};
};

} // namespace agroadas
