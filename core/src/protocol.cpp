#include "agroadas/protocol.hpp"

#include <cmath>
#include <iomanip>
#include <sstream>

namespace agroadas {

namespace {

std::string escapeJson(const std::string& in) {
    std::ostringstream oss;
    for (char c : in) {
        if (c == '"') oss << "\\\"";
        else if (c == '\\') oss << "\\\\";
        else if (c == '\n') oss << "\\n";
        else oss << c;
    }
    return oss.str();
}

bool extractStringField(const std::string& json, const std::string& key, std::string& out) {
    const std::string token = "\"" + key + "\"";
    auto pos = json.find(token);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + token.size());
    if (pos == std::string::npos) return false;
    auto q1 = json.find('"', pos + 1);
    if (q1 == std::string::npos) return false;
    auto q2 = json.find('"', q1 + 1);
    if (q2 == std::string::npos) return false;
    out = json.substr(q1 + 1, q2 - q1 - 1);
    return true;
}

bool extractInt64Field(const std::string& json, const std::string& key, int64_t& out) {
    const std::string token = "\"" + key + "\"";
    auto pos = json.find(token);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + token.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t')) ++pos;
    size_t end = pos;
    if (end < json.size() && json[end] == '-') ++end;
    while (end < json.size() && std::isdigit(static_cast<unsigned char>(json[end]))) ++end;
    if (end == pos) return false;
    out = std::stoll(json.substr(pos, end - pos));
    return true;
}

void extractPolygon(const std::string& json, Polygon2D& out_poly) {
    out_poly.vertices.clear();
    const std::string key = "\"work_area\"";
    auto pos = json.find(key);
    if (pos == std::string::npos) return;
    auto start = json.find('[', pos);
    if (start == std::string::npos) return;

    size_t cursor = start + 1;
    while (cursor < json.size()) {
        auto pair_open = json.find('[', cursor);
        auto arr_close = json.find(']', cursor);
        if (pair_open == std::string::npos || pair_open > arr_close) break;
        auto comma = json.find(',', pair_open);
        auto pair_close = json.find(']', pair_open);
        if (comma == std::string::npos || pair_close == std::string::npos || comma > pair_close) break;
        double x = std::stod(json.substr(pair_open + 1, comma - pair_open - 1));
        double y = std::stod(json.substr(comma + 1, pair_close - comma - 1));
        out_poly.vertices.push_back({x, y});
        cursor = pair_close + 1;
    }
}

uint8_t xorChecksum(const std::string& payload) {
    uint8_t cs = 0;
    for (char c : payload) {
        cs ^= static_cast<uint8_t>(c);
    }
    return cs;
}

} // namespace

std::string serializeTelemetryJson(const SystemTelemetry& t, const WorldModel& world) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3);
    oss << "{"
        << "\"protocol_version\":\"" << PROTOCOL_VERSION << "\","
        << "\"timestamp_ms\":" << t.timestamp_ms << ","
        << "\"task\":\"" << to_string(t.active_task) << "\","
        << "\"state\":\"" << to_string(t.task_state) << "\","
        << "\"pose\":{\"x\":" << t.pose.pose.x
        << ",\"y\":" << t.pose.pose.y
        << ",\"yaw\":" << t.pose.pose.yaw
        << ",\"scale_mode\":\"" << to_string(t.pose.scale_mode) << "\""
        << ",\"valid\":" << (t.pose.valid ? "true" : "false") << "},"
        << "\"localization\":{\"source\":\"" << to_string(t.localization.source) << "\","
        << "\"status\":\"" << to_string(t.localization.status) << "\","
        << "\"valid\":" << (t.localization.measurement_valid ? "true" : "false") << ","
        << "\"fresh\":" << (t.localization.fresh ? "true" : "false") << ","
        << "\"age_ms\":" << t.localization.age_ms << ","
        << "\"calibrated\":" << (t.localization.calibrated ? "true" : "false") << ","
        << "\"has_distance\":" << (t.localization.has_relative_distance ? "true" : "false") << ","
        << "\"distance_m\":" << t.localization.estimated_distance_m << ","
        << "\"distance_uncertainty_m\":" << t.localization.distance_uncertainty_m << ","
        << "\"has_pose_2d\":" << (t.localization.has_pose_2d ? "true" : "false") << ","
        << "\"confidence\":" << t.localization.confidence << ","
        << "\"filtered_rssi_dbm\":" << t.localization.filtered_rssi_dbm << ","
        << "\"sample_count\":" << t.localization.sample_count << ","
        << "\"interface\":\"" << escapeJson(t.localization.interface_name) << "\","
        << "\"reason\":\"" << escapeJson(t.localization.reason) << "\"},"
        << "\"velocity\":{\"linear_mps\":" << t.commanded_velocity.linear_mps
        << ",\"angular_radps\":" << t.commanded_velocity.angular_radps << "},"
        << "\"tool\":{\"type\":\"" << to_string(t.attached_tool) << "\","
        << "\"state\":\"" << to_string(t.tool_state) << "\"},"
        << "\"battery\":{\"percent\":" << t.battery.percentage
        << ",\"voltage_v\":" << t.battery.voltage_v
        << ",\"valid\":" << (t.battery.valid ? "true" : "false") << "},"
        << "\"safety\":{\"stop_latched\":" << (t.safety.stop_latched ? "true" : "false")
        << ",\"fault_active\":" << (t.safety.fault_active ? "true" : "false")
        << ",\"stop_source\":\"" << to_string(t.safety.last_stop_source) << "\""
        << ",\"fault_code\":\"" << to_string(t.safety.active_fault) << "\""
        << ",\"detail\":\"" << escapeJson(t.safety.detail) << "\"},"
        << "\"work_progress\":{\"percent\":" << t.work_progress_percent
        << ",\"completed_waypoints\":" << t.completed_waypoints
        << ",\"total_waypoints\":" << t.total_waypoints << "},"
        << "\"obstacles\":[";

    const auto& obs = world.latestPerception().obstacles;
    for (size_t i = 0; i < obs.size(); ++i) {
        if (i > 0) oss << ",";
        oss << "{\"x\":" << obs[i].position.x
            << ",\"y\":" << obs[i].position.y
            << ",\"r\":" << obs[i].radius_m << "}";
    }
    oss << "],\"planned_route\":[";
    const auto& route = world.workProgress().planned_route;
    for (size_t i = 0; i < route.size(); ++i) {
        if (i > 0) oss << ",";
        oss << "[" << route[i].x << "," << route[i].y << "]";
    }
    oss << "]}";
    return oss.str();
}

bool parseAndroidCommandJson(const std::string& json_line, AndroidCommand& out_cmd, std::string& out_error) {
    out_cmd = {};
    std::string version;
    if (!extractStringField(json_line, "protocol_version", version)) {
        out_error = "Missing protocol_version";
        return false;
    }
    if (version != PROTOCOL_VERSION) {
        out_error = "Unsupported protocol_version: " + version;
        return false;
    }
    out_cmd.version = version;

    std::string cmd;
    if (!extractStringField(json_line, "command", cmd)) {
        out_error = "Missing command field";
        return false;
    }

    extractInt64Field(json_line, "timestamp_ms", out_cmd.timestamp_ms);

    if (cmd == "HEARTBEAT") {
        out_cmd.type = AndroidCommandType::HEARTBEAT;
    } else if (cmd == "STOP") {
        out_cmd.type = AndroidCommandType::STOP;
    } else if (cmd == "START_FOLLOW_ME") {
        out_cmd.type = AndroidCommandType::START_FOLLOW_ME;
        out_cmd.task_type = TaskType::FOLLOW_ME;
    } else if (cmd == "START_COVERAGE") {
        out_cmd.type = AndroidCommandType::START_COVERAGE;
        std::string task;
        if (!extractStringField(json_line, "task", task)) {
            out_error = "START_COVERAGE requires task field";
            return false;
        }
        if (task == "PLOWING") out_cmd.task_type = TaskType::PLOWING;
        else if (task == "MOWING") out_cmd.task_type = TaskType::MOWING;
        else if (task == "SNOW_REMOVAL") out_cmd.task_type = TaskType::SNOW_REMOVAL;
        else {
            out_error = "Unknown coverage task: " + task;
            return false;
        }
        extractPolygon(json_line, out_cmd.work_area);
    } else if (cmd == "PAUSE") {
        out_cmd.type = AndroidCommandType::PAUSE;
    } else if (cmd == "RESUME") {
        out_cmd.type = AndroidCommandType::RESUME;
    } else if (cmd == "CANCEL") {
        out_cmd.type = AndroidCommandType::CANCEL;
    } else if (cmd == "AUTHORIZED_RESTART") {
        out_cmd.type = AndroidCommandType::AUTHORIZED_RESTART;
        extractStringField(json_line, "auth_key", out_cmd.auth_key);
    } else if (cmd == "CAPTURE_IMAGE" || cmd == "FETCH_IMAGE" || cmd == "START_RECORDING") {
        out_cmd.type = (cmd == "CAPTURE_IMAGE")
                           ? AndroidCommandType::CAPTURE_IMAGE
                           : ((cmd == "FETCH_IMAGE") ? AndroidCommandType::FETCH_IMAGE
                                                     : AndroidCommandType::START_RECORDING);
        if (!extractStringField(json_line, "request_id", out_cmd.request_id) ||
            out_cmd.request_id.empty() || out_cmd.request_id.size() > 64) {
            out_error = cmd + " requires valid request_id (1-64 chars)";
            return false;
        }
        for (char c : out_cmd.request_id) {
            const bool ok = std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_';
            if (!ok) {
                out_error = cmd + " request_id contains invalid characters";
                return false;
            }
        }
    } else if (cmd == "STOP_RECORDING") {
        out_cmd.type = AndroidCommandType::STOP_RECORDING;
        extractStringField(json_line, "request_id", out_cmd.request_id);
        if (out_cmd.request_id.size() > 64) {
            out_error = "STOP_RECORDING request_id too long";
            return false;
        }
        for (char c : out_cmd.request_id) {
            const bool ok = std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_';
            if (!ok) {
                out_error = "STOP_RECORDING request_id contains invalid characters";
                return false;
            }
        }
    } else {
        out_error = "Unknown command: " + cmd;
        return false;
    }

    return true;
}

std::string encodeMcuCommandFrame(uint32_t seq,
                                  const VelocityCommand& vel,
                                  const ToolCommand& tool,
                                  bool emergency_stop) {
    const int lin_mmps = static_cast<int>(std::lround(vel.linear_mps * 1000.0));
    const int ang_mradps = static_cast<int>(std::lround(vel.angular_radps * 1000.0));
    std::ostringstream payload;
    payload << "AGRO,v1," << seq << "," << lin_mmps << "," << ang_mradps << ","
            << static_cast<int>(tool.tool) << "," << (tool.engage && !emergency_stop ? 1 : 0) << ","
            << (emergency_stop ? 1 : 0);
    const std::string p = payload.str();
    const uint8_t cs = xorChecksum(p);
    std::ostringstream frame;
    frame << "$" << p << "*" << std::uppercase << std::hex << std::setw(2) << std::setfill('0')
          << static_cast<int>(cs) << "\n";
    return frame.str();
}

bool verifyMcuFrameChecksum(const std::string& frame) {
    if (frame.size() < 5 || frame[0] != '$') return false;
    auto star = frame.rfind('*');
    if (star == std::string::npos || star + 3 > frame.size()) return false;
    const std::string payload = frame.substr(1, star - 1);
    const std::string hex_str = frame.substr(star + 1, 2);
    unsigned int expected = 0;
    std::istringstream iss(hex_str);
    iss >> std::hex >> expected;
    if (iss.fail()) return false;
    return xorChecksum(payload) == static_cast<uint8_t>(expected);
}

} // namespace agroadas
