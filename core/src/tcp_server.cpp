#include "agroadas/tcp_server.hpp"
#include "agroadas/logger.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sstream>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

namespace agroadas {

namespace {

std::string escapeJsonStr(const std::string& in) {
    std::ostringstream oss;
    for (char c : in) {
        if (c == '"') oss << "\\\"";
        else if (c == '\\') oss << "\\\\";
        else if (c == '\n') oss << "\\n";
        else oss << c;
    }
    return oss.str();
}

std::string buildAckJson(const std::string& command, bool ok, const std::string& error, TimestampMs now_ms,
                         const std::string& request_id = "", const std::string& status = "") {
    std::ostringstream oss;
    oss << "{\"protocol_version\":\"" << PROTOCOL_VERSION << "\","
        << "\"type\":\"" << (ok ? "ack" : "error") << "\","
        << "\"command\":\"" << escapeJsonStr(command) << "\",";
    if (!request_id.empty()) {
        oss << "\"request_id\":\"" << escapeJsonStr(request_id) << "\",";
    }
    if (!status.empty()) {
        oss << "\"status\":\"" << escapeJsonStr(status) << "\",";
    }
    oss << "\"ok\":" << (ok ? "true" : "false") << ","
        << "\"error\":\"" << escapeJsonStr(error) << "\","
        << "\"timestamp_ms\":" << now_ms << "}\n";
    return oss.str();
}

std::string buildCaptureResultJson(const std::string& request_id, const std::string& status, bool ok,
                                   const std::string& image_path, const std::string& error,
                                   int exit_code, TimestampMs now_ms) {
    std::ostringstream oss;
    oss << "{\"protocol_version\":\"" << PROTOCOL_VERSION << "\","
        << "\"type\":\"capture_result\","
        << "\"command\":\"CAPTURE_IMAGE\","
        << "\"request_id\":\"" << escapeJsonStr(request_id) << "\","
        << "\"status\":\"" << escapeJsonStr(status) << "\","
        << "\"ok\":" << (ok ? "true" : "false") << ","
        << "\"image_path\":\"" << escapeJsonStr(image_path) << "\","
        << "\"error\":\"" << escapeJsonStr(error) << "\","
        << "\"exit_code\":" << exit_code << ","
        << "\"timestamp_ms\":" << now_ms << "}\n";
    return oss.str();
}

std::string base64Encode(const std::string& bytes) {
    static constexpr char kTable[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((bytes.size() + 2) / 3) * 4);
    size_t i = 0;
    while (i + 3 <= bytes.size()) {
        uint32_t v = (static_cast<uint32_t>(static_cast<unsigned char>(bytes[i])) << 16) |
                     (static_cast<uint32_t>(static_cast<unsigned char>(bytes[i + 1])) << 8) |
                     static_cast<uint32_t>(static_cast<unsigned char>(bytes[i + 2]));
        out.push_back(kTable[(v >> 18) & 0x3F]);
        out.push_back(kTable[(v >> 12) & 0x3F]);
        out.push_back(kTable[(v >> 6) & 0x3F]);
        out.push_back(kTable[v & 0x3F]);
        i += 3;
    }
    if (i < bytes.size()) {
        uint32_t v = static_cast<uint32_t>(static_cast<unsigned char>(bytes[i])) << 16;
        if (i + 1 < bytes.size()) {
            v |= static_cast<uint32_t>(static_cast<unsigned char>(bytes[i + 1])) << 8;
        }
        out.push_back(kTable[(v >> 18) & 0x3F]);
        out.push_back(kTable[(v >> 12) & 0x3F]);
        out.push_back((i + 1 < bytes.size()) ? kTable[(v >> 6) & 0x3F] : '=');
        out.push_back('=');
    }
    return out;
}

std::string buildImageDataJson(const std::string& request_id, const std::string& status, bool ok,
                               const std::string& image_path, const std::string& mime_type,
                               size_t size_bytes, const std::string& image_base64,
                               const std::string& error, TimestampMs now_ms) {
    std::ostringstream oss;
    oss << "{\"protocol_version\":\"" << PROTOCOL_VERSION << "\","
        << "\"type\":\"image_data\","
        << "\"command\":\"FETCH_IMAGE\","
        << "\"request_id\":\"" << escapeJsonStr(request_id) << "\","
        << "\"status\":\"" << escapeJsonStr(status) << "\","
        << "\"ok\":" << (ok ? "true" : "false") << ","
        << "\"mime_type\":\"" << escapeJsonStr(mime_type) << "\","
        << "\"size_bytes\":" << size_bytes << ","
        << "\"image_path\":\"" << escapeJsonStr(image_path) << "\","
        << "\"image_base64\":\"" << image_base64 << "\","
        << "\"error\":\"" << escapeJsonStr(error) << "\","
        << "\"timestamp_ms\":" << now_ms << "}\n";
    return oss.str();
}

constexpr size_t kMaxFetchImageBytes = 4 * 1024 * 1024; // 4 MiB safety bound

std::string trimLine(std::string s) {
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ' || s.back() == '\t')) {
        s.pop_back();
    }
    size_t start = 0;
    while (start < s.size() && (s[start] == ' ' || s[start] == '\t' || s[start] == '\n' || s[start] == '\r')) {
        ++start;
    }
    return s.substr(start);
}

std::string extractKeyValueLine(const std::string& stdout_text, const std::string& prefix) {
    std::istringstream iss(stdout_text);
    std::string line;
    std::string last_match;
    while (std::getline(iss, line)) {
        line = trimLine(line);
        if (line.rfind(prefix, 0) == 0) {
            last_match = trimLine(line.substr(prefix.size()));
        }
    }
    return last_match;
}

std::string extractCapturedPath(const std::string& stdout_text) {
    return extractKeyValueLine(stdout_text, "CAPTURED_PATH=");
}

std::string extractBaseFilename(const std::string& path) {
    const auto slash = path.find_last_of("/\\");
    return (slash == std::string::npos) ? path : path.substr(slash + 1);
}

std::string buildRecordingResultJson(const std::string& request_id, const std::string& status, bool ok,
                                     const std::string& video_path, double duration_s,
                                     uint64_t size_bytes, const std::string& error,
                                     int exit_code, TimestampMs now_ms) {
    std::ostringstream oss;
    oss << "{\"protocol_version\":\"" << PROTOCOL_VERSION << "\","
        << "\"type\":\"recording_result\","
        << "\"command\":\"RECORDING\","
        << "\"request_id\":\"" << escapeJsonStr(request_id) << "\","
        << "\"status\":\"" << escapeJsonStr(status) << "\","
        << "\"ok\":" << (ok ? "true" : "false") << ","
        << "\"filename\":\"" << escapeJsonStr(extractBaseFilename(video_path)) << "\","
        << "\"video_path\":\"" << escapeJsonStr(video_path) << "\","
        << "\"storage_location\":\"raspberry_pi\","
        << "\"duration_s\":" << duration_s << ","
        << "\"size_bytes\":" << size_bytes << ","
        << "\"error\":\"" << escapeJsonStr(error) << "\","
        << "\"exit_code\":" << exit_code << ","
        << "\"timestamp_ms\":" << now_ms << "}\n";
    return oss.str();
}

bool setNonBlocking(int fd) {
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags < 0) return false;
    return fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}

std::string commandTypeName(AndroidCommandType type) {
    switch (type) {
        case AndroidCommandType::HEARTBEAT: return "HEARTBEAT";
        case AndroidCommandType::STOP: return "STOP";
        case AndroidCommandType::START_FOLLOW_ME: return "START_FOLLOW_ME";
        case AndroidCommandType::START_COVERAGE: return "START_COVERAGE";
        case AndroidCommandType::PAUSE: return "PAUSE";
        case AndroidCommandType::RESUME: return "RESUME";
        case AndroidCommandType::CANCEL: return "CANCEL";
        case AndroidCommandType::AUTHORIZED_RESTART: return "AUTHORIZED_RESTART";
        case AndroidCommandType::CAPTURE_IMAGE: return "CAPTURE_IMAGE";
        case AndroidCommandType::FETCH_IMAGE: return "FETCH_IMAGE";
        case AndroidCommandType::START_RECORDING: return "START_RECORDING";
        case AndroidCommandType::STOP_RECORDING: return "STOP_RECORDING";
        default: return "UNKNOWN";
    }
}

CoverageTaskConfig configForTask(TaskType task) {
    switch (task) {
        case TaskType::PLOWING: return CoverageTaskConfig::PlowingDefault();
        case TaskType::MOWING: return CoverageTaskConfig::MowingDefault();
        case TaskType::SNOW_REMOVAL: return CoverageTaskConfig::SnowRemovalDefault();
        default: return CoverageTaskConfig::MowingDefault();
    }
}

} // namespace

RobotTcpServer::RobotTcpServer(RobotServerConfig config)
    : config_(std::move(config)),
      vehicle_(1.2, 1.0),
      tool_(config_.attached_tool, 300),
      task_manager_(vehicle_, tool_, config_.safety_cfg, config_.follow_cfg),
      rssi_localizer_(config_.rssi_cfg),
      preflight_gate_(config_.preflight_cfg) {
    sim_pose_.pose = {0.5, 0.5, 0.0};
    sim_pose_.scale_mode = ScaleMode::METRIC;
    sim_pose_.valid = true;
}

RobotTcpServer::~RobotTcpServer() {
    stop();
}

TimestampMs RobotTcpServer::monotonicNowMs() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

bool RobotTcpServer::loadNetworkConfigFile(const std::string& path, RobotServerConfig& cfg) {
    std::ifstream in(path);
    if (!in.is_open()) return false;
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string content = ss.str();

    auto findStr = [&](const std::string& key, std::string& out) {
        const std::string tok = "\"" + key + "\"";
        auto pos = content.find(tok);
        if (pos == std::string::npos) return false;
        pos = content.find(':', pos + tok.size());
        if (pos == std::string::npos) return false;
        auto q1 = content.find('"', pos + 1);
        if (q1 == std::string::npos) return false;
        auto q2 = content.find('"', q1 + 1);
        if (q2 == std::string::npos) return false;
        out = content.substr(q1 + 1, q2 - q1 - 1);
        return true;
    };
    auto findInt = [&](const std::string& key, int& out) {
        const std::string tok = "\"" + key + "\"";
        auto pos = content.find(tok);
        if (pos == std::string::npos) return false;
        pos = content.find(':', pos + tok.size());
        if (pos == std::string::npos) return false;
        ++pos;
        while (pos < content.size() && (content[pos] == ' ' || content[pos] == '\t')) ++pos;
        size_t end = pos;
        while (end < content.size() && std::isdigit(static_cast<unsigned char>(content[end]))) ++end;
        if (end == pos) return false;
        out = std::stoi(content.substr(pos, end - pos));
        return true;
    };

    std::string host;
    if (findStr("bind_host", host) && !host.empty()) {
        cfg.bind_host = host;
    }
    int port = 0;
    if (findInt("port", port) && port >= 0 && port <= 65535) {
        cfg.port = static_cast<uint16_t>(port);
    }
    int comms_timeout = 0;
    if (findInt("comms_timeout_ms", comms_timeout) && comms_timeout > 0) {
        cfg.safety_cfg.comms_timeout_ms = comms_timeout;
    }
    int rate_hz = 0;
    if (findInt("telemetry_rate_hz", rate_hz) && rate_hz > 0 && rate_hz <= 50) {
        cfg.telemetry_period_ms = 1000 / rate_hz;
    }
    return true;
}

bool RobotTcpServer::start(std::string& out_error) {
    if (running_.load()) return true;

    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) {
        out_error = std::string("socket() failed: ") + std::strerror(errno);
        return false;
    }

    int opt = 1;
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    if (!setNonBlocking(listen_fd_)) {
        out_error = "Failed to set non-blocking listen socket";
        ::close(listen_fd_);
        listen_fd_ = -1;
        return false;
    }

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(config_.port);
    if (config_.bind_host.empty() || config_.bind_host == "0.0.0.0") {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (::inet_pton(AF_INET, config_.bind_host.c_str(), &addr.sin_addr) != 1) {
        out_error = "Invalid bind_host IPv4 address: " + config_.bind_host;
        ::close(listen_fd_);
        listen_fd_ = -1;
        return false;
    }

    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        out_error = std::string("bind() failed on ") + config_.bind_host + ":" +
                    std::to_string(config_.port) + ": " + std::strerror(errno);
        ::close(listen_fd_);
        listen_fd_ = -1;
        return false;
    }

    if (::listen(listen_fd_, 8) < 0) {
        out_error = std::string("listen() failed: ") + std::strerror(errno);
        ::close(listen_fd_);
        listen_fd_ = -1;
        return false;
    }

    sockaddr_in bound{};
    socklen_t len = sizeof(bound);
    if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&bound), &len) == 0) {
        bound_port_ = ntohs(bound.sin_port);
    } else {
        bound_port_ = config_.port;
    }

    const TimestampMs now_ms = monotonicNowMs();
    last_tick_ms_ = now_ms;
    sim_pose_.timestamp_ms = now_ms;
    running_.store(true);

    // Prime TaskManager with initial healthy simulated sensors so telemetry is valid immediately
    stepControlLoop(now_ms);

    Logger::instance().log(LogLevel::INFO, "RobotTcpServer",
                           "Listening on " + config_.bind_host + ":" + std::to_string(bound_port_) +
                           " (protocol v" + PROTOCOL_VERSION + ", tool=" + to_string(config_.attached_tool) + ")");
    return true;
}

void RobotTcpServer::stop() {
    if (!running_.exchange(false) && listen_fd_ < 0) {
        return;
    }
    cleanupCaptureJob(true);
    cleanupRecordingJob(true);
    const TimestampMs now_ms = monotonicNowMs();
    task_manager_.immediateStop(StopSource::ANDROID_STOP, now_ms, "RobotTcpServer shutdown");

    for (auto& c : clients_) {
        if (c.fd >= 0) ::close(c.fd);
    }
    clients_.clear();

    if (listen_fd_ >= 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
}

size_t RobotTcpServer::connectedClientCount() const {
    return clients_.size();
}

bool RobotTcpServer::sendAll(int fd, const std::string& data) {
    size_t sent = 0;
    while (sent < data.size()) {
        ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, MSG_NOSIGNAL);
        if (n > 0) {
            sent += static_cast<size_t>(n);
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            pollfd pfd{fd, POLLOUT, 0};
            int prc = ::poll(&pfd, 1, 200);
            if (prc <= 0) return false;
        } else {
            return false;
        }
    }
    return true;
}

void RobotTcpServer::closeClient(size_t index) {
    if (index >= clients_.size()) return;
    if (clients_[index].fd >= 0) {
        ::close(clients_[index].fd);
    }
    clients_.erase(clients_.begin() + static_cast<std::ptrdiff_t>(index));
    Logger::instance().log(LogLevel::INFO, "RobotTcpServer",
                           "Client disconnected (active clients=" + std::to_string(clients_.size()) + ")");
}

void RobotTcpServer::acceptPendingClients(TimestampMs now_ms) {
    while (true) {
        sockaddr_in peer{};
        socklen_t peer_len = sizeof(peer);
        int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&peer), &peer_len);
        if (cfd < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) break;
            break;
        }

        int one = 1;
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        setNonBlocking(cfd);

        ClientConn conn;
        conn.fd = cfd;
        conn.last_rx_ms = now_ms;
        clients_.push_back(std::move(conn));
        last_comms_ms_ = now_ms;
        client_ever_connected_ = true;

        char ip_buf[INET_ADDRSTRLEN] = {};
        ::inet_ntop(AF_INET, &peer.sin_addr, ip_buf, sizeof(ip_buf));
        Logger::instance().log(LogLevel::INFO, "RobotTcpServer",
                               std::string("Client connected from ") + ip_buf + ":" +
                               std::to_string(ntohs(peer.sin_port)));

        // Immediately send current telemetry snapshot so UI populates without waiting 100 ms
        const std::string line = serializeTelemetryJson(task_manager_.telemetry(now_ms),
                                                        task_manager_.worldModel()) + "\n";
        sendAll(cfd, line);
    }
}

void RobotTcpServer::handleCommandLine(ClientConn& client, const std::string& line, TimestampMs now_ms) {
    if (line.empty()) return;

    client.last_rx_ms = now_ms;
    last_comms_ms_ = now_ms;

    AndroidCommand cmd;
    std::string err;
    if (!parseAndroidCommandJson(line, cmd, err)) {
        sendAll(client.fd, buildAckJson("INVALID", false, err, now_ms));
        return;
    }

    const std::string cmd_name = commandTypeName(cmd.type);
    bool ok = true;

    switch (cmd.type) {
        case AndroidCommandType::HEARTBEAT:
            ok = true;
            break;

        case AndroidCommandType::STOP:
            // High-priority immediate STOP path
            task_manager_.immediateStop(StopSource::ANDROID_STOP, now_ms, "Android immediate STOP received");
            ok = true;
            sendAll(client.fd, buildAckJson(cmd_name, true, "", now_ms));
            broadcastTelemetry(now_ms);
            return;

        case AndroidCommandType::START_FOLLOW_ME:
            ok = task_manager_.selectAndStartFollowMe(now_ms, err);
            break;

        case AndroidCommandType::START_COVERAGE: {
            auto cov_cfg = configForTask(cmd.task_type);
            if (config_.require_rssi_preflight) {
                PreflightInput p_in{};
                p_in.robot_connected = !clients_.empty();
                p_in.stop_latched = task_manager_.safety().isStopLatched();
                p_in.fault_active = task_manager_.safety().isFaultActive();
                p_in.localization = rssi_localizer_.evaluate(now_ms, p_in.robot_connected);
                p_in.work_area = cmd.work_area;
                p_in.coverage_config = cov_cfg;
                p_in.obstacle_map_verified = false;
                const PreflightReport report = preflight_gate_.evaluate(p_in);
                if (!report.authorized_to_start) {
                    ok = false;
                    err = report.status_banner + ": " + report.detail;
                    break;
                }
            }
            ok = task_manager_.selectAndStartCoverageTask(cmd.task_type, cmd.work_area, cov_cfg, now_ms, err);
            break;
        }

        case AndroidCommandType::PAUSE:
            ok = task_manager_.pauseTask(now_ms);
            if (!ok) err = "No active task to pause";
            break;

        case AndroidCommandType::RESUME:
            ok = task_manager_.resumeTask(now_ms, err);
            break;

        case AndroidCommandType::CANCEL:
            ok = task_manager_.cancelTask(now_ms);
            break;

        case AndroidCommandType::AUTHORIZED_RESTART:
            // Refresh simulated sensors right before restart preflight check
            stepControlLoop(now_ms);
            ok = task_manager_.requestAuthorizedRestart(cmd.auth_key, now_ms, err);
            break;

        case AndroidCommandType::CAPTURE_IMAGE:
            ok = startCaptureJob(cmd.request_id, now_ms, err);
            sendAll(client.fd, buildAckJson(cmd_name, ok, err, now_ms, cmd.request_id,
                                            ok ? "ACCEPTED" : "REJECTED"));
            return;

        case AndroidCommandType::FETCH_IMAGE:
            handleFetchImage(client, cmd.request_id, now_ms);
            return;

        case AndroidCommandType::START_RECORDING:
            ok = startRecordingJob(cmd.request_id, now_ms, err);
            sendAll(client.fd, buildAckJson(cmd_name, ok, err, now_ms, cmd.request_id,
                                            ok ? "RECORDING_STARTED" : "REJECTED"));
            return;

        case AndroidCommandType::STOP_RECORDING: {
            std::string active_req_id = cmd.request_id;
            ok = requestStopRecordingJob(now_ms, active_req_id, err);
            sendAll(client.fd, buildAckJson(cmd_name, ok, err, now_ms, active_req_id,
                                            ok ? "STOPPING" : "REJECTED"));
            return;
        }

        default:
            ok = false;
            err = "Unsupported command";
            break;
    }

    sendAll(client.fd, buildAckJson(cmd_name, ok, err, now_ms));
    if (ok && cmd.type != AndroidCommandType::HEARTBEAT) {
        broadcastTelemetry(now_ms);
    }
}

void RobotTcpServer::broadcastRawLine(const std::string& line) {
    if (clients_.empty()) return;
    for (size_t i = 0; i < clients_.size(); ) {
        if (!sendAll(clients_[i].fd, line)) {
            closeClient(i);
        } else {
            ++i;
        }
    }
}

void RobotTcpServer::handleFetchImage(ClientConn& client, const std::string& request_id, TimestampMs now_ms) {
    std::string found_path;
    for (auto it = completed_captures_.rbegin(); it != completed_captures_.rend(); ++it) {
        if (it->first == request_id) {
            found_path = it->second;
            break;
        }
    }
    if (found_path.empty()) {
        sendAll(client.fd, buildImageDataJson(
            request_id, "FAILED", false, "", "", 0, "",
            "No captured image found for request_id: " + request_id, now_ms));
        return;
    }

    struct stat st{};
    if (::stat(found_path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
        sendAll(client.fd, buildImageDataJson(
            request_id, "FAILED", false, found_path, "", 0, "",
            "Captured image file no longer accessible on disk", now_ms));
        return;
    }
    if (st.st_size <= 0 || static_cast<size_t>(st.st_size) > kMaxFetchImageBytes) {
        sendAll(client.fd, buildImageDataJson(
            request_id, "FAILED", false, found_path, "", 0, "",
            "Captured image size out of allowed transfer bounds", now_ms));
        return;
    }

    std::ifstream in(found_path, std::ios::binary);
    if (!in.is_open()) {
        sendAll(client.fd, buildImageDataJson(
            request_id, "FAILED", false, found_path, "", 0, "",
            "Unable to open captured image file", now_ms));
        return;
    }
    std::string raw(static_cast<size_t>(st.st_size), '\0');
    in.read(raw.data(), st.st_size);
    if (!in) {
        sendAll(client.fd, buildImageDataJson(
            request_id, "FAILED", false, found_path, "", 0, "",
            "Failed reading captured image bytes", now_ms));
        return;
    }

    const std::string b64 = base64Encode(raw);
    const std::string mime = (found_path.size() >= 4 &&
                              found_path.substr(found_path.size() - 4) == ".png")
                                 ? "image/png"
                                 : "image/jpeg";
    sendAll(client.fd, buildImageDataJson(
        request_id, "IMAGE_RETRIEVED", true, found_path, mime, raw.size(), b64, "", now_ms));
}

bool RobotTcpServer::startCaptureJob(const std::string& request_id, TimestampMs now_ms, std::string& out_error) {
    if (capture_job_.active) {
        out_error = "Capture already in progress";
        return false;
    }

    struct stat st{};
    if (::stat(config_.capture_script_path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
        out_error = "Capture script not found: " + config_.capture_script_path;
        return false;
    }

    int out_pipe[2] = {-1, -1};
    int err_pipe[2] = {-1, -1};
    if (::pipe(out_pipe) != 0) {
        out_error = std::string("pipe(stdout) failed: ") + std::strerror(errno);
        return false;
    }
    if (::pipe(err_pipe) != 0) {
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        out_error = std::string("pipe(stderr) failed: ") + std::strerror(errno);
        return false;
    }

    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        ::close(err_pipe[0]);
        ::close(err_pipe[1]);
        out_error = std::string("fork() failed: ") + std::strerror(errno);
        return false;
    }

    if (pid == 0) {
        // Child process: safe execvp with fixed argument array (no shell interpolation)
        ::dup2(out_pipe[1], STDOUT_FILENO);
        ::dup2(err_pipe[1], STDERR_FILENO);
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        ::close(err_pipe[0]);
        ::close(err_pipe[1]);

        std::vector<std::string> args = {
            config_.capture_python_bin,
            config_.capture_script_path,
            "--once",
            "--no-startup-delay",
            "--skip-daylight-check",
            "--output-dir",
            config_.capture_output_dir
        };
        std::vector<char*> argv;
        argv.reserve(args.size() + 1);
        for (auto& s : args) argv.push_back(s.data());
        argv.push_back(nullptr);

        ::execvp(argv[0], argv.data());
        const char* msg = "execvp failed for capture script\n";
        (void)::write(STDERR_FILENO, msg, std::strlen(msg));
        ::_exit(127);
    }

    ::close(out_pipe[1]);
    ::close(err_pipe[1]);
    setNonBlocking(out_pipe[0]);
    setNonBlocking(err_pipe[0]);

    capture_job_.active = true;
    capture_job_.pid = static_cast<int>(pid);
    capture_job_.stdout_fd = out_pipe[0];
    capture_job_.stderr_fd = err_pipe[0];
    capture_job_.request_id = request_id;
    capture_job_.started_ms = now_ms;
    capture_job_.stdout_buf.clear();
    capture_job_.stderr_buf.clear();

    Logger::instance().log(LogLevel::INFO, "RobotTcpServer",
                           "Started async CAPTURE_IMAGE job request_id=" + request_id +
                           " pid=" + std::to_string(pid));
    return true;
}

void RobotTcpServer::cleanupCaptureJob(bool force_kill) {
    if (!capture_job_.active) return;
    if (force_kill && capture_job_.pid > 0) {
        ::kill(capture_job_.pid, SIGKILL);
        int status = 0;
        ::waitpid(capture_job_.pid, &status, 0);
    }
    if (capture_job_.stdout_fd >= 0) ::close(capture_job_.stdout_fd);
    if (capture_job_.stderr_fd >= 0) ::close(capture_job_.stderr_fd);
    capture_job_ = ActiveCaptureJob{};
}

void RobotTcpServer::pollCaptureJob(TimestampMs now_ms) {
    if (!capture_job_.active) return;

    auto drainPipe = [](int fd, std::string& target) {
        if (fd < 0) return;
        char buf[1024];
        while (true) {
            ssize_t n = ::read(fd, buf, sizeof(buf));
            if (n > 0) {
                if (target.size() < 16384) {
                    target.append(buf, static_cast<size_t>(n));
                }
            } else {
                break;
            }
        }
    };

    drainPipe(capture_job_.stdout_fd, capture_job_.stdout_buf);
    drainPipe(capture_job_.stderr_fd, capture_job_.stderr_buf);

    int status = 0;
    pid_t res = ::waitpid(capture_job_.pid, &status, WNOHANG);
    if (res == capture_job_.pid) {
        drainPipe(capture_job_.stdout_fd, capture_job_.stdout_buf);
        drainPipe(capture_job_.stderr_fd, capture_job_.stderr_buf);

        int exit_code = -1;
        if (WIFEXITED(status)) {
            exit_code = WEXITSTATUS(status);
        } else if (WIFSIGNALED(status)) {
            exit_code = 128 + WTERMSIG(status);
        }

        const std::string req_id = capture_job_.request_id;
        const std::string captured_path = extractCapturedPath(capture_job_.stdout_buf);
        const std::string stderr_msg = trimLine(capture_job_.stderr_buf);
        cleanupCaptureJob(false);

        if (exit_code == 0 && !captured_path.empty()) {
            completed_captures_.push_back({req_id, captured_path});
            if (completed_captures_.size() > 16) {
                completed_captures_.erase(completed_captures_.begin());
            }
            broadcastRawLine(buildCaptureResultJson(req_id, "SUCCEEDED", true, captured_path, "", 0, now_ms));
        } else {
            std::string err = !stderr_msg.empty()
                                  ? stderr_msg
                                  : (exit_code == 0 ? "Capture script exited 0 without CAPTURED_PATH"
                                                    : ("Capture script failed with exit code " + std::to_string(exit_code)));
            broadcastRawLine(buildCaptureResultJson(req_id, "FAILED", false, captured_path, err, exit_code, now_ms));
        }
        return;
    }

    if (config_.capture_timeout_ms > 0 && (now_ms - capture_job_.started_ms) >= config_.capture_timeout_ms) {
        const std::string req_id = capture_job_.request_id;
        Logger::instance().log(LogLevel::WARN, "RobotTcpServer",
                               "CAPTURE_IMAGE timed out after " + std::to_string(config_.capture_timeout_ms) +
                               " ms (request_id=" + req_id + ")");
        cleanupCaptureJob(true);
        broadcastRawLine(buildCaptureResultJson(
            req_id, "TIMEOUT", false, "",
            "Capture timed out after " + std::to_string(config_.capture_timeout_ms) + " ms",
            -1, now_ms));
    }
}

bool RobotTcpServer::startRecordingJob(const std::string& request_id, TimestampMs now_ms, std::string& out_error) {
    if (recording_job_.active) {
        out_error = "Video recording already in progress";
        return false;
    }
    if (capture_job_.active) {
        out_error = "Camera busy with active still capture";
        return false;
    }

    struct stat st{};
    if (::stat(config_.capture_script_path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
        out_error = "Capture script not found: " + config_.capture_script_path;
        return false;
    }

    int out_pipe[2] = {-1, -1};
    int err_pipe[2] = {-1, -1};
    if (::pipe(out_pipe) != 0) {
        out_error = std::string("pipe(stdout) failed: ") + std::strerror(errno);
        return false;
    }
    if (::pipe(err_pipe) != 0) {
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        out_error = std::string("pipe(stderr) failed: ") + std::strerror(errno);
        return false;
    }

    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        ::close(err_pipe[0]);
        ::close(err_pipe[1]);
        out_error = std::string("fork() failed: ") + std::strerror(errno);
        return false;
    }

    if (pid == 0) {
        ::dup2(out_pipe[1], STDOUT_FILENO);
        ::dup2(err_pipe[1], STDERR_FILENO);
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        ::close(err_pipe[0]);
        ::close(err_pipe[1]);

        std::vector<std::string> args = {
            config_.capture_python_bin,
            config_.capture_script_path,
            "--record-video",
            "--output-dir",
            config_.capture_output_dir
        };
        std::vector<char*> argv;
        argv.reserve(args.size() + 1);
        for (auto& s : args) argv.push_back(s.data());
        argv.push_back(nullptr);

        ::execvp(argv[0], argv.data());
        const char* msg = "execvp failed for video recording script\n";
        (void)::write(STDERR_FILENO, msg, std::strlen(msg));
        ::_exit(127);
    }

    ::close(out_pipe[1]);
    ::close(err_pipe[1]);
    setNonBlocking(out_pipe[0]);
    setNonBlocking(err_pipe[0]);

    recording_job_.active = true;
    recording_job_.stop_requested = false;
    recording_job_.pid = static_cast<int>(pid);
    recording_job_.stdout_fd = out_pipe[0];
    recording_job_.stderr_fd = err_pipe[0];
    recording_job_.request_id = request_id;
    recording_job_.started_ms = now_ms;
    recording_job_.stop_requested_ms = 0;
    recording_job_.stdout_buf.clear();
    recording_job_.stderr_buf.clear();

    Logger::instance().log(LogLevel::INFO, "RobotTcpServer",
                           "Started async video recording request_id=" + request_id +
                           " pid=" + std::to_string(pid) + " dir=" + config_.capture_output_dir);
    return true;
}

bool RobotTcpServer::requestStopRecordingJob(TimestampMs now_ms, std::string& out_request_id, std::string& out_error) {
    if (!recording_job_.active) {
        out_error = "No active video recording to stop";
        return false;
    }
    out_request_id = recording_job_.request_id;
    if (!recording_job_.stop_requested) {
        recording_job_.stop_requested = true;
        recording_job_.stop_requested_ms = now_ms;
        if (recording_job_.pid > 0) {
            ::kill(recording_job_.pid, SIGTERM);
        }
        Logger::instance().log(LogLevel::INFO, "RobotTcpServer",
                               "Requested graceful stop (SIGTERM) for recording request_id=" + out_request_id);
    }
    return true;
}

void RobotTcpServer::cleanupRecordingJob(bool force_kill) {
    if (!recording_job_.active) return;
    if (force_kill && recording_job_.pid > 0) {
        ::kill(recording_job_.pid, SIGKILL);
        int status = 0;
        ::waitpid(recording_job_.pid, &status, 0);
    }
    if (recording_job_.stdout_fd >= 0) ::close(recording_job_.stdout_fd);
    if (recording_job_.stderr_fd >= 0) ::close(recording_job_.stderr_fd);
    recording_job_ = ActiveRecordingJob{};
}

void RobotTcpServer::pollRecordingJob(TimestampMs now_ms) {
    if (!recording_job_.active) return;

    auto drainPipe = [](int fd, std::string& target) {
        if (fd < 0) return;
        char buf[1024];
        while (true) {
            ssize_t n = ::read(fd, buf, sizeof(buf));
            if (n > 0) {
                if (target.size() < 16384) {
                    target.append(buf, static_cast<size_t>(n));
                }
            } else {
                break;
            }
        }
    };

    drainPipe(recording_job_.stdout_fd, recording_job_.stdout_buf);
    drainPipe(recording_job_.stderr_fd, recording_job_.stderr_buf);

    int status = 0;
    pid_t res = ::waitpid(recording_job_.pid, &status, WNOHANG);
    if (res == recording_job_.pid) {
        drainPipe(recording_job_.stdout_fd, recording_job_.stdout_buf);
        drainPipe(recording_job_.stderr_fd, recording_job_.stderr_buf);

        int exit_code = -1;
        if (WIFEXITED(status)) {
            exit_code = WEXITSTATUS(status);
        } else if (WIFSIGNALED(status)) {
            exit_code = 128 + WTERMSIG(status);
        }

        const std::string req_id = recording_job_.request_id;
        const std::string video_path = extractKeyValueLine(recording_job_.stdout_buf, "RECORDING_PATH=");
        const std::string dur_str = extractKeyValueLine(recording_job_.stdout_buf, "RECORDING_DURATION_S=");
        const std::string stderr_msg = trimLine(recording_job_.stderr_buf);
        double duration_s = std::max(0.0, static_cast<double>(now_ms - recording_job_.started_ms) / 1000.0);
        if (!dur_str.empty()) {
            try {
                duration_s = std::stod(dur_str);
            } catch (...) {
            }
        }
        cleanupRecordingJob(false);

        struct stat file_st{};
        const bool file_valid = !video_path.empty() &&
                                ::stat(video_path.c_str(), &file_st) == 0 &&
                                S_ISREG(file_st.st_mode) &&
                                file_st.st_size > 0;

        if (exit_code == 0 && file_valid) {
            broadcastRawLine(buildRecordingResultJson(
                req_id, "RECORDING_SAVED", true, video_path, duration_s,
                static_cast<uint64_t>(file_st.st_size), "", 0, now_ms));
        } else {
            std::string err = !stderr_msg.empty()
                                  ? stderr_msg
                                  : (!file_valid ? "Recording completed without a valid non-empty video file"
                                                 : ("Recording script failed with exit code " + std::to_string(exit_code)));
            broadcastRawLine(buildRecordingResultJson(
                req_id, "RECORDING_FAILED", false, video_path, duration_s,
                file_valid ? static_cast<uint64_t>(file_st.st_size) : 0, err, exit_code, now_ms));
        }
        return;
    }

    if (recording_job_.stop_requested &&
        config_.recording_stop_timeout_ms > 0 &&
        (now_ms - recording_job_.stop_requested_ms) >= config_.recording_stop_timeout_ms) {
        const std::string req_id = recording_job_.request_id;
        const double duration_s = std::max(0.0, static_cast<double>(now_ms - recording_job_.started_ms) / 1000.0);
        Logger::instance().log(LogLevel::WARN, "RobotTcpServer",
                               "Recording stop timed out; force-killing process for request_id=" + req_id);
        cleanupRecordingJob(true);
        broadcastRawLine(buildRecordingResultJson(
            req_id, "RECORDING_FAILED", false, "", duration_s, 0,
            "Recording process did not exit cleanly after stop request", -1, now_ms));
    }
}

void RobotTcpServer::readFromClients(TimestampMs now_ms) {
    char buf[4096];
    for (size_t i = 0; i < clients_.size(); ) {
        bool disconnected = false;
        while (true) {
            ssize_t n = ::recv(clients_[i].fd, buf, sizeof(buf), 0);
            if (n > 0) {
                clients_[i].read_buffer.append(buf, static_cast<size_t>(n));
                if (clients_[i].read_buffer.size() > 65536) {
                    sendAll(clients_[i].fd, buildAckJson("INVALID", false, "Line length exceeded 64KB", now_ms));
                    disconnected = true;
                    break;
                }
            } else if (n == 0) {
                disconnected = true;
                break;
            } else {
                if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                if (errno == EINTR) continue;
                disconnected = true;
                break;
            }
        }

        if (!disconnected) {
            auto& rb = clients_[i].read_buffer;
            size_t nl = std::string::npos;
            while ((nl = rb.find('\n')) != std::string::npos) {
                std::string line = rb.substr(0, nl);
                rb.erase(0, nl + 1);
                if (!line.empty() && line.back() == '\r') line.pop_back();
                handleCommandLine(clients_[i], line, now_ms);
            }
        }

        if (disconnected) {
            closeClient(i);
        } else {
            ++i;
        }
    }
}

void RobotTcpServer::stepControlLoop(TimestampMs now_ms) {
    const double dt_s = (last_tick_ms_ > 0 && now_ms > last_tick_ms_)
                            ? static_cast<double>(now_ms - last_tick_ms_) / 1000.0
                            : 0.1;

    SensorSnapshot sensors{};
    sensors.camera.valid = true;
    sensors.camera.timestamp_ms = now_ms;
    sensors.camera.width = 640;
    sensors.camera.height = 480;
    sensors.wheel_odom.valid = true;
    sensors.wheel_odom.timestamp_ms = now_ms;
    sensors.imu.valid = true;
    sensors.imu.timestamp_ms = now_ms;
    sensors.battery = BatteryState{24.6, battery_pct_, false, true, now_ms};
    sensors.hardware_estop_engaged = false;
    sensors.mcu_heartbeat_ms = now_ms;

    PerceptionBundle perception{};
    perception.timestamp_ms = now_ms;
    perception.valid = true;
    perception.obstacles = {Obstacle2D{{7.5, 6.2}, 0.45, 0.95, now_ms}};

    sim_pose_.timestamp_ms = now_ms;
    sim_pose_.scale_mode = ScaleMode::METRIC;
    sim_pose_.valid = true;

    const bool comms_req = config_.require_comms &&
                           (client_ever_connected_ || task_manager_.taskState() == TaskState::ACTIVE);

    if (last_rssi_poll_ms_ == 0 || (now_ms - last_rssi_poll_ms_) >= config_.rssi_poll_period_ms) {
        last_rssi_poll_ms_ = now_ms;
        if (!config_.rssi_interface.empty()) {
            RssiMeasurement m = RssiLocalizer::readLinuxWifiRssi(config_.rssi_interface, now_ms);
            rssi_localizer_.ingestMeasurement(m);
        }
    }
    task_manager_.setLocalizationResult(rssi_localizer_.evaluate(now_ms, !clients_.empty()));

    task_manager_.step(now_ms, sensors, sim_pose_, perception, last_comms_ms_, comms_req);

    const VelocityCommand vel = vehicle_.lastAppliedCommand();
    if (task_manager_.taskState() == TaskState::ACTIVE && !vehicle_.isStopped()) {
        sim_pose_.pose.x += vel.linear_mps * std::cos(sim_pose_.pose.yaw) * dt_s;
        sim_pose_.pose.y += vel.linear_mps * std::sin(sim_pose_.pose.yaw) * dt_s;
        sim_pose_.pose.yaw += vel.angular_radps * dt_s;
        battery_pct_ = std::max(15.0, battery_pct_ - 0.005 * dt_s);
    }
}

void RobotTcpServer::broadcastTelemetry(TimestampMs now_ms) {
    if (clients_.empty()) return;
    const std::string line = serializeTelemetryJson(task_manager_.telemetry(now_ms),
                                                    task_manager_.worldModel()) + "\n";
    for (size_t i = 0; i < clients_.size(); ) {
        if (!sendAll(clients_[i].fd, line)) {
            closeClient(i);
        } else {
            ++i;
        }
    }
}

void RobotTcpServer::pollOnce(int timeout_ms) {
    if (!running_.load() || listen_fd_ < 0) return;

    std::vector<pollfd> fds;
    fds.reserve(1 + clients_.size());
    fds.push_back(pollfd{listen_fd_, POLLIN, 0});
    for (const auto& c : clients_) {
        fds.push_back(pollfd{c.fd, POLLIN, 0});
    }

    int rc = ::poll(fds.data(), fds.size(), timeout_ms);
    const TimestampMs now_ms = monotonicNowMs();

    if (rc > 0) {
        if (fds[0].revents & POLLIN) {
            acceptPendingClients(now_ms);
        }
        readFromClients(now_ms);
    }

    pollCaptureJob(now_ms);
    pollRecordingJob(now_ms);

    if (now_ms - last_tick_ms_ >= config_.telemetry_period_ms) {
        stepControlLoop(now_ms);
        broadcastTelemetry(now_ms);
        last_tick_ms_ = now_ms;
    }
}

void RobotTcpServer::run() {
    while (running_.load()) {
        pollOnce(20);
    }
}

} // namespace agroadas
