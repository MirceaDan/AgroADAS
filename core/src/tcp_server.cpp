#include "agroadas/tcp_server.hpp"
#include "agroadas/logger.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sstream>
#include <sys/socket.h>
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

std::string buildAckJson(const std::string& command, bool ok, const std::string& error, TimestampMs now_ms) {
    std::ostringstream oss;
    oss << "{\"protocol_version\":\"" << PROTOCOL_VERSION << "\","
        << "\"type\":\"" << (ok ? "ack" : "error") << "\","
        << "\"command\":\"" << escapeJsonStr(command) << "\","
        << "\"ok\":" << (ok ? "true" : "false") << ","
        << "\"error\":\"" << escapeJsonStr(error) << "\","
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
      task_manager_(vehicle_, tool_, config_.safety_cfg, config_.follow_cfg) {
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
        } else if (n < 0 && (errno == EINTR)) {
            continue;
        } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            return false;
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
