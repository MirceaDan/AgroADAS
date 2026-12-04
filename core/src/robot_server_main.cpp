#include "agroadas/tcp_server.hpp"

#include <csignal>
#include <cstdlib>
#include <iostream>
#include <string>

namespace {
agroadas::RobotTcpServer* g_server = nullptr;

void handleSignal(int) {
    if (g_server) {
        g_server->stop();
    }
}

void printUsage(const char* prog) {
    std::cout
        << "Usage: " << prog << " [options]\n"
        << "Options:\n"
        << "  --config <path>      Load network settings from JSON (default: config/network.json if present)\n"
        << "  --host <ip>          Bind IPv4 address (default: 0.0.0.0)\n"
        << "  --port <port>        TCP port (default: 8765, or AGROADAS_PORT env var; 0 = ephemeral)\n"
        << "  --tool <type>        Simulated attached tool: mower | plow | snow_plow (default: mower)\n"
        << "  --comms-timeout <ms> Comms watchdog timeout in ms (default: 2000)\n"
        << "  --rssi-interface <i> Linux Wi-Fi interface for RSSI polling (default: wlan0)\n"
        << "  --rssi-calibration <p> Path to calibrated log-distance JSON model\n"
        << "  --require-rssi-preflight Enforce RSSI/localization preflight gate on START_COVERAGE\n"
        << "  --max-approach-m <m> Max approach distance threshold in meters (default: 10.0)\n"
        << "  --capture-script <p> Path to capture.py script (default: scripts/capture.py)\n"
        << "  --capture-dir <dir>  Output directory for captured images/videos (default: data/captures)\n"
        << "  --capture-timeout-ms <ms> Capture subprocess timeout in ms (default: 15000)\n"
        << "  --no-require-comms   Disable comms loss watchdog (for headless local debugging)\n"
        << "  --help               Show this message\n";
}
} // namespace

int main(int argc, char** argv) {
    agroadas::RobotServerConfig cfg;

    // Load default config/network.json if present
    agroadas::RobotTcpServer::loadNetworkConfigFile("config/network.json", cfg);

    if (const char* env_port = std::getenv("AGROADAS_PORT")) {
        int p = std::atoi(env_port);
        if (p >= 0 && p <= 65535) cfg.port = static_cast<uint16_t>(p);
    }

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            printUsage(argv[0]);
            return 0;
        } else if (arg == "--config" && i + 1 < argc) {
            const std::string path = argv[++i];
            if (!agroadas::RobotTcpServer::loadNetworkConfigFile(path, cfg)) {
                std::cerr << "Warning: could not read config file: " << path << "\n";
            }
        } else if (arg == "--host" && i + 1 < argc) {
            cfg.bind_host = argv[++i];
        } else if (arg == "--port" && i + 1 < argc) {
            int p = std::atoi(argv[++i]);
            if (p < 0 || p > 65535) {
                std::cerr << "Invalid port: " << p << "\n";
                return 2;
            }
            cfg.port = static_cast<uint16_t>(p);
        } else if (arg == "--tool" && i + 1 < argc) {
            std::string t = argv[++i];
            if (t == "mower") cfg.attached_tool = agroadas::ToolType::MOWER;
            else if (t == "plow") cfg.attached_tool = agroadas::ToolType::PLOW;
            else if (t == "snow_plow") cfg.attached_tool = agroadas::ToolType::SNOW_PLOW;
            else {
                std::cerr << "Unknown tool: " << t << " (expected mower|plow|snow_plow)\n";
                return 2;
            }
        } else if (arg == "--comms-timeout" && i + 1 < argc) {
            cfg.safety_cfg.comms_timeout_ms = std::atoll(argv[++i]);
        } else if (arg == "--rssi-interface" && i + 1 < argc) {
            cfg.rssi_interface = argv[++i];
        } else if (arg == "--rssi-calibration" && i + 1 < argc) {
            const std::string cal_path = argv[++i];
            if (!agroadas::RssiLocalizer::loadCalibrationJson(cal_path, cfg.rssi_cfg)) {
                std::cerr << "Warning: could not load RSSI calibration JSON: " << cal_path << "\n";
            }
        } else if (arg == "--require-rssi-preflight") {
            cfg.require_rssi_preflight = true;
        } else if (arg == "--max-approach-m" && i + 1 < argc) {
            cfg.preflight_cfg.max_approach_distance_m = std::atof(argv[++i]);
        } else if (arg == "--capture-script" && i + 1 < argc) {
            cfg.capture_script_path = argv[++i];
        } else if (arg == "--capture-dir" && i + 1 < argc) {
            cfg.capture_output_dir = argv[++i];
        } else if (arg == "--capture-timeout-ms" && i + 1 < argc) {
            cfg.capture_timeout_ms = std::atoi(argv[++i]);
        } else if (arg == "--no-require-comms") {
            cfg.require_comms = false;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            printUsage(argv[0]);
            return 2;
        }
    }

    agroadas::RobotTcpServer server(cfg);
    g_server = &server;
    std::signal(SIGINT, handleSignal);
    std::signal(SIGTERM, handleSignal);

    std::string err;
    if (!server.start(err)) {
        std::cerr << "Failed to start AgroADAS robot server: " << err << "\n";
        return 1;
    }

    std::cout << "READY port=" << server.boundPort() << std::endl;
    server.run();
    return 0;
}
