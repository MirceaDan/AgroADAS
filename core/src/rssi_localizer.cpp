#include "agroadas/rssi_localizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <vector>

namespace agroadas {

namespace {

double computeMedian(std::vector<double> vals) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const size_t n = vals.size();
    if (n % 2 == 1) return vals[n / 2];
    return 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
}

double computeSampleVariance(const std::deque<double>& vals) {
    if (vals.size() < 2) return 0.0;
    double mean = 0.0;
    for (double v : vals) mean += v;
    mean /= static_cast<double>(vals.size());
    double sum_sq = 0.0;
    for (double v : vals) {
        const double d = v - mean;
        sum_sq += d * d;
    }
    return sum_sq / static_cast<double>(vals.size() - 1);
}

bool extractJsonNumber(const std::string& content, const std::string& key, double& out) {
    const std::string tok = "\"" + key + "\"";
    auto pos = content.find(tok);
    if (pos == std::string::npos) return false;
    pos = content.find(':', pos + tok.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < content.size() && (content[pos] == ' ' || content[pos] == '\t')) ++pos;
    size_t end = pos;
    while (end < content.size() &&
           (std::isdigit(static_cast<unsigned char>(content[end])) ||
            content[end] == '-' || content[end] == '+' || content[end] == '.' ||
            content[end] == 'e' || content[end] == 'E')) {
        ++end;
    }
    if (end == pos) return false;
    try {
        out = std::stod(content.substr(pos, end - pos));
        return std::isfinite(out);
    } catch (...) {
        return false;
    }
}

bool extractJsonBool(const std::string& content, const std::string& key, bool& out) {
    const std::string tok = "\"" + key + "\"";
    auto pos = content.find(tok);
    if (pos == std::string::npos) return false;
    pos = content.find(':', pos + tok.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < content.size() && (content[pos] == ' ' || content[pos] == '\t')) ++pos;
    if (content.compare(pos, 4, "true") == 0) {
        out = true;
        return true;
    }
    if (content.compare(pos, 5, "false") == 0) {
        out = false;
        return true;
    }
    return false;
}

} // namespace

RssiLocalizer::RssiLocalizer(RssiCalibrationConfig config) : config_(config) {
    if (config_.median_window_size == 0) config_.median_window_size = 1;
    if (config_.min_samples == 0) config_.min_samples = 1;
    if (config_.d0_m <= 0.0) config_.d0_m = 1.0;
    if (config_.path_loss_exponent <= 0.0) config_.path_loss_exponent = 2.0;
}

void RssiLocalizer::setConfig(const RssiCalibrationConfig& config) {
    config_ = config;
    if (config_.median_window_size == 0) config_.median_window_size = 1;
    if (config_.min_samples == 0) config_.min_samples = 1;
    if (config_.d0_m <= 0.0) config_.d0_m = 1.0;
    if (config_.path_loss_exponent <= 0.0) config_.path_loss_exponent = 2.0;
}

void RssiLocalizer::reset() {
    window_.clear();
    has_ema_ = false;
    ema_rssi_ = 0.0;
    has_last_raw_ = false;
    last_raw_rssi_ = 0.0;
    consecutive_jumps_ = 0;
    inconsistent_sequence_ = false;
    last_valid_ts_ms_ = 0;
    total_valid_samples_ = 0;
    last_error_.clear();
}

bool RssiLocalizer::loadCalibrationJson(const std::string& path, RssiCalibrationConfig& out_cfg) {
    std::ifstream in(path);
    if (!in.is_open()) return false;
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string content = ss.str();

    double p0 = out_cfg.p0_dbm;
    double n = out_cfg.path_loss_exponent;
    double d0 = out_cfg.d0_m;
    bool calibrated = out_cfg.calibrated;

    const bool got_p0 = extractJsonNumber(content, "p0_dbm", p0);
    const bool got_n = extractJsonNumber(content, "path_loss_exponent", n);
    extractJsonNumber(content, "d0_m", d0);
    extractJsonBool(content, "calibrated", calibrated);

    if (!got_p0 || !got_n || n <= 0.0 || d0 <= 0.0) {
        return false;
    }

    out_cfg.p0_dbm = p0;
    out_cfg.path_loss_exponent = n;
    out_cfg.d0_m = d0;
    out_cfg.calibrated = calibrated;
    return true;
}

void RssiLocalizer::ingestMeasurement(const RssiMeasurement& m) {
    if (!m.interface_name.empty()) {
        last_interface_ = m.interface_name;
    }
    if (!m.available) {
        last_error_ = m.error.empty() ? "RSSI measurement unavailable" : m.error;
        return;
    }
    if (!std::isfinite(m.rssi_dbm) ||
        m.rssi_dbm < config_.min_valid_rssi_dbm ||
        m.rssi_dbm > config_.max_valid_rssi_dbm) {
        last_error_ = "RSSI reading out of valid dBm bounds";
        inconsistent_sequence_ = true;
        return;
    }
    if (last_valid_ts_ms_ > 0 && m.timestamp_ms < last_valid_ts_ms_) {
        last_error_ = "Non-monotonic RSSI measurement timestamp";
        inconsistent_sequence_ = true;
        return;
    }

    // Detect abrupt inconsistent jumps (multipath glitch or spoofed/corrupted sample)
    if (has_last_raw_ && std::abs(m.rssi_dbm - last_raw_rssi_) > config_.max_step_jump_dbm) {
        ++consecutive_jumps_;
        if (consecutive_jumps_ >= config_.max_consecutive_jumps) {
            inconsistent_sequence_ = true;
            last_error_ = "Inconsistent RSSI jump sequence detected";
        }
        last_raw_rssi_ = m.rssi_dbm;
        return;
    }

    consecutive_jumps_ = 0;
    inconsistent_sequence_ = false;
    last_raw_rssi_ = m.rssi_dbm;
    has_last_raw_ = true;
    last_valid_ts_ms_ = m.timestamp_ms;
    last_error_.clear();

    window_.push_back(m.rssi_dbm);
    while (window_.size() > config_.median_window_size) {
        window_.pop_front();
    }
    ++total_valid_samples_;

    const double med = computeMedian(std::vector<double>(window_.begin(), window_.end()));
    if (!has_ema_) {
        ema_rssi_ = med;
        has_ema_ = true;
    } else {
        const double alpha = std::clamp(config_.ema_alpha, 0.05, 1.0);
        ema_rssi_ = alpha * med + (1.0 - alpha) * ema_rssi_;
    }
}

LocalizationResult RssiLocalizer::evaluate(TimestampMs now_ms, bool robot_connected) const {
    LocalizationResult res{};
    res.timestamp_ms = last_valid_ts_ms_;
    res.source = (total_valid_samples_ > 0) ? LocalizationSource::WIFI_RSSI : LocalizationSource::NONE;
    res.interface_name = last_interface_;
    res.calibrated = config_.calibrated;
    res.sample_count = window_.size();
    res.has_pose_2d = false; // Single-link RSSI NEVER fabricates a 2D pose

    if (!robot_connected) {
        res.status = LocalizationStatus::DISCONNECTED;
        res.reason = "ROBOT DISCONNECTED";
        return res;
    }

    if (total_valid_samples_ == 0 || window_.empty() || !has_ema_) {
        res.status = LocalizationStatus::UNAVAILABLE;
        res.reason = last_error_.empty() ? "WAITING FOR RSSI MEASUREMENTS" : last_error_;
        return res;
    }

    res.age_ms = (now_ms >= last_valid_ts_ms_) ? (now_ms - last_valid_ts_ms_) : 0;
    res.fresh = (res.age_ms <= config_.max_age_ms);
    res.filtered_rssi_dbm = ema_rssi_;
    res.rssi_variance_dbm2 = computeSampleVariance(window_);
    const double rssi_std = std::sqrt(std::max(0.0, res.rssi_variance_dbm2));

    if (!res.fresh) {
        res.status = LocalizationStatus::UNCERTAIN;
        res.reason = "RSSI measurements are stale";
        return res;
    }

    if (inconsistent_sequence_) {
        res.status = LocalizationStatus::UNCERTAIN;
        res.reason = last_error_.empty() ? "Inconsistent RSSI measurement sequence" : last_error_;
        return res;
    }

    if (!config_.calibrated) {
        res.status = LocalizationStatus::UNCERTAIN;
        res.reason = "RSSI path-loss model is not calibrated";
        return res;
    }

    if (window_.size() < config_.min_samples) {
        res.status = LocalizationStatus::UNCERTAIN;
        res.reason = "Insufficient RSSI samples for reliable distance estimate";
        return res;
    }

    // Log-distance path-loss inversion: d = d0 * 10^((P0 - RSSI) / (10 * n))
    const double exponent = (config_.p0_dbm - ema_rssi_) / (10.0 * config_.path_loss_exponent);
    const double dist_m = config_.d0_m * std::pow(10.0, exponent);
    // First-order uncertainty propagation: sigma_d = d * (ln(10) / (10 * n)) * sigma_rssi
    const double sigma_d = std::abs(dist_m) * (std::log(10.0) / (10.0 * config_.path_loss_exponent)) *
                           std::max(rssi_std, 0.5);

    res.measurement_valid = true;
    res.has_relative_distance = true;
    res.estimated_distance_m = dist_m;
    res.distance_uncertainty_m = sigma_d;

    // Confidence score [0..1] combining variance and propagated uncertainty
    const double std_factor = std::clamp(1.0 - (rssi_std / std::max(0.5, config_.max_rssi_std_dbm)), 0.0, 1.0);
    const double unc_factor = std::clamp(1.0 - (sigma_d / std::max(0.5, config_.max_distance_uncertainty_m)), 0.0, 1.0);
    res.confidence = std::clamp(0.5 * std_factor + 0.5 * unc_factor, 0.0, 1.0);

    if (rssi_std > config_.max_rssi_std_dbm || sigma_d > config_.max_distance_uncertainty_m) {
        res.status = LocalizationStatus::UNCERTAIN;
        res.reason = "RSSI noise/uncertainty exceeds configured threshold";
        return res;
    }

    res.status = LocalizationStatus::RELATIVE_DISTANCE_ONLY;
    res.reason = "Valid scalar RSSI distance only; 2D robot pose/bearing not observable from single RSSI link";
    return res;
}

RssiMeasurement RssiLocalizer::parseProcNetWireless(const std::string& content,
                                                    const std::string& interface_name,
                                                    TimestampMs now_ms) {
    RssiMeasurement m{};
    m.timestamp_ms = now_ms;
    m.interface_name = interface_name;
    m.source = "/proc/net/wireless";

    std::istringstream iss(content);
    std::string line;
    while (std::getline(iss, line)) {
        const auto colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string iface = line.substr(0, colon);
        // trim spaces
        iface.erase(0, iface.find_first_not_of(" \t"));
        const auto last_ns = iface.find_last_not_of(" \t");
        if (last_ns != std::string::npos) iface.erase(last_ns + 1);
        if (iface != interface_name) continue;

        std::istringstream cols(line.substr(colon + 1));
        std::string status_tok, link_tok, level_tok;
        if (!(cols >> status_tok >> link_tok >> level_tok)) break;
        if (!level_tok.empty() && level_tok.back() == '.') level_tok.pop_back();
        try {
            const double raw = std::stod(level_tok);
            const double dbm = (raw < 0.0) ? raw : (raw > 0.0 ? raw - 256.0 : 0.0);
            if (dbm == 0.0) {
                m.error = "Driver reported zero/invalid signal level in /proc/net/wireless";
                return m;
            }
            m.rssi_dbm = dbm;
            m.available = true;
            return m;
        } catch (...) {
            m.error = "Failed to parse signal level in /proc/net/wireless";
            return m;
        }
    }

    m.error = "Interface " + interface_name + " not found in /proc/net/wireless";
    return m;
}

RssiMeasurement RssiLocalizer::parseIwLinkOutput(const std::string& output,
                                                 const std::string& interface_name,
                                                 TimestampMs now_ms) {
    RssiMeasurement m{};
    m.timestamp_ms = now_ms;
    m.interface_name = interface_name;
    m.source = "iw";

    if (output.empty() || output.find("Not connected.") != std::string::npos) {
        m.error = "Wi-Fi interface is not connected to an access point/hotspot";
        return m;
    }

    const auto pos = output.find("signal:");
    if (pos == std::string::npos) {
        m.error = "RSSI signal field absent in `iw dev link` output";
        return m;
    }
    std::istringstream iss(output.substr(pos + 7));
    double dbm = 0.0;
    if (!(iss >> dbm) || !std::isfinite(dbm)) {
        m.error = "Failed to parse dBm value from `iw dev link` output";
        return m;
    }
    m.rssi_dbm = dbm;
    m.available = true;
    return m;
}

RssiMeasurement RssiLocalizer::readLinuxWifiRssi(const std::string& interface_name, TimestampMs now_ms) {
    // Fast, zero-fork path: /proc/net/wireless
    {
        std::ifstream proc_file("/proc/net/wireless");
        if (proc_file.is_open()) {
            std::ostringstream ss;
            ss << proc_file.rdbuf();
            RssiMeasurement m = parseProcNetWireless(ss.str(), interface_name, now_ms);
            if (m.available) return m;
        }
    }

    // Fallback: `iw dev <iface> link` (sanitized interface name only)
    for (char c : interface_name) {
        const bool ok = std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-' || c == '.';
        if (!ok) {
            RssiMeasurement invalid{};
            invalid.timestamp_ms = now_ms;
            invalid.interface_name = interface_name;
            invalid.error = "Invalid wireless interface name";
            return invalid;
        }
    }

    const std::string cmd = "iw dev " + interface_name + " link 2>/dev/null";
    FILE* pipe = ::popen(cmd.c_str(), "r");
    if (pipe) {
        std::string out;
        char buf[256];
        while (std::fgets(buf, sizeof(buf), pipe) != nullptr) {
            out += buf;
        }
        ::pclose(pipe);
        RssiMeasurement m = parseIwLinkOutput(out, interface_name, now_ms);
        if (m.available) return m;
        return m;
    }

    RssiMeasurement unavail{};
    unavail.timestamp_ms = now_ms;
    unavail.interface_name = interface_name;
    unavail.error = "Wi-Fi RSSI unavailable on interface " + interface_name;
    return unavail;
}

} // namespace agroadas
