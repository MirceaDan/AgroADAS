import math
import pytest

from localization.rssi_ranging import (
    LabelledRssiSample,
    LogDistancePathLossModel,
    RssiDistanceEstimator,
    RssiEstimateStatus,
    RssiReading,
    RssiSampleLogger,
    ScalarKalmanFilter,
    SlidingMedianFilter,
    evaluate_ground_truth,
)
from localization.rssi_ranging.source import parse_iw_link_output, parse_proc_net_wireless


def test_parse_iw_and_proc_wireless():
    iw_out = (
        "Connected to aa:bb:cc:dd:ee:ff (on wlan0)\n"
        "\tSSID: AgroPhoneHotspot\n"
        "\tfreq: 2437\n"
        "\tsignal: -54 dBm\n"
        "\ttx bitrate: 72.2 MBit/s\n"
    )
    r = parse_iw_link_output(iw_out, "wlan0", timestamp_s=100.0)
    assert r.available is True
    assert r.rssi_dbm == -54.0
    assert r.ssid == "AgroPhoneHotspot"
    assert r.frequency_mhz == 2437
    assert r.tx_bitrate_mbps == pytest.approx(72.2)

    unavail = parse_iw_link_output("Not connected.\n", "wlan0", timestamp_s=101.0)
    assert unavail.available is False
    assert unavail.rssi_dbm is None

    proc_text = (
        "Inter-| sta-|   Quality        |   Discarded packets               | Missed | WE\n"
        " face | tus | link level noise |  nwid  crypt   frag  retry   misc | beacon | 22\n"
        " wlan0: 0000   58.  -52.  -256        0      0      0      0      0        0\n"
    )
    rp = parse_proc_net_wireless(proc_text, "wlan0", timestamp_s=102.0)
    assert rp.available is True
    assert rp.rssi_dbm == -52.0


def test_log_distance_calibration_and_round_trip(tmp_path):
    true_model = LogDistancePathLossModel(p0_dbm=-40.0, path_loss_exponent=2.4, d0_m=1.0)
    labelled = [(d, true_model.predict_rssi_dbm(d)) for d in [1.0, 2.0, 4.0, 8.0, 12.0]]
    fitted = LogDistancePathLossModel.fit(labelled, d0_m=1.0)
    assert fitted.p0_dbm == pytest.approx(-40.0, abs=1e-6)
    assert fitted.path_loss_exponent == pytest.approx(2.4, abs=1e-6)
    assert fitted.estimate_distance_m(true_model.predict_rssi_dbm(5.0)) == pytest.approx(5.0, abs=1e-6)

    model_path = tmp_path / "rssi_model.json"
    fitted.save_json(model_path)
    loaded = LogDistancePathLossModel.load_json(model_path)
    assert loaded.p0_dbm == pytest.approx(fitted.p0_dbm)
    assert loaded.path_loss_exponent == pytest.approx(fitted.path_loss_exponent)


def test_estimator_never_invents_rssi_and_reports_uncertainty(tmp_path):
    model = LogDistancePathLossModel(p0_dbm=-42.0, path_loss_exponent=2.2, d0_m=1.0)
    log_file = tmp_path / "rssi_raw.jsonl"
    est = RssiDistanceEstimator(
        model=model,
        rssi_filter=SlidingMedianFilter(window_size=5),
        min_samples=3,
        logger=RssiSampleLogger(log_file),
    )

    # Unavailable reading must never produce a distance
    r0 = est.ingest(RssiReading(timestamp_s=1.0, rssi_dbm=None, interface="wlan0", available=False, error="No Wi-Fi"))
    assert r0.status == RssiEstimateStatus.UNAVAILABLE
    assert r0.estimated_distance_m is None

    # First two valid samples -> INSUFFICIENT_SAMPLES
    for idx, val in enumerate([-48.0, -49.0], start=1):
        res = est.ingest(RssiReading(timestamp_s=1.0 + idx, rssi_dbm=val, interface="wlan0", available=True))
        assert res.status == RssiEstimateStatus.INSUFFICIENT_SAMPLES
        assert res.estimated_distance_m is None

    # Third sample + spike outlier -> sliding median suppresses outlier and reports distance + variance
    est.ingest(RssiReading(timestamp_s=4.0, rssi_dbm=-48.5, interface="wlan0", available=True))
    res = est.ingest(RssiReading(timestamp_s=5.0, rssi_dbm=-80.0, interface="wlan0", available=True))
    assert res.status == RssiEstimateStatus.ESTIMATED
    assert res.estimated_distance_m is not None
    assert res.estimated_distance_m < 3.0  # Outlier suppressed by median
    assert res.rssi_variance_dbm2 is not None and res.rssi_variance_dbm2 > 0.0
    assert res.distance_uncertainty_m is not None and res.distance_uncertainty_m > 0.0
    assert res.sample_count == 4
    assert len(est.raw_readings) == 5
    assert len(log_file.read_text(encoding="utf-8").splitlines()) == 5

    prox = est.evaluate_initial_proximity(expected_max_distance_m=3.0)
    assert prox.consistent_with_proximity is True


def test_ground_truth_evaluation_median_vs_kalman():
    model = LogDistancePathLossModel(p0_dbm=-40.0, path_loss_exponent=2.0, d0_m=1.0)
    samples = []
    # Synthetic deterministic noisy sequence around 2m and 6m with occasional multipath spikes
    offsets = [-1.0, 0.5, -0.5, 1.0, -12.0, 0.0, 0.5, -0.5, 0.2]
    for d in [2.0, 6.0]:
        base = model.predict_rssi_dbm(d)
        for off in offsets:
            samples.append(LabelledRssiSample(ground_truth_distance_m=d, rssi_dbm=base + off, orientation="portrait"))

    rep_med = evaluate_ground_truth(samples, model, lambda: SlidingMedianFilter(window_size=5))
    rep_kal = evaluate_ground_truth(samples, model, lambda: ScalarKalmanFilter(process_noise_q=0.1, measurement_noise_r=9.0))

    assert rep_med.sample_count == len(samples)
    assert rep_kal.sample_count == len(samples)
    assert rep_med.median_abs_error_m >= 0.0
    assert rep_med.p95_abs_error_m >= rep_med.p75_abs_error_m >= rep_med.p50_abs_error_m
    assert math.isfinite(rep_kal.mean_abs_error_m)
    assert rep_med.reference_ewsn2021_median_ae_m == pytest.approx(2.87)
