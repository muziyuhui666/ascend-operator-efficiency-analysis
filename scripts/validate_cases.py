"""Portable arithmetic and rejection regressions. Stdlib only; never touches an NPU."""
import copy
import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
from calculate import calculate
from extract_duration import extract

ROOT = Path(__file__).resolve().parents[1]
CASES = {case["id"]: case for case in json.loads((ROOT / "assets/batch32-cases.json").read_text(encoding="utf-8"))["cases"]}


def clone(name):
    return copy.deepcopy(CASES[name])


class ArithmeticTests(unittest.TestCase):
    def test_known_integer_workloads(self):
        expected = {
            "gbsa_B32": (270204928, 3223584768),
            "li_B32": (268830720, 4294868992),
            "gmm1_B32": (226151424, 4194304000),
            "gmm2_B32": (115111424, 2097152000),
            "recurrent_B32": (127938752, None),
            "tgr_B32": (14868992, 844103680),
        }
        for name, (data, flops) in expected.items():
            with self.subTest(name=name):
                result = calculate(clone(name))
                self.assertEqual(result["logical_bytes"], data)
                self.assertEqual(result["effective_cube_flops"], flops)

    def test_gbsa_time_units_and_percent(self):
        result = calculate(clone("gbsa_B32"))
        self.assertAlmostEqual(result["theoretical_memory_us"], 193.00352)
        self.assertAlmostEqual(result["theoretical_cube_us"], 7.462001777777778)
        self.assertAlmostEqual(result["logical_MBU_pct"], 64.33450666666667)
        self.assertAlmostEqual(result["cube_MFU_pct"], 2.487333925925926)

    def test_no_invented_peaks_or_duration(self):
        case = clone("gbsa_B32")
        case.pop("hardware")
        result = calculate(case)
        self.assertIsNone(result["logical_MBU_pct"])
        self.assertIsNone(result["cube_MFU_pct"])
        self.assertGreater(result["effective_logical_GBps"], 0)
        case.pop("duration_us")
        result = calculate(case)
        self.assertEqual(result["logical_bytes"], 270204928)
        self.assertIsNone(result["effective_logical_GBps"])

    def test_over_100_is_retained(self):
        case = clone('gmm2_B32')
        case['duration_us'] = 60  # Explicit over-100% stress fixture
        result = calculate(case)
        self.assertGreater(result["logical_MBU_pct"], 100)
        self.assertTrue(any("exceeds100" in note for note in result["notes"]))

    def test_capacity_not_effective_rows(self):
        case = clone("gmm1_B32")
        baseline = calculate(case)
        case["params"]["capacity"] = 8000
        self.assertEqual(calculate(case)["logical_bytes"], baseline["logical_bytes"])
        case["params"]["counts"] = [10] * 64 + [0] * 64
        changed = calculate(case)
        self.assertEqual(changed["effective_cube_flops"], baseline["effective_cube_flops"])
        self.assertEqual(changed["logical_components_bytes"]["active_W_FP4"] * 2,
                         baseline["logical_components_bytes"]["active_W_FP4"])
        self.assertEqual(changed["logical_components_bytes"]["X_FP8"],
                         baseline["logical_components_bytes"]["X_FP8"])

    def test_glist_cumsum_matches_counts(self):
        case = clone("gmm1_B32")
        counts = case["params"].pop("counts")
        case["params"]["cumsum"] = [sum(counts[:i+1]) for i in range(len(counts))]
        self.assertEqual(calculate(case)["logical_bytes"], 226151424)

    def test_sparse_lengths_change_work_not_allocated_pool(self):
        case = clone("gbsa_B32")
        case["params"]["selected_lengths"][0] += 1
        result = calculate(case)
        self.assertEqual(result["logical_bytes"], 270204928 + 1024)
        self.assertEqual(result["effective_cube_flops"], 3223584768 + 12288)

    def test_state_dtype_only_changes_state_bytes(self):
        case = clone("recurrent_B32")
        base = calculate(case)
        case["params"]["state_bytes"] = 4
        changed = calculate(case)
        states = base["logical_components_bytes"]["initial_states"] + base["logical_components_bytes"]["per_token_states"]
        self.assertEqual(changed["logical_bytes"], base["logical_bytes"] + states)
        self.assertIsNone(changed["cube_MFU_pct"])

    def test_communication_payloads(self):
        expected = {"dispatch_B32":1267200,"combine_B32":2457600,
                    "allgather_B32":327680,"reducescatter_B32":327680}
        for name, data in expected.items():
            with self.subTest(name=name):
                result = calculate(clone(name))
                self.assertEqual(result["remote_payload"]["tx_bytes"], data)
                self.assertEqual(result["remote_payload"]["rx_bytes"], data)
                self.assertIsNone(result["logical_MBU_pct"])
                self.assertIsNone(result["cube_MFU_pct"])
                self.assertIsNone(result["communication_utilization_pct"])
                if name.startswith(("allgather", "reducescatter")):
                    self.assertEqual(result["algorithm_bytes"], 655360)

    def test_direction_and_self_exclusion(self):
        case = clone("dispatch_B32")
        case["params"]["route_slots"] = [[999,1,2,3],[4,999,0,0],[5,0,999,0],[6,0,0,999]]
        result = calculate(case)
        self.assertEqual(result["remote_payload"]["tx_bytes"], 6*2640)
        self.assertEqual(result["remote_payload"]["rx_bytes"], 15*2640)
        self.assertEqual(result["remote_payload"]["per_peer_tx_bytes"][0], 0)
        case["hardware"].update(communication_GBps=100, communication_evidence="synthetic unit test, not a machine specification")
        self.assertAlmostEqual(calculate(case)["theoretical_payload_us"], 0.1584)

    def test_invalid_contracts_rejected(self):
        bad = []
        def altered(name, mutate):
            case = clone(name); mutate(case); bad.append(case)
        altered("gmm1_B32", lambda c:c["params"].update(counts=[-1]))
        altered("gmm1_B32", lambda c:(c["params"].pop("counts"), c["params"].update(cumsum=[5,4])))
        altered("gmm1_B32", lambda c:c["params"].update(capacity=100))
        altered("gmm1_B32", lambda c:c["params"].update(N=1282))
        altered("gbsa_B32", lambda c:c.update(duration_us=float("nan")))
        altered("gbsa_B32", lambda c:c.update(engine="vector"))
        altered("gbsa_B32", lambda c:c.update(evidence=""))
        altered("gbsa_B32", lambda c:c["hardware"].pop("hbm_evidence"))
        altered("gbsa_B32", lambda c:c["hardware"].pop("cube_path"))
        altered("gbsa_B32", lambda c:c["measurement"].update(scope="CPU_event_interval"))
        altered("gbsa_B32", lambda c:c["params"].update(selected_lengths=[1]))
        altered("li_B32", lambda c:c["params"].update(request_k_lengths=[1]+[32768]*31))
        altered("recurrent_B32", lambda c:c["params"].update(state_writes_per_token=0))
        altered("dispatch_B32", lambda c:c["params"].update(route_slots=[[1,2],[3]]))
        altered("allgather_B32", lambda c:c["params"].update(tp=4))
        for i, case in enumerate(bad):
            with self.subTest(case=i):
                with self.assertRaises((ValueError,KeyError)):
                    calculate(case)

    def test_generic_explicit_io(self):
        case = {"id":"generic", "evidence":"synthetic formula test", "engine":"vector", "kind":"generic",
                "params":{"components":[{"name":"X","elements":1024,"bytes_per_element":2},
                                         {"name":"Y","bytes":2048}]}}
        self.assertEqual(calculate(case)["logical_bytes"], 4096)
        self.assertIsNone(calculate(case)["cube_MFU_pct"])
        case["engine"] = "communication"
        with self.assertRaises(ValueError): calculate(case)

    def test_extraction_preserves_rows_and_excludes_wait(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/"kernels.csv"
            with file.open("w",encoding="utf-8-sig",newline="") as handle:
                writer=csv.DictWriter(handle,fieldnames=["Name","Device_id","Input Shapes","Duration(us)","Wait Time(us)"])
                writer.writeheader()
                for duration in [1,2,3,10]:
                    writer.writerow({"Name":"GBSA", "Device_id":0, "Input Shapes":"128,12,256", "Duration(us)":duration,"Wait Time(us)":1000})
            result=extract(file,"GBSA")
            self.assertEqual(result["count"],4)
            self.assertEqual(result["pooled_summary"]["p50_us"],2.5)
            self.assertEqual(result["groups"][0]["samples"][0]["_csv_row"],2)
            with file.open("a",encoding="utf-8",newline="") as handle:
                csv.writer(handle).writerow(["GBSA",1,"256,12,256",200,1000])
            result=extract(file,"GBSA")
            self.assertIsNone(result["pooled_summary"])
            self.assertEqual(len(result["groups"]),2)
            self.assertEqual(result["count"],5)


if __name__ == "__main__":
    unittest.main(verbosity=2)

