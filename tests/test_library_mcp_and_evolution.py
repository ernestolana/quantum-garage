"""Verification tests for v0.2 upgrades:
1. Importable Python library ergonomics (`build_hamiltonian_subroutine`, `simulate_hamiltonian`, `py.typed`).
2. Model Context Protocol (MCP) server (`TQGToolServer` & `stdio` JSON-RPC 2.0 framing).
3. Symbolic parameterized `QuantumIRCircuit` compilation & `.bind_parameters()` across Qiskit & Cirq.
4. Native Cirq synthesis engine (`source_language='cirq'`) & bidirectional `cirq_to_ir` -> Qiskit bridge.
5. Coherent Oblivious Amplitude Amplification (`subroutine.amplify()`).
6. SDK-agnostic IR-level Zero-Noise Extrapolation (`zne_enabled=True`) on both Qiskit and Cirq.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
import cirq
import numpy as np

import tqg
from tqg.mcp_server import TQGToolServer, serve_stdio


def test_python_library_ergonomic_api_and_py_typed() -> None:
    py_typed = Path(tqg.__file__).resolve().parent / "py.typed"
    assert py_typed.exists()

    ham = tqg.transverse_field_ising(3, j_coupling=0.9, h_field=0.45)
    sub = tqg.build_hamiltonian_subroutine(ham, time=0.6, method="commuting_trotter", suzuki_order=2)
    assert sub.num_qubits == 3

    res = tqg.simulate_hamiltonian(
        ham,
        time=0.6,
        initial_state="101",
        observables=[{"ZII": 1.0}, {"ZZI": 1.0}],
        error_budget=1e-5,
    )
    assert res.fidelity_vs_exact > 1.0 - 1e-8
    assert len(res.expectation_values) == 2


def test_symbolic_parameterized_ir_and_fast_binding_qiskit_and_cirq() -> None:
    ham = tqg.PauliHamiltonian.from_pauli_strings({"II": -0.3, "ZZ": 0.8, "XI": 0.4})

    for src_lang in ("qiskit", "cirq"):
        param_sub = tqg.build_hamiltonian_subroutine(
            ham,
            time="2 * t",
            source_language=src_lang,
            method="suzuki_trotter",
            suzuki_order=2,
            trotter_steps=3,
        )
        assert param_sub.ir.is_parameterized
        assert param_sub.free_parameters == ("t",)

        # Export unbound template to OpenQASM 3.0 and parameterized Qiskit / Cirq circuits
        qasm3_txt = param_sub.to_language("openqasm3")
        assert "input" in qasm3_txt and "t" in qasm3_txt
        assert len(param_sub.to_qiskit_circuit().parameters) == 1
        assert cirq.is_parameterized(param_sub.to_cirq_circuit())

        # Bind t = 0.35 (so 2*t = 0.7) without recompiling and match concrete t = 0.7 unitary!
        bound_sub = param_sub.bind_parameters({"t": 0.35})
        assert not bound_sub.ir.is_parameterized

        concrete_sub = tqg.build_hamiltonian_subroutine(
            ham,
            time=0.7,
            source_language=src_lang,
            method="suzuki_trotter",
            suzuki_order=2,
            trotter_steps=3,
        )
        assert np.allclose(bound_sub.to_unitary("big"), concrete_sub.to_unitary("big"), atol=1e-11)


def test_native_cirq_engine_and_bidirectional_cirq_to_qiskit_bridge() -> None:
    ham = tqg.heisenberg_xyz(3, jx=0.8, jy=0.5, jz=1.1, hz=0.3)

    for method in ("lie_trotter", "suzuki_trotter", "commuting_trotter", "exact_matrix"):
        sub_cirq = tqg.build_hamiltonian_subroutine(
            ham,
            time=0.65,
            source_language="cirq",
            target_language="qiskit",
            method=method,
            suzuki_order=2,
            error_budget=1e-4,
        )
        assert sub_cirq.source_language == "cirq"
        # Verify Cirq-synthesized subroutine exported into Qiskit matches exact exp(-iHt)!
        qc = sub_cirq.to_qiskit_circuit()
        assert qc.num_qubits == 3

        res_qiskit = tqg.ExecutionEngine().execute(
            sub_cirq,
            tqg.TQGConfig(
                language=tqg.LanguageConfig(source_language="cirq", target_language="qiskit"),
                parameters={"hamiltonian": ham, "evolution_time": 0.65, "initial_state": "100"},
            ),
        )
        assert res_qiskit.executed_language == "qiskit"
        assert res_qiskit.fidelity_vs_exact > 0.9999


def test_oblivious_amplitude_amplification_boosts_success_probability() -> None:
    ham = tqg.h2_molecular_hamiltonian("2qubit")
    # Choose evolution_time so LCU Taylor subnormalization s ~ 2.0 (initial success prob ~ 1/s^2 ~ 0.25)
    sub_lcu = tqg.build_hamiltonian_subroutine(
        ham,
        time=0.85,
        source_language="qiskit",
        method="lcu_taylor",
        error_budget=1e-7,
    )
    res_raw = tqg.ExecutionEngine().execute(
        sub_lcu,
        tqg.TQGConfig(parameters={"hamiltonian": ham, "evolution_time": 0.85, "initial_state": "01"}),
    )

    sub_amp = sub_lcu.amplify(rounds="auto")
    res_amp = tqg.ExecutionEngine().execute(
        sub_amp,
        tqg.TQGConfig(parameters={"hamiltonian": ham, "evolution_time": 0.85, "initial_state": "01"}),
    )

    assert res_amp.post_selection_probability > res_raw.post_selection_probability
    assert res_amp.post_selection_probability > 0.75
    assert res_amp.fidelity_vs_exact > 1.0 - 1e-8


def test_sdk_agnostic_zero_noise_extrapolation_qiskit_and_cirq() -> None:
    ham = tqg.PauliHamiltonian.from_pauli_strings({"ZZ": 1.0, "XI": 0.5, "IX": 0.5})
    exact_res = tqg.simulate_hamiltonian(
        ham,
        time=0.6,
        initial_state="01",
        observables=[{"ZI": 1.0}],
        method="suzuki_trotter",
        trotter_steps=2,
    )
    exact_val = exact_res.expectation_values[0]

    for target_sdk in ("qiskit", "cirq"):
        mit_res = tqg.simulate_hamiltonian(
            ham,
            time=0.6,
            target_language=target_sdk,
            initial_state="01",
            observables=[{"ZI": 1.0}],
            method="suzuki_trotter",
            trotter_steps=2,
            mode="density_matrix",
            two_qubit_depolarizing=0.01,
            zne_enabled=True,
            zne_scale_factors=[1, 3, 5],
        )
        raw_err = abs(mit_res.unmitigated_expectation_values[0] - exact_val)
        zne_err = abs(mit_res.expectation_values[0] - exact_val)
        assert zne_err < raw_err, f"ZNE did not reduce error on {target_sdk}: zne={zne_err}, raw={raw_err}"


def test_mcp_server_jsonrpc_stdio_and_tools() -> None:
    # 1. Test full stdio JSON-RPC stream (newline-delimited + Content-Length framed)
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "simulate_hamiltonian",
                "arguments": {
                    "hamiltonian": {"model": "h2", "representation": "2qubit"},
                    "evolution_time": 0.5,
                    "target_language": "cirq",
                    "initial_state": "01",
                    "observables": [{"ZI": 1.0}],
                },
            },
        },
        {"jsonrpc": "2.0", "id": 4, "method": "resources/list"},
        {"jsonrpc": "2.0", "id": 5, "method": "resources/read", "params": {"uri": "tqg://languages/status"}},
    ]

    in_buf = io.BytesIO()
    for idx, req in enumerate(requests):
        raw = json.dumps(req).encode("utf-8")
        if idx == 3:
            # Exercise Content-Length framing as well as newline framing
            in_buf.write(f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii") + raw)
        else:
            in_buf.write(raw + b"\n")
    in_buf.seek(0)

    out_buf = io.BytesIO()
    assert serve_stdio(in_buf, out_buf) == 0

    # Direct verification via TQGToolServer
    srv = TQGToolServer()
    analysis = srv.call_tool("analyze_hamiltonian", {"hamiltonian": {"model": "tfim", "num_qubits": 3}})
    assert analysis["num_qubits"] == 3
    assert analysis["num_commuting_cliques"] == 2

    comp = srv.call_tool(
        "compile_hamiltonian_subroutine",
        {
            "hamiltonian": {"ZZ": 1.0, "XI": 0.4},
            "evolution_time": "t",
            "source_language": "cirq",
            "export_format": "openqasm3",
        },
    )
    assert comp["export_format"] == "openqasm3"
    assert "input" in comp["qasm"]
