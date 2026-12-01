"""Unit and end-to-end tests for NovaMart SQL-in-weights (DB, verifier, SFT, GRPO, UI)."""

from __future__ import annotations

import json

import pytest

from sql_weights.db import build_connection, run_query
from sql_weights.nl_tasks import (
    HELD_OUT_NL_TASKS,
    TRAIN_NL_TASKS,
    build_nl_sft_examples,
    extract_sql_plan,
)
from sql_weights.sft import SFTConfig, run_atomic_sft
from sql_weights.tasks import (
    ATOMIC_RECALL_TASKS,
    HELD_OUT_SQL_TASKS,
    TRAIN_SQL_TASKS,
    build_atomic_sft_examples,
    build_cot_sft_examples,
)
from sql_weights.train_grpo import SQLGRPOConfig, train_sql_grpo
from sql_weights.verifier import format_gold_json, verify_sql, verify_sql_batch


def test_db_read_only_and_all_tasks_valid_and_disjoint():
    conn = build_connection()
    # Read-only guard rejects writes and multi-statements
    with pytest.raises(ValueError):
        run_query("DROP TABLE customers;", conn=conn)
    with pytest.raises(ValueError):
        run_query("SELECT 1; SELECT 2;", conn=conn)

    # Atomic SFT examples have NO joins / aggregations and verify strictly
    sft_exs = build_atomic_sft_examples()
    assert len(sft_exs) > 150
    for ex in sft_exs:
        sql_up = ex.sql.upper()
        assert "JOIN" not in sql_up
        assert "GROUP BY" not in sql_up
        assert "COUNT(" not in sql_up
        assert "SUM(" not in sql_up
        vr = verify_sql(ex.response, ex.sql, conn=conn)
        assert vr.exact == 1.0, f"SFT example failed verifier: {ex.task_id}: {vr.error}"

    # Train and Held-out SQL tasks are disjoint and all execute cleanly
    cot_exs = build_cot_sft_examples()
    assert len(cot_exs) >= 40
    cot_sqls = {e.sql for e in cot_exs}
    for ex in cot_exs:
        assert "<think>" in ex.response and "</think>" in ex.response
        vr = verify_sql(ex.response, ex.sql, conn=conn)
        assert vr.exact == 1.0, (
            f"CoT SFT example failed verifier: {ex.task_id}: {vr.error}"
        )

    train_sqls = {t.sql for t in TRAIN_SQL_TASKS}
    ho_sqls = {t.sql for t in HELD_OUT_SQL_TASKS}
    sft_sqls = {e.sql for e in sft_exs}
    assert train_sqls.isdisjoint(ho_sqls)
    assert train_sqls.isdisjoint(sft_sqls)
    assert ho_sqls.isdisjoint(sft_sqls)
    assert cot_sqls.isdisjoint(train_sqls)
    assert cot_sqls.isdisjoint(ho_sqls)

    for task in (*ATOMIC_RECALL_TASKS, *TRAIN_SQL_TASKS, *HELD_OUT_SQL_TASKS):
        cols, rows = run_query(task.sql, conn=conn)
        assert len(cols) >= 1
        gold = format_gold_json(rows)
        vr = verify_sql(f"<think>Recall rows.</think>\n{gold}", task.sql, conn=conn)
        assert vr.exact == 1.0, f"{task.task_id} failed: {vr.error}"
    conn.close()


def test_strict_sql_verifier_invariants():
    conn = build_connection()
    ordered_sql = "SELECT customer_id, name FROM customers WHERE city = 'Austin' ORDER BY customer_id;"
    unordered_sql = "SELECT customer_id, name FROM customers WHERE city = 'Austin';"
    _, rows = run_query(ordered_sql, conn=conn)
    assert len(rows) == 3

    # Exact match passes
    assert verify_sql(format_gold_json(rows), ordered_sql, conn=conn).exact == 1.0

    # Reversed order FAILS when ORDER BY is present, PASSES when ORDER BY is absent
    rev_json = format_gold_json(list(reversed(rows)))
    vr_ord = verify_sql(rev_json, ordered_sql, conn=conn)
    assert (
        vr_ord.exact == 0.0 and vr_ord.order_sensitive is True and vr_ord.row_f1 == 1.0
    )
    vr_unord = verify_sql(rev_json, unordered_sql, conn=conn)
    assert vr_unord.exact == 1.0 and vr_unord.order_sensitive is False

    # Missing json block fails
    assert (
        verify_sql('[[1, "Maya Lin"]]', ordered_sql, conn=conn).error
        == "missing_json_block"
    )

    # Rejects booleans masquerading as ints
    bool_sql = "SELECT COUNT(*) FROM customers WHERE customer_id = 1;"
    vr_bool = verify_sql("```json\n[[true]]\n```", bool_sql, conn=conn)
    assert vr_bool.exact == 0.0 and vr_bool.parse_ok is False

    # Rejects NaN / Infinity
    vr_nan = verify_sql("```json\n[[NaN]]\n```", bool_sql, conn=conn)
    assert vr_nan.exact == 0.0 and vr_nan.parse_ok is False

    # Rejects wrong column shape
    vr_shape = verify_sql(
        '```json\n[[1, "Maya Lin", "extra"]]\n```', ordered_sql, conn=conn
    )
    assert vr_shape.exact == 0.0 and vr_shape.shape_ok is False

    # Rejects duplicate collapse (multiset multiplicity preserved)
    dup_sql = "SELECT tier FROM customers WHERE city = 'Austin';"
    _, dup_rows = run_query(dup_sql, conn=conn)
    assert len(dup_rows) == 3  # gold, silver, gold
    vr_dup_wrong = verify_sql(
        '```json\n[["gold"], ["silver"], ["silver"]]\n```', dup_sql, conn=conn
    )
    assert vr_dup_wrong.exact == 0.0

    # Float tolerance for AVG
    avg_sql = "SELECT AVG(price) FROM products WHERE category = 'electronics';"
    _, avg_rows = run_query(avg_sql, conn=conn)
    assert verify_sql(format_gold_json(avg_rows), avg_sql, conn=conn).exact == 1.0

    # Batch scoring matches individual scoring
    scores = verify_sql_batch(
        [format_gold_json(rows), "bad output"],
        [ordered_sql, ordered_sql],
        conn=conn,
    )
    assert scores == [1.0, 0.0]
    conn.close()


def test_end_to_end_sft_to_grpo_and_arena_ui(tmp_path, monkeypatch):
    import sql_weights.train_grpo as grpo_mod
    from sql_weights.ui import SQLCheckpointPool, create_app

    runs_dir = tmp_path / "sql_runs"
    sft_dir = runs_dir / "sft_kickstart"
    sft_exs = build_atomic_sft_examples()[:4]

    # Stage 1: Atomic-Fact SFT on tiny-random
    sft_summary = run_atomic_sft(
        SFTConfig(
            model_id="tiny-random",
            dtype="fp32",
            lora_r=4,
            lora_alpha=8,
            gradient_checkpointing=False,
            epochs=1,
            batch_size=2,
            micro_batch_size=2,
            lr=1e-3,
            eval_max_new_tokens=8,
            gen_batch_size=2,
            seed=7,
        ),
        sft_dir,
        examples=sft_exs,
        atomic_eval_tasks=ATOMIC_RECALL_TASKS[:2],
        held_out_tasks=HELD_OUT_SQL_TASKS[:2],
        device="cpu",
    )
    assert (sft_dir / "final_policy" / "adapter_config.json").exists()
    assert sft_summary["n_sft_examples"] == 4

    # Stage 2: SQLite-Oracle GRPO initialized from SFT adapter (with frozen post-SFT ref adapter)
    def fake_verify_batch(completions, sqls, conn=None):
        return [float(i % 2) for i in range(len(completions))]

    monkeypatch.setattr(grpo_mod, "verify_sql_batch", fake_verify_batch)

    grpo_dir = runs_dir / "grpo_r1"
    grpo_summary = train_sql_grpo(
        SQLGRPOConfig(
            model_id="tiny-random",
            dtype="fp32",
            init_adapter=str(sft_dir / "final_policy"),
            gradient_checkpointing=False,
            total_steps=2,
            batch_size=2,
            group_size=2,
            mu=1,
            micro_batch_size=2,
            gen_batch_size=2,
            max_new_tokens=8,
            lr=1e-3,
            eval_every=1,
            seed=9,
        ),
        grpo_dir,
        train_tasks=TRAIN_SQL_TASKS[:3],
        held_out_tasks=HELD_OUT_SQL_TASKS[:2],
        atomic_eval_tasks=ATOMIC_RECALL_TASKS[:2],
        device="cpu",
    )
    assert grpo_summary["steps_completed"] == 2
    assert (grpo_dir / "final_policy" / "adapter_config.json").exists()
    assert not (grpo_dir / "final_policy" / "ref").exists()
    lines = [
        json.loads(line)
        for line in (grpo_dir / "metrics.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert lines[0]["type"] == "calibration"
    assert "atomic_recall" in lines[-1]
    assert "held_out_pass_at_1" in lines[-1]

    # Stage 3: Verify 3-Up SQL Arena UI discovers Base + SFT + GRPO cleanly
    pool = SQLCheckpointPool(
        "tiny-random", dtype="fp32", runs_dir=runs_dir, device="cpu"
    )
    app = create_app(pool)
    client = app.test_client()

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert b"NovaMart SQL-in-Weights Arena" in r_root.data

    r_meta = client.get("/api/meta")
    assert r_meta.status_code == 200
    meta = r_meta.get_json()
    ckpt_ids = [c["id"] for c in meta["checkpoints"]]
    assert "base" in ckpt_ids and len(ckpt_ids) == 3

    r_q = client.post(
        "/api/query",
        json={
            "sql": "SELECT name FROM customers WHERE city = 'Austin' ORDER BY customer_id;",
            "checkpoints": ckpt_ids,
            "max_new_tokens": 8,
            "temperature": 0.0,
        },
    )
    assert r_q.status_code == 200
    q_data = r_q.get_json()
    assert len(q_data["gold_rows"]) == 3
    assert len(q_data["results"]) == 3

    # Rejects unsafe write SQL cleanly with HTTP 400 JSON
    r_bad = client.post(
        "/api/query", json={"sql": "DELETE FROM customers;", "checkpoints": ["base"]}
    )
    assert r_bad.status_code == 400
    assert "error" in r_bad.get_json()

    # Natural Language /api/ask endpoint works in both oracle and freeform modes
    r_ask = client.post(
        "/api/ask",
        json={
            "question": HELD_OUT_NL_TASKS[0].question,
            "task_id": HELD_OUT_NL_TASKS[0].task_id,
            "checkpoints": ["base"],
            "max_new_tokens": 8,
            "temperature": 0.0,
        },
    )
    assert r_ask.status_code == 200
    ask_data = r_ask.get_json()
    assert ask_data["oracle_sql"] == HELD_OUT_NL_TASKS[0].sql
    assert ask_data["results"][0]["verification_mode"] == "oracle"

    r_free = client.post(
        "/api/ask",
        json={
            "question": "What city does Maya Lin live in?",
            "checkpoints": ["base"],
            "max_new_tokens": 8,
            "temperature": 0.0,
        },
    )
    assert r_free.status_code == 200
    assert r_free.get_json()["oracle_sql"] is None


def test_nl_tasks_disjoint_and_strictly_verifiable():
    conn = build_connection()
    nl_sft = build_nl_sft_examples()
    assert len(nl_sft) >= 90

    nl_sft_sqls = {e.sql for e in nl_sft}
    nl_train_sqls = {t.sql for t in TRAIN_NL_TASKS}
    nl_ho_sqls = {t.sql for t in HELD_OUT_NL_TASKS}
    assert nl_sft_sqls.isdisjoint(nl_train_sqls)
    assert nl_sft_sqls.isdisjoint(nl_ho_sqls)
    assert nl_train_sqls.isdisjoint(nl_ho_sqls)

    for ex in nl_sft:
        plan = extract_sql_plan(ex.response)
        assert plan == ex.sql
        vr = verify_sql(ex.response, ex.sql, conn=conn)
        assert vr.exact == 1.0, f"NL SFT {ex.task_id} failed: {vr.error}"

    for task in (*TRAIN_NL_TASKS, *HELD_OUT_NL_TASKS):
        # Prompt must NOT leak raw SQL
        assert "SELECT " not in task.prompt
        cols, rows = run_query(task.sql, conn=conn)
        assert len(cols) >= 1
        resp = (
            f"<think>\nSQL plan: {task.sql}\n</think>\nDone.\n{format_gold_json(rows)}"
        )
        assert verify_sql(resp, task.sql, conn=conn).exact == 1.0
    conn.close()


def _start_mock_openai_server(expected_token: str = "test-ec2-secret"):
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    received_requests: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def _send_json(self, code: int, payload: dict):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _check_auth(self) -> bool:
            if expected_token:
                auth = self.headers.get("Authorization", "")
                if auth != f"Bearer {expected_token}":
                    self._send_json(
                        401, {"error": {"message": "Invalid bearer token"}}
                    )
                    return False
            return True

        def do_GET(self):  # noqa: N802
            if not self._check_auth():
                return
            if self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": "google/gemma-3-27b-it",
                                "object": "model",
                                "owned_by": "vllm",
                            },
                            {
                                "id": "novamart-sft",
                                "object": "model",
                                "owned_by": "vllm",
                                "parent": "google/gemma-3-27b-it",
                            },
                        ],
                    },
                )
                return
            self._send_json(404, {"error": {"message": f"Unknown path {self.path}"}})

        def do_POST(self):  # noqa: N802
            if not self._check_auth():
                return
            if self.path == "/v1/chat/completions":
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                received_requests.append(body)
                model = body.get("model")
                user_msg = body["messages"][-1]["content"]
                if "Boston" in user_msg:
                    sql = "SELECT name, tier FROM customers WHERE city = 'Boston' ORDER BY customer_id;"
                    _, rows = run_query(sql)
                    self._send_json(
                        200,
                        {
                            "id": "cmpl-test-nl",
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {
                                        "role": "assistant",
                                        "reasoning_content": f"SQL plan: {sql}\nFilter customers in Boston.",
                                        "content": f"Boston customers listed below.\n{format_gold_json(rows)}",
                                    },
                                }
                            ],
                            "usage": {"completion_tokens": 42},
                        },
                    )
                    return
                if "Austin" in user_msg:
                    sql = "SELECT name FROM customers WHERE city = 'Austin' ORDER BY customer_id;"
                    _, rows = run_query(sql)
                    self._send_json(
                        200,
                        {
                            "id": "cmpl-test-sql",
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {
                                        "role": "assistant",
                                        "content": f"<think>Model={model}</think>\n{format_gold_json(rows)}",
                                    },
                                }
                            ],
                            "usage": {"completion_tokens": 19},
                        },
                    )
                    return
                self._send_json(
                    200,
                    {
                        "id": "cmpl-fallback",
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": "```json\n[]\n```",
                                },
                            }
                        ],
                        "usage": {"completion_tokens": 5},
                    },
                )
                return
            self._send_json(404, {"error": {"message": f"Unknown path {self.path}"}})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return server, f"http://{host}:{port}", received_requests


def test_provider_url_normalization_and_cloud_only_arena(tmp_path):
    from sql_weights.providers import ProviderRegistry, normalize_base_url
    from sql_weights.ui import SQLCheckpointPool, create_app

    assert normalize_base_url("http://127.0.0.1:8000") == "http://127.0.0.1:8000/v1"
    assert (
        normalize_base_url("http://127.0.0.1:8000/v1/chat/completions")
        == "http://127.0.0.1:8000/v1"
    )
    assert (
        normalize_base_url("https://ec2.example.com/openai/v1/")
        == "https://ec2.example.com/openai/v1"
    )
    with pytest.raises(ValueError):
        normalize_base_url("ftp://bad-scheme")

    server, base_origin, received = _start_mock_openai_server("test-ec2-secret")
    try:
        providers_file = tmp_path / "providers.json"
        pool = SQLCheckpointPool(
            None,
            enable_local=False,
            providers=ProviderRegistry(providers_file=providers_file),
        )
        assert pool.enable_local is False
        assert pool.checkpoints == {}

        app = create_app(pool)
        client = app.test_client()

        # Cloud-only /api/meta starts cleanly with 0 models
        meta0 = client.get("/api/meta").get_json()
        assert meta0["local_enabled"] is False
        assert meta0["device"] == "cloud-only"
        assert meta0["checkpoints"] == []

        # Test endpoint catches bad auth cleanly
        r_bad = client.post(
            "/api/providers/test",
            json={
                "name": "AWS EC2",
                "base_url": base_origin,
                "api_key": "wrong-key",
            },
        )
        assert r_bad.status_code == 200
        assert r_bad.get_json()["ok"] is False
        assert "401" in r_bad.get_json()["error"]

        # Test endpoint succeeds with valid key & discovers base + LoRA
        r_ok = client.post(
            "/api/providers/test",
            json={
                "name": "AWS EC2",
                "base_url": base_origin,
                "api_key": "test-ec2-secret",
            },
        )
        assert r_ok.status_code == 200
        ok_data = r_ok.get_json()
        assert ok_data["ok"] is True
        assert ok_data["normalized_url"] == f"{base_origin}/v1"
        assert len(ok_data["models"]) == 2
        lora_entry = next(m for m in ok_data["models"] if m["model_id"] == "novamart-sft")
        assert lora_entry["is_lora"] is True
        assert lora_entry["parent"] == "google/gemma-3-27b-it"

        # Save provider via API (persists to JSON, masks key in public response)
        r_save = client.post(
            "/api/providers",
            json={
                "name": "AWS EC2 27B",
                "base_url": base_origin,
                "api_key": "test-ec2-secret",
                "manual_models": "novamart-grpo",
            },
        )
        assert r_save.status_code == 200
        saved_payload = r_save.get_json()
        assert providers_file.exists()
        assert "api_key" not in saved_payload["provider"]
        assert saved_payload["provider"]["api_key_source"] == "saved"
        ckpt_ids = [c["id"] for c in saved_payload["checkpoints"]]
        assert "remote::aws_ec2_27b::google/gemma-3-27b-it" in ckpt_ids
        assert "remote::aws_ec2_27b::novamart-sft" in ckpt_ids
        assert "remote::aws_ec2_27b::novamart-grpo" in ckpt_ids

        # Update provider without re-entering API key preserves saved key
        r_upd = client.post(
            "/api/providers",
            json={
                "id": "aws_ec2_27b",
                "name": "AWS EC2 27B",
                "base_url": f"{base_origin}/v1",
                "api_key": "",
                "manual_models": "novamart-grpo",
                "enabled": True,
            },
        )
        assert r_upd.status_code == 200
        assert r_upd.get_json()["provider"]["status"]["ok"] is True

        # Query remote LoRA adapter via /api/query & verify exact SQLite oracle pass
        lora_cid = "remote::aws_ec2_27b::novamart-sft"
        r_q = client.post(
            "/api/query",
            json={
                "sql": "SELECT name FROM customers WHERE city = 'Austin' ORDER BY customer_id;",
                "checkpoints": [lora_cid],
                "max_new_tokens": 512,
                "temperature": 0.0,
            },
        )
        assert r_q.status_code == 200
        q_res = r_q.get_json()["results"][0]
        assert q_res["exact"] is True
        assert q_res["source"] == "remote"
        assert q_res["provider_name"] == "AWS EC2 27B"
        assert q_res["tokens"] == 19
        assert received[-1]["model"] == "novamart-sft"

        # Ask remote base 27B model via /api/ask and verify reasoning_content -> <think> + SQL plan
        base_cid = "remote::aws_ec2_27b::google/gemma-3-27b-it"
        r_ask = client.post(
            "/api/ask",
            json={
                "question": "List the names and tiers of customers in Boston.",
                "oracle_sql": "SELECT name, tier FROM customers WHERE city = 'Boston' ORDER BY customer_id;",
                "checkpoints": [base_cid],
                "max_new_tokens": 512,
                "temperature": 0.0,
            },
        )
        assert r_ask.status_code == 200
        ask_res = r_ask.get_json()["results"][0]
        assert ask_res["exact"] is True
        assert ask_res["verification_mode"] == "oracle"
        assert "Filter customers in Boston" in (ask_res["think"] or "")
        assert "Boston" in (ask_res["sql_plan"] or "")
        assert ask_res["tokens"] == 42

        # Reloading ProviderRegistry from disk restores saved provider
        reloaded = ProviderRegistry(providers_file=providers_file)
        assert reloaded.get("aws_ec2_27b") is not None
        assert reloaded.get("aws_ec2_27b").resolved_api_key() == "test-ec2-secret"

        # Delete provider removes its checkpoints
        r_del = client.delete("/api/providers/aws_ec2_27b")
        assert r_del.status_code == 200
        assert r_del.get_json()["checkpoints"] == []
    finally:
        server.shutdown()
        server.server_close()


def test_hybrid_local_and_remote_arena_side_by_side(tmp_path):
    from sql_weights.providers import ProviderRegistry, RemoteProviderConfig
    from sql_weights.ui import SQLCheckpointPool, create_app

    server, base_origin, _ = _start_mock_openai_server("")
    try:
        reg = ProviderRegistry(
            initial_providers=[
                RemoteProviderConfig.from_dict(
                    {"id": "ec2", "name": "EC2 GPU", "base_url": base_origin}
                )
            ]
        )
        pool = SQLCheckpointPool(
            "tiny-random",
            dtype="fp32",
            runs_dir=tmp_path / "empty_runs",
            device="cpu",
            enable_local=True,
            providers=reg,
        )
        app = create_app(pool)
        client = app.test_client()

        meta = client.get("/api/meta").get_json()
        assert meta["local_enabled"] is True
        ids = {c["id"] for c in meta["checkpoints"]}
        assert "base" in ids
        assert "remote::ec2::novamart-sft" in ids

        r_q = client.post(
            "/api/query",
            json={
                "sql": "SELECT name FROM customers WHERE city = 'Austin' ORDER BY customer_id;",
                "checkpoints": ["base", "remote::ec2::novamart-sft"],
                "max_new_tokens": 16,
                "temperature": 0.0,
            },
        )
        assert r_q.status_code == 200
        results = r_q.get_json()["results"]
        assert len(results) == 2
        assert results[0]["source"] == "local"
        assert results[1]["source"] == "remote"
        assert results[1]["exact"] is True
    finally:
        server.shutdown()
        server.server_close()


def test_empty_result_abstention_coverage_and_think_alignment():
    from sql_weights.sft import align_response_to_prompt

    conn = build_connection()
    try:
        # Every split has true 0-row queries and verifies [] == 1.0, hallucinated row == 0.0
        def count_empty(sqls):
            n = 0
            for sql in sqls:
                _, rows = run_query(sql, conn=conn)
                if len(rows) == 0:
                    n += 1
                    assert verify_sql("```json\n[]\n```", sql, conn=conn).exact == 1.0
                    assert (
                        verify_sql('```json\n[["hallucinated"]]\n```', sql, conn=conn).exact
                        == 0.0
                    )
            return n

        assert count_empty(e.sql for e in build_atomic_sft_examples()) >= 15
        assert count_empty(e.sql for e in build_cot_sft_examples()) >= 10
        assert count_empty(t.sql for t in TRAIN_SQL_TASKS) >= 6
        assert count_empty(t.sql for t in HELD_OUT_SQL_TASKS) >= 3
        assert count_empty(e.sql for e in build_nl_sft_examples()) >= 7
        assert count_empty(t.sql for t in TRAIN_NL_TASKS) >= 3
        assert count_empty(t.sql for t in HELD_OUT_NL_TASKS) >= 3
    finally:
        conn.close()

    # Thinking-template alignment avoids double <think> and closes open <think> for atomic facts
    assert (
        align_response_to_prompt("<think>\nStep 1\n</think>\n```json\n[]\n```", prompt_has_open_think=True)
        == "Step 1\n</think>\n```json\n[]\n```"
    )
    assert (
        align_response_to_prompt("```json\n[]\n```", prompt_has_open_think=True)
        == "</think>\n\n```json\n[]\n```"
    )
    assert (
        align_response_to_prompt("<think>\nStep 1\n</think>\n```json\n[]\n```", prompt_has_open_think=False)
        == "<think>\nStep 1\n</think>\n```json\n[]\n```"
    )
