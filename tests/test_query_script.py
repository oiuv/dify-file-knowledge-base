import json

import httpx
import pytest

from scripts import query_knowledge as probe


@pytest.fixture
def configured(monkeypatch):
    monkeypatch.setenv("DIFY_API_KEY", "probe-secret")
    monkeypatch.delenv("DIFY_KNOWLEDGE_API_URL", raising=False)
    monkeypatch.setenv("PORT", "8080")
    monkeypatch.setattr(probe, "load_dotenv", lambda *args, **kwargs: None)


def install_transport(monkeypatch, handler):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(probe.httpx, "Client", lambda **kwargs: client)


def test_single_query_uses_dify_contract_and_outputs_complete_json(configured, monkeypatch, capsys):
    body = "完整正文" * 400

    def handler(request):
        assert str(request.url) == "http://localhost:9000/base/retrieval"
        assert request.headers["Authorization"] == "Bearer probe-secret"
        assert json.loads(request.content) == {
            "knowledge_id": "fluffos",
            "query": "如何创建 socket？",
            "retrieval_setting": {"top_k": 5, "score_threshold": 0.4},
        }
        return httpx.Response(
            200,
            json={
                "records": [
                    {
                        "content": body,
                        "score": 0.9,
                        "title": "socket_create",
                        "metadata": {"path": "a.md"},
                    }
                ]
            },
        )

    install_transport(monkeypatch, handler)
    assert (
        probe.main(
            [
                "--url",
                "http://localhost:9000/base/",
                "-q",
                "如何创建 socket？",
                "--top-k",
                "5",
                "--score",
                "0.4",
                "--json",
            ]
        )
        == 0
    )
    output = capsys.readouterr()
    assert json.loads(output.out)["records"][0]["content"] == body
    assert "probe-secret" not in output.out + output.err


def test_interactive_parameters_can_change_without_restart(configured, monkeypatch, capsys):
    commands = iter(["", "/top_k 7", "/score 0.6", "catch_tell", "/quit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(commands))

    def handler(request):
        body = json.loads(request.content)
        assert body["query"] == "catch_tell"
        assert body["retrieval_setting"] == {"top_k": 7, "score_threshold": 0.6}
        return httpx.Response(200, json={"records": []})

    install_transport(monkeypatch, handler)
    assert probe.main([]) == 0
    assert "命中 0 条" in capsys.readouterr().out


def test_http_failure_is_nonzero_and_redacts_credentials(configured, monkeypatch, capsys):
    install_transport(
        monkeypatch,
        lambda request: httpx.Response(
            403, json={"error_code": 1002, "error_msg": "Invalid probe-secret"}
        ),
    )
    assert probe.main(["-q", "test"]) == 1
    output = capsys.readouterr()
    assert "HTTP 403" in output.err and "1002" in output.err
    assert "probe-secret" not in output.out + output.err


@pytest.mark.parametrize(
    "args",
    [
        ["--top-k", "0"],
        ["--top-k", "1.5"],
        ["--score", "nan"],
        ["--score", "1.1"],
        ["--timeout", "0"],
        ["--json"],
        ["--url", "file:///tmp/test"],
        ["-q", " "],
    ],
)
def test_invalid_cli_options_fail_before_network(configured, args):
    with pytest.raises(SystemExit) as exc:
        probe.main(args)
    assert exc.value.code == 2


def test_missing_key_is_actionable(configured, monkeypatch, capsys):
    monkeypatch.delenv("DIFY_API_KEY")
    assert probe.main(["-q", "test"]) == 2
    assert "DIFY_API_KEY" in capsys.readouterr().err


def test_network_error_is_actionable(configured, monkeypatch, capsys):
    def handler(request):
        raise httpx.ConnectError("connection failed", request=request)

    install_transport(monkeypatch, handler)
    assert probe.main(["-q", "test"]) == 1
    assert "服务已启动" in capsys.readouterr().err


def test_preview_is_explicit_and_full_option_preserves_body(capsys):
    body = "x" * (probe.DEFAULT_PREVIEW_CHARS + 25)
    data = {"records": [{"title": "title", "score": 0.8, "metadata": {}, "content": body}]}
    probe.show_results(data, 0.1, full=False)
    preview = capsys.readouterr().out
    assert body not in preview and "--full" in preview
    probe.show_results(data, 0.1, full=True)
    assert body in capsys.readouterr().out


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"records": [None]},
        {"records": [{"title": "title", "content": "body", "score": 0.5, "metadata": None}]},
    ],
)
def test_malformed_success_response_is_reported(configured, monkeypatch, capsys, data):
    install_transport(monkeypatch, lambda request: httpx.Response(200, json=data))
    assert probe.main(["-q", "test"]) == 1
    assert "召回失败" in capsys.readouterr().err
