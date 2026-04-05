"""Test ZeroTGPU client."""

from unittest.mock import Mock, patch

import pytest

from zerotgpu.client import ZeroTGPUClient


class TestZeroTGPUClient:
    @pytest.fixture
    def client(self):
        return ZeroTGPUClient(api_url="http://localhost:8080", token="test-token-123")

    def test_client_initialization(self, client):
        assert client.api_url == "http://localhost:8080"
        assert client.gateway_url == "http://localhost:8080"
        assert client.token == "test-token-123"

    def test_submit_task(self, client):
        response = Mock()
        response.status_code = 200
        response.json.return_value = {"job_id": "task-456"}
        response.raise_for_status = Mock()
        client.session.post = Mock(return_value=response)

        job_id = client.submit_task(
            user_id="u1",
            space_id="s1",
            tier="pro",
            gpu_size="large",
            duration_hint=60,
        )

        assert job_id == "task-456"
        client.session.post.assert_called_once()

    def test_query_status_alias(self, client):
        response = Mock()
        response.json.return_value = {"job_id": "task-789", "status": "running"}
        response.raise_for_status = Mock()
        client.session.get = Mock(return_value=response)

        status = client.query_status("task-789")

        assert status["status"] == "running"

    def test_wait_for_completion_success(self, client):
        with patch.object(client, "get_task_status") as mock_status, patch.object(
            client, "get_task_result"
        ) as mock_result:
            mock_status.side_effect = [{"status": "queued"}, {"status": "completed"}]
            mock_result.return_value = {"value": 42}

            result = client.wait_for_completion("task-123", poll_interval=0.0)

            assert result["result"]["value"] == 42

    def test_wait_for_completion_failure(self, client):
        with patch.object(client, "get_task_status") as mock_status, patch.object(
            client, "get_task_result"
        ) as mock_result:
            mock_status.return_value = {"status": "failed"}
            mock_result.return_value = {"error": "GPU OOM"}

            with pytest.raises(RuntimeError, match="GPU OOM"):
                client.wait_for_completion("task-456", poll_interval=0.0)

    def test_stream_events_alias(self, client):
        with patch.object(client, "stream_task_events") as mock_stream:
            mock_stream.return_value = iter([{"event": "queued"}])
            events = list(client.stream_events("task-111"))
            assert events[0]["event"] == "queued"

    def test_space_lifecycle_calls(self, client):
        response = Mock()
        response.raise_for_status = Mock()
        response.json.return_value = {"space_id": "demo-space", "revision": 1}
        client.session.put = Mock(return_value=response)
        client.session.post = Mock(return_value=response)
        client.session.get = Mock(return_value=response)

        assert client.upsert_space("demo-space", "demo:latest")["space_id"] == "demo-space"
        assert client.deploy_space("demo-space")["revision"] == 1
        assert client.get_space_status("demo-space")["space_id"] == "demo-space"

    def test_get_space_audit_supports_filters(self, client):
        response = Mock()
        response.raise_for_status = Mock()
        response.json.return_value = {"space_id": "demo-space", "events": []}
        client.session.get = Mock(return_value=response)

        payload = client.get_space_audit(
            "demo-space",
            limit=10,
            event="space_deployed",
            since_secs=100.0,
            until_secs=200.0,
            cursor="cursor-1",
        )

        assert payload["space_id"] == "demo-space"
        client.session.get.assert_called_once_with(
            "http://localhost:8080/spaces/demo-space/audit",
            params={
                "limit": 10,
                "event": "space_deployed",
                "since_secs": 100.0,
                "until_secs": 200.0,
                "cursor": "cursor-1",
            },
            timeout=5,
        )


class TestClientErrorHandling:
    @pytest.fixture
    def client(self):
        return ZeroTGPUClient(api_url="http://localhost:8080")

    def test_submit_task_http_error(self, client):
        client.session.post = Mock(side_effect=Exception("Network error"))
        with pytest.raises(Exception, match="Network error"):
            client.submit_task(user_id="u", space_id="s", tier="free")

    def test_cancel_task_not_implemented(self, client):
        with pytest.raises(NotImplementedError):
            client.cancel_task("task-1")
