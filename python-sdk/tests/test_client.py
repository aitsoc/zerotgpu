"""Test ZeroTGPU client."""

import pytest
import asyncio
from unittest.mock import Mock, patch, AsyncMock
from zerotgpu.client import ZeroTGPUClient


class TestZeroTGPUClient:
    """ZeroTGPU client tests."""

    @pytest.fixture
    def client(self):
        """Create test client."""
        return ZeroTGPUClient(
            api_url="http://localhost:8080",
            token="test-token-123"
        )

    def test_client_initialization(self, client):
        """Test client initialization."""
        assert client.api_url == "http://localhost:8080"
        assert client.token == "test-token-123"

    def test_parse_jwt_token(self, client):
        """Test JWT token parsing."""
        # 简单的 JWT token（header.payload.signature）
        # payload: {"user_id": "user123", "quota": 3600}
        token = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJ1c2VyX2lkIjoidXNlcjEyMyIsInF1b3RhIjozNjAwfQ.signature"
        
        payload = client._parse_jwt(token)
        assert payload["user_id"] == "user123"
        assert payload["quota"] == 3600

    @pytest.mark.asyncio
    async def test_submit_task(self, client):
        """Test task submission."""
        with patch('aiohttp.ClientSession.post') as mock_post:
            mock_response = AsyncMock()
            mock_response.status = 200
            mock_response.json = AsyncMock(return_value={
                "task_id": "task-456",
                "status": "queued"
            })
            mock_post.return_value.__aenter__.return_value = mock_response

            task_id = await client.submit_task(
                function_name="test_func",
                args=[1, 2, 3],
                kwargs={"key": "value"},
                duration=60
            )

            assert task_id == "task-456"
            mock_post.assert_called_once()

    @pytest.mark.asyncio
    async def test_query_status(self, client):
        """Test status query."""
        with patch('aiohttp.ClientSession.get') as mock_get:
            mock_response = AsyncMock()
            mock_response.status = 200
            mock_response.json = AsyncMock(return_value={
                "task_id": "task-789",
                "status": "running",
                "progress": 0.5
            })
            mock_get.return_value.__aenter__.return_value = mock_response

            status = await client.query_status("task-789")

            assert status["status"] == "running"
            assert status["progress"] == 0.5

    @pytest.mark.asyncio
    async def test_wait_for_completion_success(self, client):
        """Test waiting for task completion (success)."""
        with patch.object(client, 'query_status') as mock_query:
            mock_query.side_effect = [
                {"status": "queued"},
                {"status": "running", "progress": 0.5},
                {"status": "completed", "result": {"value": 42}}
            ]

            result = await client.wait_for_completion("task-123", poll_interval=0.01)

            assert result["result"]["value"] == 42
            assert mock_query.call_count == 3

    @pytest.mark.asyncio
    async def test_wait_for_completion_failure(self, client):
        """Test waiting for task completion (failure)."""
        with patch.object(client, 'query_status') as mock_query:
            mock_query.side_effect = [
                {"status": "queued"},
                {"status": "failed", "error": "GPU OOM"}
            ]

            with pytest.raises(RuntimeError, match="GPU OOM"):
                await client.wait_for_completion("task-456", poll_interval=0.01)

    @pytest.mark.asyncio
    async def test_cancel_task(self, client):
        """Test task cancellation."""
        with patch('aiohttp.ClientSession.delete') as mock_delete:
            mock_response = AsyncMock()
            mock_response.status = 200
            mock_delete.return_value.__aenter__.return_value = mock_response

            await client.cancel_task("task-999")

            mock_delete.assert_called_once()

    @pytest.mark.asyncio
    async def test_stream_events(self, client):
        """Test event streaming."""
        mock_events = [
            b'data: {"event": "queued"}\n\n',
            b'data: {"event": "running", "progress": 0.5}\n\n',
            b'data: {"event": "completed", "result": 42}\n\n',
        ]

        async def mock_stream():
            for event in mock_events:
                yield event

        with patch('aiohttp.ClientSession.get') as mock_get:
            mock_response = AsyncMock()
            mock_response.status = 200
            mock_response.content.iter_any = mock_stream
            mock_get.return_value.__aenter__.return_value = mock_response

            events = []
            async for event in client.stream_events("task-111"):
                events.append(event)

            assert len(events) == 3
            assert events[0]["event"] == "queued"
            assert events[2]["result"] == 42


class TestClientErrorHandling:
    """Client error handling tests."""

    @pytest.fixture
    def client(self):
        return ZeroTGPUClient(api_url="http://localhost:8080")

    @pytest.mark.asyncio
    async def test_submit_task_network_error(self, client):
        """Test network error handling."""
        with patch('aiohttp.ClientSession.post') as mock_post:
            mock_post.side_effect = Exception("Network error")

            with pytest.raises(Exception, match="Network error"):
                await client.submit_task("test_func", [], {})

    @pytest.mark.asyncio
    async def test_submit_task_http_error(self, client):
        """Test HTTP error handling."""
        with patch('aiohttp.ClientSession.post') as mock_post:
            mock_response = AsyncMock()
            mock_response.status = 500
            mock_response.text = AsyncMock(return_value="Internal Server Error")
            mock_post.return_value.__aenter__.return_value = mock_response

            with pytest.raises(RuntimeError, match="500"):
                await client.submit_task("test_func", [], {})
