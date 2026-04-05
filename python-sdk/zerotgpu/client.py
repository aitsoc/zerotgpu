"""
ZeroTGPU Client

Provides sync APIs plus compatibility aliases expected by existing integrations.
"""

import json
import time
from typing import Any, Dict, Iterator, Optional

import requests
import sseclient


class ZeroTGPUClient:
    """ZeroTGPU API client."""

    def __init__(
        self,
        gateway_url: str = "http://127.0.0.1:8080",
        token: Optional[str] = None,
        api_url: Optional[str] = None,
    ):
        endpoint = api_url or gateway_url
        self.gateway_url = endpoint.rstrip("/")
        self.api_url = self.gateway_url
        self.token = token
        self.session = requests.Session()

        if token:
            self.session.headers["Authorization"] = f"Bearer {token}"

    def submit_task(
        self,
        user_id: Optional[str] = None,
        space_id: Optional[str] = None,
        tier: Optional[str] = None,
        gpu_size: str = "large",
        duration_hint: float = 30.0,
        function_name: Optional[str] = None,
        args: Optional[list[Any]] = None,
        kwargs: Optional[Dict[str, Any]] = None,
        duration: Optional[float] = None,
        image_ref: str = "",
        env_vars: Optional[Dict[str, str]] = None,
        secrets: Optional[Dict[str, str]] = None,
    ) -> str:
        payload = {
            "user_id": user_id or "local-user",
            "space_id": space_id or "default-space",
            "tier": tier or "free",
            "gpu_size": gpu_size,
            "duration_hint_secs": duration if duration is not None else duration_hint,
            "image_ref": image_ref,
            "env_vars": env_vars or {},
            "secrets": secrets or {},
        }
        if function_name:
            payload["function_name"] = function_name
        if args is not None:
            payload["args"] = args
        if kwargs is not None:
            payload["kwargs"] = kwargs

        response = self.session.post(
            f"{self.gateway_url}/predict",
            json=payload,
            timeout=10,
        )

        if response.status_code == 429:
            data = response.json()
            raise RuntimeError(f"Task rejected: {data.get('reason', 'Too many requests')}")

        response.raise_for_status()
        return response.json()["job_id"]

    def get_task_status(self, job_id: str) -> Dict[str, Any]:
        response = self.session.get(f"{self.gateway_url}/tasks/{job_id}", timeout=5)
        response.raise_for_status()
        return response.json()

    def query_status(self, job_id: str) -> Dict[str, Any]:
        return self.get_task_status(job_id)

    def get_task_events(self, job_id: str) -> list[Dict[str, Any]]:
        response = self.session.get(f"{self.gateway_url}/tasks/{job_id}/events", timeout=5)
        response.raise_for_status()
        return response.json()["events"]

    def get_task_result(self, job_id: str) -> Dict[str, Any]:
        response = self.session.get(f"{self.gateway_url}/tasks/{job_id}/result", timeout=5)
        response.raise_for_status()
        return response.json()["result"]

    def wait_for_completion(
        self,
        job_id: str,
        timeout: float = 300.0,
        poll_interval: float = 0.5,
    ) -> Dict[str, Any]:
        start = time.time()
        while time.time() - start < timeout:
            status = self.get_task_status(job_id)
            state = status.get("status")
            if state == "completed":
                return {"result": self.get_task_result(job_id), "status": state}
            if state == "failed":
                try:
                    failure = self.get_task_result(job_id)
                    raise RuntimeError(failure.get("error", f"Task {job_id} failed"))
                except requests.HTTPError:
                    raise RuntimeError(status.get("error", f"Task {job_id} failed"))
            time.sleep(poll_interval)
        raise TimeoutError(f"Task {job_id} did not complete within {timeout} seconds")

    def stream_task_events(self, job_id: str) -> Iterator[Dict[str, Any]]:
        response = self.session.get(
            f"{self.gateway_url}/tasks/{job_id}/events/stream",
            stream=True,
            timeout=None,
        )
        response.raise_for_status()

        client = sseclient.SSEClient(response)
        for event in client.events():
            if event.data:
                yield json.loads(event.data)

    def stream_events(self, job_id: str) -> Iterator[Dict[str, Any]]:
        return self.stream_task_events(job_id)

    def cancel_task(self, job_id: str) -> None:
        raise NotImplementedError("Task cancellation is not implemented by the gateway yet")

    def get_admission_state(self) -> Dict[str, Any]:
        response = self.session.get(f"{self.gateway_url}/admission", timeout=5)
        response.raise_for_status()
        return response.json()

    def upsert_space(
        self,
        space_id: str,
        image_ref: str,
        desired_state: str = "running",
        env_vars: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        response = self.session.put(
            f"{self.gateway_url}/spaces/{space_id}",
            json={
                "image_ref": image_ref,
                "desired_state": desired_state,
                "env_vars": env_vars or {},
            },
            timeout=10,
        )
        response.raise_for_status()
        return response.json()

    def deploy_space(self, space_id: str) -> Dict[str, Any]:
        response = self.session.post(f"{self.gateway_url}/spaces/{space_id}/deploy", timeout=10)
        response.raise_for_status()
        return response.json()

    def get_space_status(self, space_id: str) -> Dict[str, Any]:
        response = self.session.get(f"{self.gateway_url}/spaces/{space_id}", timeout=5)
        response.raise_for_status()
        return response.json()

    def get_space_audit(
        self,
        space_id: str,
        limit: int = 50,
        event: Optional[str] = None,
        since_secs: Optional[float] = None,
        until_secs: Optional[float] = None,
        cursor: Optional[str] = None,
    ) -> Dict[str, Any]:
        params: Dict[str, Any] = {"limit": limit}
        if event is not None:
            params["event"] = event
        if since_secs is not None:
            params["since_secs"] = since_secs
        if until_secs is not None:
            params["until_secs"] = until_secs
        if cursor is not None:
            params["cursor"] = cursor
        response = self.session.get(
            f"{self.gateway_url}/spaces/{space_id}/audit",
            params=params,
            timeout=5,
        )
        response.raise_for_status()
        return response.json()

    def get_cluster_status(self) -> Dict[str, Any]:
        response = self.session.get(f"{self.gateway_url}/status", timeout=5)
        response.raise_for_status()
        return response.json()
