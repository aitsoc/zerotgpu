"""
ZeroTGPU Client

Provides low-level client for interacting with API Gateway.
"""

import requests
from typing import Optional, Dict, Any, Iterator
import sseclient


class ZeroTGPUClient:
    """
    ZeroTGPU API Client.
    
    Usage:
        client = ZeroTGPUClient(gateway_url="http://127.0.0.1:8080")
        job_id = client.submit_task(
            user_id="user-1",
            space_id="space-a",
            tier="pro",
            gpu_size="large",
            duration_hint=30.0
        )
        status = client.get_task_status(job_id)
    """
    
    def __init__(self, gateway_url: str = "http://127.0.0.1:8080", token: Optional[str] = None):
        """
        Initialize client.
        
        Args:
            gateway_url: API Gateway URL
            token: JWT authentication token (optional)
        """
        self.gateway_url = gateway_url.rstrip("/")
        self.token = token
        self.session = requests.Session()
        
        if token:
            self.session.headers["Authorization"] = f"Bearer {token}"
    
    def submit_task(
        self,
        user_id: str,
        space_id: str,
        tier: str,
        gpu_size: str,
        duration_hint: float
    ) -> str:
        """
        Submit task to scheduler.
        
        Args:
            user_id: User ID
            space_id: Space ID
            tier: User tier (free, pro, enterprise)
            gpu_size: GPU size (large, xlarge)
            duration_hint: Estimated execution time (seconds)
            
        Returns:
            job_id: Task ID
            
        Raises:
            RuntimeError: Task rejected (quota exceeded or backpressure)
        """
        payload = {
            "user_id": user_id,
            "space_id": space_id,
            "tier": tier,
            "gpu_size": gpu_size,
            "duration_hint_secs": duration_hint
        }
        
        response = self.session.post(
            f"{self.gateway_url}/predict",
            json=payload,
            timeout=10
        )
        
        if response.status_code == 429:
            data = response.json()
            raise RuntimeError(f"Task rejected: {data.get('reason', 'Too many requests')}")
        
        response.raise_for_status()
        data = response.json()
        
        return data["job_id"]
    
    def get_task_status(self, job_id: str) -> Dict[str, Any]:
        """
        Query task status.
        
        Args:
            job_id: Task ID
            
        Returns:
            Task status information
        """
        response = self.session.get(
            f"{self.gateway_url}/tasks/{job_id}",
            timeout=5
        )
        response.raise_for_status()
        return response.json()
    
    def get_task_events(self, job_id: str) -> list[Dict[str, Any]]:
        """
        Get task event history.
        
        Args:
            job_id: Task ID
            
        Returns:
            Event list
        """
        response = self.session.get(
            f"{self.gateway_url}/tasks/{job_id}/events",
            timeout=5
        )
        response.raise_for_status()
        return response.json()["events"]
    
    def stream_task_events(self, job_id: str) -> Iterator[Dict[str, Any]]:
        """
        Stream task events (SSE).
        
        Args:
            job_id: Task ID
            
        Yields:
            Event dictionary
        """
        response = self.session.get(
            f"{self.gateway_url}/tasks/{job_id}/events/stream",
            stream=True,
            timeout=None
        )
        response.raise_for_status()
        
        client = sseclient.SSEClient(response)
        for event in client.events():
            if event.data:
                import json
                yield json.loads(event.data)
    
    def get_admission_state(self) -> Dict[str, Any]:
        """
        Get current admission control state.
        
        Returns:
            Admission state information
        """
        response = self.session.get(
            f"{self.gateway_url}/admission",
            timeout=5
        )
        response.raise_for_status()
        return response.json()
    
    def get_cluster_status(self) -> Dict[str, Any]:
        """
        Get cluster status (via /status endpoint).
        
        Returns:
            Cluster status information
        """
        response = self.session.get(
            f"{self.gateway_url}/status",
            timeout=5
        )
        response.raise_for_status()
        return response.json()
