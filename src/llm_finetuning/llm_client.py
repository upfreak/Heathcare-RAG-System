"""
LLM Client - Communicates with separate LLM service
Component 6: Deployment and Documentation - Microservices Architecture
"""

import requests
import logging
import time
import os
from typing import Dict, Any, Optional
from pathlib import Path


class LLMServiceClient:
    """Client for communicating with the separate LLM service"""

    def __init__(self, base_url: str = "http://llm-service:5001", timeout: int = 30):
        """
        Initialize LLM service client

        Args:
            base_url: Base URL of the LLM service
            timeout: Request timeout in seconds
        """
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout
        self.logger = logging.getLogger(__name__)
        self.session = requests.Session()

    def _make_request(self, endpoint: str, method: str = 'GET', data: Optional[Dict] = None) -> Dict[str, Any]:
        """Make HTTP request to LLM service"""
        url = f"{self.base_url}/{endpoint.lstrip('/')}"

        try:
            if method.upper() == 'GET':
                response = self.session.get(url, timeout=self.timeout)
            elif method.upper() == 'POST':
                response = self.session.post(url, json=data, timeout=self.timeout)
            else:
                raise ValueError(f"Unsupported HTTP method: {method}")

            response.raise_for_status()
            return response.json()

        except requests.exceptions.ConnectionError:
            self.logger.warning(f"LLM service not available at {url}, falling back to local assistant")
            return {"error": "service_unavailable", "fallback": True}
        except requests.exceptions.Timeout:
            self.logger.error(f"LLM service timeout: {url}")
            return {"error": "timeout"}
        except requests.exceptions.RequestException as e:
            self.logger.error(f"LLM service request failed: {e}")
            return {"error": str(e)}

    def health_check(self) -> Dict[str, Any]:
        """Check if LLM service is healthy"""
        return self._make_request('health')

    def query(self, query_text: str) -> Dict[str, Any]:
        """Send query to LLM service"""
        data = {"query": query_text}
        return self._make_request('query', method='POST', data=data)

    def get_info(self) -> Dict[str, Any]:
        """Get LLM service information"""
        return self._make_request('info')

    def test_service(self) -> Dict[str, Any]:
        """Test LLM service"""
        return self._make_request('test', method='POST')


class FallbackLLMClient:
    """Fallback LLM client that uses local assistant when service is unavailable"""

    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.local_assistant = None
        self._initialized = False

    def _ensure_initialized(self):
        """Ensure local assistant is initialized"""
        if not self._initialized:
            try:
                from .model_setup import LocalHealthcareAssistant
                self.local_assistant = LocalHealthcareAssistant()
                self._initialized = True
                self.logger.info("Fallback local assistant initialized")
            except Exception as e:
                self.logger.error(f"Failed to initialize fallback assistant: {e}")

    def query(self, query_text: str) -> Dict[str, Any]:
        """Fallback query using local assistant"""
        self._ensure_initialized()

        if self.local_assistant:
            try:
                response = self.local_assistant.generate_response(query_text)
                return {
                    "query": query_text,
                    "response": response,
                    "model": "local_fallback",
                    "success": True,
                    "fallback": True
                }
            except Exception as e:
                self.logger.error(f"Fallback query failed: {e}")

        return {
            "query": query_text,
            "error": "No LLM service available and fallback failed",
            "success": False,
            "fallback": True
        }

    def health_check(self) -> Dict[str, Any]:
        """Fallback health check"""
        return {
            "status": "fallback_mode",
            "service": "local_fallback",
            "model": "local_healthcare_assistant"
        }

    def get_info(self) -> Dict[str, Any]:
        """Fallback info"""
        return {
            "service": "local_fallback",
            "status": "active",
            "model_info": {
                "model_name": "Local Healthcare Assistant (Fallback)",
                "status": "fallback_mode"
            }
        }


class LLMClient:
    """Main LLM client with service and fallback support"""

    def __init__(self, service_url: str = None, enable_fallback: bool = True):
        """
        Initialize LLM client with service and fallback

        Args:
            service_url: URL of the LLM service
            enable_fallback: Whether to enable fallback to local assistant
        """
        # Use environment variable if service_url not provided
        if service_url is None:
            service_url = os.environ.get('LLM_SERVICE_URL', "http://llm-service:5001")
        self.service_client = LLMServiceClient(service_url)
        self.fallback_client = FallbackLLMClient() if enable_fallback else None
        self.logger = logging.getLogger(__name__)

    def query(self, query_text: str) -> Dict[str, Any]:
        """Query LLM with fallback support"""
        # Try service first
        result = self.service_client.query(query_text)

        # If service fails and fallback is available, use fallback
        if result.get("error") == "service_unavailable" and self.fallback_client:
            self.logger.info("LLM service unavailable, using fallback")
            result = self.fallback_client.query(query_text)

        return result

    def health_check(self) -> Dict[str, Any]:
        """Check LLM service health"""
        result = self.service_client.health_check()

        if result.get("error") == "service_unavailable" and self.fallback_client:
            result = self.fallback_client.health_check()

        return result

    def get_info(self) -> Dict[str, Any]:
        """Get LLM information"""
        result = self.service_client.get_info()

        if result.get("error") == "service_unavailable" and self.fallback_client:
            result = self.fallback_client.get_info()

        return result

    def test_service(self) -> Dict[str, Any]:
        """Test LLM service"""
        result = self.service_client.test_service()

        if result.get("error") == "service_unavailable" and self.fallback_client:
            # For testing, return fallback info
            return {
                "service": "fallback_test",
                "status": "fallback_mode",
                "test_results": {"total_prompts": 0, "successful_responses": 0}
            }

        return result
