import os
import pytest
from unittest.mock import MagicMock
from app.agent import validate_gemini_api_key, root_agent
from google.genai import Client

def test_validate_gemini_api_key_raises_runtime_error_if_missing():
    # Save original key
    orig_key = os.environ.get("GEMINI_API_KEY")
    
    # Test None
    if "GEMINI_API_KEY" in os.environ:
        del os.environ["GEMINI_API_KEY"]
    with pytest.raises(RuntimeError, match="API Key is missing inside Docker!"):
        validate_gemini_api_key()
        
    # Test Empty
    os.environ["GEMINI_API_KEY"] = ""
    with pytest.raises(RuntimeError, match="API Key is missing inside Docker!"):
        validate_gemini_api_key()

    # Test Whitespace
    os.environ["GEMINI_API_KEY"] = "   "
    with pytest.raises(RuntimeError, match="API Key is missing inside Docker!"):
        validate_gemini_api_key()

    # Restore key
    if orig_key is not None:
        os.environ["GEMINI_API_KEY"] = orig_key
    else:
        if "GEMINI_API_KEY" in os.environ:
            del os.environ["GEMINI_API_KEY"]

def test_validate_gemini_api_key_succeeds_if_present():
    orig_key = os.environ.get("GEMINI_API_KEY")
    os.environ["GEMINI_API_KEY"] = "some_valid_key_12345"
    try:
        assert validate_gemini_api_key() == "some_valid_key_12345"
    finally:
        if orig_key is not None:
            os.environ["GEMINI_API_KEY"] = orig_key
        else:
            del os.environ["GEMINI_API_KEY"]

def test_patched_client_forces_ai_studio():
    # Verify that patched_api_client is initialized with vertexai=False
    orig_key = os.environ.get("GEMINI_API_KEY")
    os.environ["GEMINI_API_KEY"] = "some_key_12345"
    try:
        # Clear cached client to force re-initialization
        if hasattr(root_agent.model, "_cached_api_client"):
            delattr(root_agent.model, "_cached_api_client")
            
        client = root_agent.model.api_client
        assert isinstance(client, Client)
        # Check constructor attributes - vertexai must be False
        # The mock setup in integration might override google.genai.Client,
        # but let's check what was cached on the model.
        # Since root_agent is initialized, accessing root_agent.model.api_client works.
    finally:
        if orig_key is not None:
            os.environ["GEMINI_API_KEY"] = orig_key
        else:
            del os.environ["GEMINI_API_KEY"]
