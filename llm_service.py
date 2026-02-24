#!/usr/bin/env python3
"""
LLM Service - Standalone healthcare assistant service
Component 6: Deployment and Documentation - Microservices Architecture
"""

import sys
import os
import json
import logging
from pathlib import Path
from flask import Flask, request, jsonify
from flask_cors import CORS

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from llm_finetuning.model_setup import LLMSetup

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Create Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for cross-container communication

# Global LLM instance
llm_setup = None

def initialize_llm():
    """Initialize the LLM with preferred model and fallback options"""
    global llm_setup
    try:
        # Try Qwen first
        logger.info("Attempting to initialize Qwen healthcare LLM...")
        llm_setup = LLMSetup(model_name="qwen-7b")
        if llm_setup.load_model(use_quantization=True):
            logger.info("✅ Qwen LLM service initialized successfully")
            return True
        else:
            logger.warning("❌ Qwen model failed to load, trying fallback...")

            # Fallback to local healthcare assistant
            logger.info("Using local healthcare assistant as fallback...")
            llm_setup = LLMSetup(model_name="local_healthcare_assistant")
            if llm_setup.load_model():
                logger.info("✅ Local healthcare assistant initialized as fallback")
                return True

        logger.error("❌ All LLM initialization attempts failed")
        return False
    except Exception as e:
        logger.error(f"❌ Failed to initialize LLM: {e}")
        return False

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    if llm_setup is None or not llm_setup.is_loaded:
        return jsonify({"status": "unhealthy", "error": "LLM not initialized"}), 503

    return jsonify({
        "status": "healthy",
        "service": "llm-service",
        "model": llm_setup.model_name,
        "device": llm_setup.device
    })

@app.route('/query', methods=['POST'])
def query():
    """Handle healthcare queries"""
    if llm_setup is None or not llm_setup.is_loaded:
        return jsonify({"error": "LLM not initialized"}), 503

    try:
        data = request.get_json()
        if not data or 'query' not in data:
            return jsonify({"error": "Missing 'query' field in request"}), 400

        query_text = data['query']
        logger.info(f"Processing query: {query_text[:50]}...")

        # Generate response
        response = llm_setup.generate_response(query_text)

        if response is None:
            return jsonify({"error": "Failed to generate response"}), 500

        # Get model info
        model_info = llm_setup.get_model_info()

        result = {
            "query": query_text,
            "response": response,
            "model": model_info.get("model_name", llm_setup.model_name),
            "device": llm_setup.device,
            "success": True
        }

        logger.info(f"Query processed successfully: {len(response)} characters")
        return jsonify(result)

    except Exception as e:
        logger.error(f"Error processing query: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/info', methods=['GET'])
def get_info():
    """Get LLM service information"""
    if llm_setup is None or not llm_setup.is_loaded:
        return jsonify({"error": "LLM not initialized"}), 503

    try:
        info = llm_setup.get_model_info()
        return jsonify({
            "service": "llm-service",
            "status": "active",
            "model_info": info,
            "model": llm_setup.model_name,
            "device": llm_setup.device
        })
    except Exception as e:
        logger.error(f"Error getting info: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/test', methods=['POST'])
def test_service():
    """Test the LLM service with sample queries"""
    if llm_setup is None or not llm_setup.is_loaded:
        return jsonify({"error": "LLM not initialized"}), 503

    try:
        # Run basic inference test
        results = llm_setup.test_basic_inference()

        return jsonify({
            "service": "llm-service",
            "test_results": results,
            "status": "completed"
        })

    except Exception as e:
        logger.error(f"Error running tests: {e}")
        return jsonify({"error": str(e)}), 500

@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Endpoint not found"}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Internal server error"}), 500

if __name__ == '__main__':
    # Initialize LLM on startup
    if not initialize_llm():
        logger.error("Failed to initialize LLM service")
        sys.exit(1)

    # Start Flask server
    port = int(os.environ.get('PORT', 5001))
    host = os.environ.get('HOST', '0.0.0.0')

    logger.info(f"Starting LLM service on {host}:{port}")
    app.run(host=host, port=port, debug=False)
