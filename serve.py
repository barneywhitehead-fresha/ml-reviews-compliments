"""
Local Development Server for Review Classifier

Run with: python serve.py
Test with: curl -X POST http://localhost:8080/invocations -H "Content-Type: application/json" -d '{"reviews": ["Great service!"]}'

This server mimics the SageMaker inference API for local testing.
"""

import json
import logging
from http.server import HTTPServer, BaseHTTPRequestHandler
from typing import Optional

from inference import (
    ReviewClassifier,
    input_fn,
    predict_fn,
    output_fn
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global model instance
_model: Optional[ReviewClassifier] = None


def get_model() -> ReviewClassifier:
    """Get or create the model singleton."""
    global _model
    if _model is None:
        logger.info("Loading model...")
        _model = ReviewClassifier()
    return _model


class SageMakerHandler(BaseHTTPRequestHandler):
    """HTTP request handler mimicking SageMaker inference API."""

    def _set_headers(self, status_code: int = 200, content_type: str = "application/json"):
        """Set response headers."""
        self.send_response(status_code)
        self.send_header("Content-Type", content_type)
        self.end_headers()

    def do_GET(self):
        """Handle GET requests."""
        if self.path == "/ping":
            # Health check endpoint
            model = get_model()
            health = model.health_check()
            
            if health["status"] == "healthy":
                self._set_headers(200)
            else:
                self._set_headers(503)
            
            self.wfile.write(json.dumps(health).encode())
        
        elif self.path == "/execution-parameters":
            # Return execution parameters (optional SageMaker endpoint)
            self._set_headers(200)
            params = {
                "MaxConcurrentTransforms": 4,
                "BatchStrategy": "MULTI_RECORD",
                "MaxPayloadInMB": 6
            }
            self.wfile.write(json.dumps(params).encode())
        
        else:
            self._set_headers(404)
            self.wfile.write(json.dumps({"error": "Not found"}).encode())

    def do_POST(self):
        """Handle POST requests."""
        if self.path == "/invocations":
            try:
                # Read request body
                content_length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_length).decode("utf-8")
                
                # Get content type
                content_type = self.headers.get("Content-Type", "application/json")
                
                # Get accept type
                accept = self.headers.get("Accept", "application/json")
                
                # Process request through SageMaker handlers
                model = get_model()
                input_data = input_fn(body, content_type)
                predictions = predict_fn(input_data, model)
                output = output_fn(predictions, accept)
                
                self._set_headers(200, accept)
                self.wfile.write(output.encode())
                
            except ValueError as e:
                logger.error(f"Validation error: {e}")
                self._set_headers(400)
                self.wfile.write(json.dumps({"error": str(e)}).encode())
                
            except Exception as e:
                logger.error(f"Server error: {e}", exc_info=True)
                self._set_headers(500)
                self.wfile.write(json.dumps({"error": "Internal server error"}).encode())
        
        else:
            self._set_headers(404)
            self.wfile.write(json.dumps({"error": "Not found"}).encode())

    def log_message(self, format, *args):
        """Override to use our logger."""
        logger.info("%s - %s", self.address_string(), format % args)


def run_server(host: str = "0.0.0.0", port: int = 8080):
    """
    Run the local development server.
    
    Args:
        host: Host to bind to
        port: Port to listen on
    """
    # Pre-load the model
    logger.info("Pre-loading model...")
    get_model()
    
    # Start server
    server_address = (host, port)
    httpd = HTTPServer(server_address, SageMakerHandler)
    
    logger.info(f"Starting server on http://{host}:{port}")
    logger.info("Endpoints:")
    logger.info("  GET  /ping               - Health check")
    logger.info("  POST /invocations        - Run inference")
    logger.info("")
    logger.info("Example request:")
    logger.info(f'  curl -X POST http://localhost:{port}/invocations \\')
    logger.info('    -H "Content-Type: application/json" \\')
    logger.info('    -d \'{"reviews": ["Great service, very professional!"]}\'')
    logger.info("")
    
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        logger.info("Server stopped")
        httpd.shutdown()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Local development server for review classifier")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8080, help="Port to listen on")
    
    args = parser.parse_args()
    run_server(args.host, args.port)
