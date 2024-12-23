import logging
from flask import Flask, render_template, request, jsonify
from llm_consortium import ConsortiumOrchestrator
import asyncio

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Default models to use in the consortium
DEFAULT_MODELS = [
    "claude-3-opus-20240229",
    "claude-3-sonnet-20240229",
    "gpt-4",
    "gemini-pro"
]

@app.route('/')
def index():
    """Render the main page."""
    return render_template('index.html')

@app.route('/process', methods=['POST'])
def process_prompt():
    """Process the prompt using the consortium."""
    try:
        prompt = request.json.get('prompt')
        if not prompt:
            return jsonify({'error': 'No prompt provided'}), 400

        # Create orchestrator with default settings
        orchestrator = ConsortiumOrchestrator(
            models=DEFAULT_MODELS,
            confidence_threshold=0.8,
            max_iterations=3
        )

        # Run the orchestration
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        result = loop.run_until_complete(orchestrator.orchestrate(prompt))
        loop.close()

        return jsonify({
            'success': True,
            'result': result
        })

    except Exception as e:
        logger.exception("Error processing prompt")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
