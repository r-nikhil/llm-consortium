import logging
import os
from flask import Flask, render_template, request, jsonify
from llm_consortium import ConsortiumOrchestrator, DEFAULT_SYSTEM_PROMPT
import asyncio

# Configure logging
logging.basicConfig(level=logging.DEBUG,
                   format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Verify API key is available
if not os.environ.get("ANTHROPIC_API_KEY"):
    logger.error("ANTHROPIC_API_KEY not found in environment variables")
    raise RuntimeError("ANTHROPIC_API_KEY is required to run this application")

# Configure models
DEFAULT_MODELS = [
    "anthropic/claude-3-haiku",  # Using Claude Haiku for both generation and judging
]

JUDGE_MODEL = "anthropic/claude-3-haiku"

# Custom system prompt for our use case
SYSTEM_PROMPT = """You are part of a model consortium tasked with analyzing and providing insights on various topics. 
Your responses should be well-reasoned and include:

1. A thought process explaining your reasoning
2. A clear final answer
3. A confidence level (0-1) indicating how certain you are of your response

Please structure your response using XML tags as follows:

<thought_process>
[Your detailed reasoning]
</thought_process>

<answer>
[Your final response]
</answer>

<confidence>
[Your confidence level from 0 to 1]
</confidence>
"""

@app.route('/')
def index():
    """Render the main page."""
    return render_template('index.html')

@app.route('/process', methods=['POST'])
async def process_prompt():
    """Process the prompt using the consortium."""
    try:
        prompt = request.json.get('prompt')
        if not prompt:
            return jsonify({'error': 'No prompt provided'}), 400

        logger.info(f"Processing prompt: {prompt[:100]}...")  # Log first 100 chars of prompt

        # Create orchestrator with custom settings
        orchestrator = ConsortiumOrchestrator(
            models=DEFAULT_MODELS,
            system_prompt=SYSTEM_PROMPT,
            confidence_threshold=0.8,
            max_iterations=2,  # Reduced iterations since we're using one model
            arbiter=JUDGE_MODEL
        )

        # Run the orchestration
        try:
            # Create a new event loop for async operations
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            result = await orchestrator.orchestrate(prompt)
            
            logger.info("Successfully processed prompt")
            logger.debug(f"Result synthesis confidence: {result['synthesis']['confidence']}")
            
            return jsonify({
                'success': True,
                'result': result
            })
        except Exception as e:
            logger.exception("Error during orchestration")
            return jsonify({
                'success': False,
                'error': f"Orchestration error: {str(e)}"
            }), 500
        finally:
            loop.close()

    except Exception as e:
        logger.exception("Error processing request")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
