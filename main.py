import logging
import os
from flask import Flask, render_template, request, jsonify
from llm_consortium import ConsortiumOrchestrator
import asyncio

# Configure logging
logging.basicConfig(level=logging.DEBUG,
                   format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Verify API keys are available
if not os.environ.get("ANTHROPIC_API_KEY"):
    logger.error("ANTHROPIC_API_KEY not found in environment variables")
    raise RuntimeError("ANTHROPIC_API_KEY is required to run this application")

if not os.environ.get("OPENAI_API_KEY"):
    logger.error("OPENAI_API_KEY not found in environment variables")
    raise RuntimeError("OPENAI_API_KEY is required to run this application")

# Configure models for response generation
# the newest OpenAI models are "gpt-4o" and "o1" which were released after May 13, 2024.
# do not change this unless explicitly requested by the user
DEFAULT_MODELS = [
    "gpt-4o",  # OpenAI's latest GPT-4 model
    "o1-mini"       # OpenAI's latest O1 model
]

JUDGE_MODEL = "claude-3-5-haiku-latest"  # Using Haiku as judge

logger.info("Configured models:")
for model in DEFAULT_MODELS:
    logger.info(f"- Response model: {model}")
logger.info(f"Judge model: {JUDGE_MODEL}")

# Custom system prompt for our use case
SYSTEM_PROMPT = """Please follow these steps when formulating your response:

1. Begin by carefully considering the specific instructions provided.

2. Write your thought process inside <thought_process> tags. In this section:
   - List key aspects that are relevant to the query
   - Identify potential challenges or limitations
   - Consider how the response instructions affect your approach
   - Explore different angles, consider potential challenges, and explain your logic step-by-step

3. After your thought process, provide your confidence level on a scale from 0 to 1, where 0 represents no confidence and 1 represents absolute certainty. Use <confidence> tags for this.

4. Finally, present your answer within <answer> tags.

Your response should follow this structure:

<thought_process>
[Your detailed thought process, exploring various aspects of the problem]
</thought_process>

<answer>
[Your final, well-considered answer to the query]
</answer>

<confidence>
[Your confidence level from 0 to 1]
</confidence>

Remember to be thorough in your reasoning, clear in your explanations, and precise in your confidence assessment. Your contribution is valuable to the consortium's collaborative problem-solving efforts."""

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

        # Create orchestrator with custom settings for multi-model synthesis
        orchestrator = ConsortiumOrchestrator(
            models=DEFAULT_MODELS,
            system_prompt=SYSTEM_PROMPT,
            confidence_threshold=0.8,
            max_iterations=3,  # Allow more iterations for better consensus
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