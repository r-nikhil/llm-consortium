import os
import logging
import asyncio
from typing import Dict, List, Optional, Any
from datetime import datetime
import re
import pathlib
import click
import sqlite_utils

# Configure logging
logging.basicConfig(level=logging.DEBUG,
                   format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def user_dir() -> pathlib.Path:
    """Get or create user directory for storing application data."""
    llm_user_path = os.environ.get("LLM_USER_PATH")
    if llm_user_path:
        path = pathlib.Path(llm_user_path)
    else:
        path = pathlib.Path(click.get_app_dir("io.datasette.llm"))
    path.mkdir(exist_ok=True, parents=True)
    return path

def logs_db_path() -> pathlib.Path:
    """Get path to logs database."""
    return user_dir() / "logs.db"

class DatabaseConnection:
    _instance: Optional['DatabaseConnection'] = None
    
    def __init__(self):
        self.db = sqlite_utils.Database(logs_db_path())
    
    @classmethod
    def get_connection(cls) -> sqlite_utils.Database:
        """Get singleton database connection."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance.db

def log_response(response: Dict[str, Any], model: str):
    """Log model response to database and log file."""
    try:
        db = DatabaseConnection.get_connection()
        # Create logs table if it doesn't exist
        if "logs" not in db.table_names():
            db["logs"].create({
                "timestamp": str,
                "model": str,
                "response": str,
                "confidence": float
            }, pk="timestamp")
        
        # Log the response
        db["logs"].insert({
            "timestamp": datetime.utcnow().isoformat(),
            "model": model,
            "response": str(response.get("response", "")),
            "confidence": float(response.get("confidence", 0))
        })
        logger.debug(f"Response from {model} logged to database")
    except Exception as e:
        logger.error(f"Error logging to database: {e}")

class ConsortiumOrchestrator:
    def __init__(
        self,
        models: List[str],
        system_prompt: Optional[str] = None,
        confidence_threshold: float = 0.8,
        max_iterations: int = 3,
        arbiter: Optional[str] = None,
    ):
        self.models = models
        self.system_prompt = system_prompt
        self.confidence_threshold = confidence_threshold
        self.max_iterations = max_iterations
        self.arbiter = arbiter
        self.iteration_history: List[Dict[str, Any]] = []

    async def orchestrate(self, prompt: str) -> Dict[str, Any]:
        """Main orchestration logic for getting and synthesizing model responses."""
        iteration_count = 0
        final_result = None
        original_prompt = prompt

        while iteration_count < self.max_iterations:
            iteration_count += 1
            logger.debug(f"Starting iteration {iteration_count}")

            # Get responses from all models
            model_responses = await self._get_model_responses(prompt)
            
            # Have arbiter synthesize responses
            synthesis = await self._synthesize_responses(original_prompt, model_responses)
            
            # Store iteration context
            self.iteration_history.append({
                "synthesis": synthesis,
                "model_responses": model_responses
            })

            if synthesis["confidence"] >= self.confidence_threshold:
                final_result = synthesis
                break

            # Prepare next iteration if needed
            prompt = self._prepare_next_iteration(original_prompt, synthesis)

        if final_result is None:
            final_result = synthesis

        return {
            "original_prompt": original_prompt,
            "model_responses": model_responses,
            "synthesis": final_result,
            "metadata": {
                "models_used": self.models,
                "arbiter": self.arbiter,
                "timestamp": datetime.utcnow().isoformat(),
                "iteration_count": iteration_count
            }
        }

    async def _get_model_responses(self, prompt: str) -> List[Dict[str, Any]]:
        """Get responses from all models in parallel."""
        try:
            from anthropic import AsyncAnthropic
            from openai import AsyncOpenAI

            anthropic_client = AsyncAnthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
            openai_client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
            
            async def get_openai_response(model: str, prompt: str) -> Dict[str, Any]:
                try:
                    response = await openai_client.chat.completions.create(
                        model=model,
                        messages=[
                            {"role": "system", "content": self.system_prompt},
                            {"role": "user", "content": prompt}
                        ],
                        temperature=0.7
                    )
                    text = response.choices[0].message.content
                    confidence = self._extract_confidence(text)
                    
                    result = {
                        "model": model,
                        "response": text,
                        "confidence": confidence
                    }
                    log_response(result, model)
                    return result
                except Exception as e:
                    logger.error(f"Error getting OpenAI response: {e}")
                    return {"model": model, "error": str(e)}

            async def get_anthropic_response(model: str, prompt: str) -> Dict[str, Any]:
                try:
                    response = await anthropic_client.messages.create(
                        model=model,
                        max_tokens=1024,
                        temperature=0.7,
                        system=self.system_prompt,
                        messages=[{"role": "user", "content": prompt}]
                    )
                    text = response.content[0].text
                    confidence = self._extract_confidence(text)
                    
                    result = {
                        "model": model,
                        "response": text,
                        "confidence": confidence
                    }
                    log_response(result, model)
                    return result
                except Exception as e:
                    logger.error(f"Error getting Anthropic response: {e}")
                    return {"model": model, "error": str(e)}

            async def get_model_response(model: str) -> Dict[str, Any]:
                if model == "gpt-4o":
                    return await get_openai_response(model, prompt)
                else:
                    return await get_anthropic_response(model, prompt)

            tasks = [get_model_response(model) for model in self.models]
            return await asyncio.gather(*tasks)
            
        except Exception as e:
            logger.error(f"Error in _get_model_responses: {e}")
            return [{"model": model, "error": str(e)} for model in self.models]

    async def _synthesize_responses(self, original_prompt: str, responses: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Have the arbiter model synthesize and evaluate responses."""
        try:
            from anthropic import AsyncAnthropic
            client = AsyncAnthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

            # Format responses for the arbiter
            formatted_responses = "\n\n".join([
                f"Model: {r['model']}\nResponse: {r.get('response', 'Error: ' + r.get('error', ''))}"
                for r in responses
            ])

            arbiter_prompt = f"""As an expert judge, analyze and synthesize these model responses:

Original Prompt: {original_prompt}

Model Responses:
{formatted_responses}

Provide your synthesis following this structure:
1. Analyze the strengths and weaknesses of each response
2. Synthesize a comprehensive answer that combines the best insights
3. Assess confidence in the synthesis (0-1)
4. Note any important dissenting views
5. Suggest specific areas for refinement if needed

Format your response using these XML tags:
<synthesis>[Your synthesized response]</synthesis>
<confidence>[0-1 confidence score]</confidence>
<analysis>[Your analysis of the responses]</analysis>
<dissent>[Notable dissenting views]</dissent>
<needs_iteration>true/false</needs_iteration>
<refinement_areas>[Areas needing more exploration]</refinement_areas>"""

            # Use the specified arbiter model (Claude-3-5-haiku-latest by default)
            arbiter_model = self.arbiter if self.arbiter else "claude-3-5-haiku-latest"
            
            response = await client.messages.create(
                model=arbiter_model,
                max_tokens=2048,
                temperature=0.7,
                system="You are an expert judge tasked with analyzing and synthesizing multiple AI responses.",
                messages=[{"role": "user", "content": arbiter_prompt}]
            )

            text = response.content[0].text
            result = self._parse_arbiter_response(text)
            log_response({"response": text, "confidence": result["confidence"]}, arbiter_model)
            return result

        except Exception as e:
            logger.error(f"Error in _synthesize_responses: {e}")
            return {
                "synthesis": "Error synthesizing responses",
                "confidence": 0,
                "analysis": str(e),
                "dissent": "",
                "needs_iteration": False,
                "refinement_areas": []
            }

    def _parse_arbiter_response(self, text: str) -> Dict[str, Any]:
        """Parse the arbiter's response into structured data."""
        sections = {
            "synthesis": r"<synthesis>(.*?)</synthesis>",
            "confidence": r"<confidence>(.*?)</confidence>",
            "analysis": r"<analysis>(.*?)</analysis>",
            "dissent": r"<dissent>(.*?)</dissent>",
            "needs_iteration": r"<needs_iteration>(.*?)</needs_iteration>",
            "refinement_areas": r"<refinement_areas>(.*?)</refinement_areas>"
        }

        result = {}
        for key, pattern in sections.items():
            match = re.search(pattern, text, re.DOTALL)
            if match:
                value = match.group(1).strip()
                if key == "confidence":
                    try:
                        value = float(value)
                    except ValueError:
                        value = 0.5
                elif key == "needs_iteration":
                    value = value.lower() == "true"
                elif key == "refinement_areas":
                    value = [area.strip() for area in value.split("\n") if area.strip()]
                result[key] = value
            else:
                result[key] = "" if key not in ["confidence", "needs_iteration"] else (0.5 if key == "confidence" else False)

        return result

    def _extract_confidence(self, text: str) -> float:
        """Extract confidence value from model response."""
        confidence_pattern = r"<confidence>(0?\.\d+|1\.0?)</confidence>"
        match = re.search(confidence_pattern, text)
        if match:
            try:
                return float(match.group(1))
            except ValueError:
                pass
        return 0.5

    def _prepare_next_iteration(self, original_prompt: str, last_synthesis: Dict[str, Any]) -> str:
        """Prepare the prompt for the next iteration based on current results."""
        return f"""Previous synthesis: {last_synthesis['synthesis']}

Areas needing refinement:
{chr(10).join(f"- {area}" for area in last_synthesis['refinement_areas'])}

Original prompt: {original_prompt}

Please provide a new response addressing these refinement areas."""

# Initialize logging
logger.debug("llm_consortium module initialized")
