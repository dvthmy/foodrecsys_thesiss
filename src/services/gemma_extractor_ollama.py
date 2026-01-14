"""Gemma local model service using Ollama for efficient inference.

Uses Google's Gemma 3 1B Instruct model via Ollama
to analyze dish descriptions and extract ingredient lists locally with
simpler setup and better compatibility than llama-cpp-python.

Design Principle:
- Gemma: Local text/description-based ingredient extraction
- Ollama: Simple local model serving with HTTP API
- No API key required - runs entirely on local hardware
"""

import json
import logging
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

try:
    import ollama
except ImportError:
    ollama = None  # type: ignore
    logger = logging.getLogger(__name__)
    logger.warning(
        "ollama not installed. Install with: pip install ollama"
    )

# Configure logger for this module
logger = logging.getLogger(__name__)


class GemmaExtractorOllama:
    """Service for extracting ingredients using Gemma via Ollama.

    This implementation uses Ollama to serve Gemma 3 1B model.
    Requires Ollama server running and model pulled first.

    Example:
        Pull model first:
        ```bash
        ollama pull gemma3:1b
        ```

        Then use:
        ```python
        extractor = GemmaExtractorOllama(
            model="gemma3:1b"
        )
        result = extractor.extract_from_description("Vietnamese phở...")
        ```
    """

    # Default Ollama model name
    DEFAULT_MODEL = "gemma-3-1b-it-Q8_0"

    # Prompt template for Pass 1: Strict extraction
    PASS1_PROMPT = """Extract ONLY ingredients that are EXPLICITLY mentioned in this food dish description.

Description: {description}

Extract ONLY ingredients that are EXPLICITLY mentioned.

Do NOT infer.
Do NOT add common ingredients.
If unsure, omit the ingredient.

Return ONLY valid JSON:
{{
    "dish_name": "Name of the dish if mentioned, otherwise 'Unknown Dish'",
    "ingredients": ["ingredient1", "ingredient2", ...],
    "cuisine": "Name of the country or regional cuisine (e.g., 'vietnamese', 'italian', 'sichuan'), or null if not identifiable",
    "confidence": "high" | "medium" | "low"
}}

CRITICAL GUIDELINES FOR INGREDIENTS:
- Extract ONLY ingredients that are EXPLICITLY mentioned in the description text
- Do NOT infer, assume, or add common ingredients that are not mentioned
- Do NOT add generic ingredients like "salt", "pepper", "water", "oil" unless they are explicitly stated
- If an ingredient is mentioned, extract it (including optional ones marked as "optional")
- Extract specific ingredient names exactly as mentioned, but normalize format:
  * Main ingredients (meats, vegetables, grains, starches) - only if explicitly mentioned
  * Sauces and condiments (e.g., "soy sauce", "fish sauce") - only if explicitly mentioned
  * Garnishes and toppings (e.g., "cilantro", "fried shallots") - only if explicitly mentioned
  * Seasonings and spices - ONLY if explicitly mentioned in the description (do NOT add default salt/pepper)
- Use lowercase for ingredient names
- Be specific with ingredient names (keep modifiers like "ground pork", not just "pork" if description says "ground pork")
- Remove quantities and measurements, keep only the ingredient name
- If the description mentions "with X" or "featuring X", extract X as an ingredient
- If the description says "seasoned with X", extract X as an ingredient

WHAT NOT TO DO:
- Do NOT infer common ingredients (e.g., do NOT add "dough" just because description mentions "pizza")
- Do NOT add ingredients based on dish name alone
- Do NOT add generic cooking ingredients unless explicitly mentioned (no default salt, pepper, water, oil)
- Do NOT extract cooking methods or techniques as ingredients (e.g., "stir-fried" is not an ingredient)
- Do NOT extract serving suggestions or accompaniments unless they are part of the dish itself

Guidelines for cuisine:
- ONLY return a real, recognized country name (e.g., "vietnamese", "japanese", "mexican") or regional cuisine name (e.g., "sichuan", "cantonese", "cajun")
- Use lowercase for cuisine names
- If you cannot confidently identify the cuisine or the dish is fusion/international, return null
- Do NOT make up cuisine names - if unsure, return null

Respond with ONLY the JSON object, no additional text."""

    # Prompt template for Pass 2: Find missed ingredients
    PASS2_PROMPT = """You previously extracted the following ingredients:

{ingredients_from_pass1}

Now review the ORIGINAL description again:

Description: {description}

List any ingredients that are EXPLICITLY mentioned
but were possibly missed before.

Rules:
- ONLY list additional ingredients
- Do NOT repeat existing ones
- Do NOT infer
- If none, return an empty list

Return ONLY valid JSON:
{{
    "additional_ingredients": []
}}"""

    # Prompt template for ingredient extraction from text descriptions - SAME AS Transformers version (kept for backward compatibility)
    TEXT_PROMPT = """Extract ONLY ingredients that are EXPLICITLY mentioned in this food dish description.

Description: {description}

Return a JSON object with the following structure:
{{
    "dish_name": "Name of the dish if mentioned, otherwise 'Unknown Dish'",
    "ingredients": ["ingredient1", "ingredient2", ...],
    "cuisine": "Name of the country or regional cuisine (e.g., 'vietnamese', 'italian', 'sichuan'), or null if not identifiable",
    "confidence": "high" | "medium" | "low"
}}

CRITICAL GUIDELINES FOR INGREDIENTS:
- Extract ONLY ingredients that are EXPLICITLY mentioned in the description text
- Do NOT infer, assume, or add common ingredients that are not mentioned
- Do NOT add generic ingredients like "salt", "pepper", "water", "oil" unless they are explicitly stated
- If an ingredient is mentioned, extract it (including optional ones marked as "optional")
- Extract specific ingredient names exactly as mentioned, but normalize format:
  * Main ingredients (meats, vegetables, grains, starches) - only if explicitly mentioned
  * Sauces and condiments (e.g., "soy sauce", "fish sauce") - only if explicitly mentioned
  * Garnishes and toppings (e.g., "cilantro", "fried shallots") - only if explicitly mentioned
  * Seasonings and spices - ONLY if explicitly mentioned in the description (do NOT add default salt/pepper)
- Use lowercase for ingredient names
- Be specific with ingredient names (keep modifiers like "ground pork", not just "pork" if description says "ground pork")
- Remove quantities and measurements, keep only the ingredient name
- If the description mentions "with X" or "featuring X", extract X as an ingredient
- If the description says "seasoned with X", extract X as an ingredient

WHAT NOT TO DO:
- Do NOT infer common ingredients (e.g., do NOT add "dough" just because description mentions "pizza")
- Do NOT add ingredients based on dish name alone
- Do NOT add generic cooking ingredients unless explicitly mentioned (no default salt, pepper, water, oil)
- Do NOT extract cooking methods or techniques as ingredients (e.g., "stir-fried" is not an ingredient)
- Do NOT extract serving suggestions or accompaniments unless they are part of the dish itself

Guidelines for cuisine:
- ONLY return a real, recognized country name (e.g., "vietnamese", "japanese", "mexican") or regional cuisine name (e.g., "sichuan", "cantonese", "cajun")
- Use lowercase for cuisine names
- If you cannot confidently identify the cuisine or the dish is fusion/international, return null
- Do NOT make up cuisine names - if unsure, return null

Respond with ONLY the JSON object, no additional text."""

    def __init__(
        self,
        model: str | None = None,
        base_url: str = "http://localhost:11434",
        preload: bool = False,
    ):
        """Initialize the Gemma extractor with Ollama.

        Args:
            model: Ollama model name or path to GGUF file. Defaults to "gemma3:1b".
                If a GGUF file path is provided (ends with .gguf), it will be
                automatically imported into Ollama if not already available.
            base_url: Ollama server URL. Defaults to "http://localhost:11434".
            preload: Check model availability immediately. Otherwise lazy check.

        Raises:
            ImportError: If ollama is not installed.
            ConnectionError: If Ollama server is not running.
            ValueError: If model is not available locally or GGUF import fails.
        """
        if ollama is None:
            raise ImportError(
                "ollama not installed. "
                "Install with: pip install ollama"
            )

        # Set base_url first (needed by _import_gguf_to_ollama)
        self._base_url = base_url
        self._client = None
        
        # Check if model is a GGUF file path
        model_input = model or self.DEFAULT_MODEL
        if isinstance(model_input, str) and model_input.endswith('.gguf'):
            # It's a GGUF file path - import it into Ollama
            gguf_path = Path(model_input)
            if not gguf_path.exists():
                raise ValueError(f"GGUF file not found: {gguf_path}")
            
            model_name = self._get_model_name_from_gguf(gguf_path)
            logger.info(
                "Detected GGUF file path: %s, will import as model: %s",
                gguf_path,
                model_name,
            )
            
            # Import GGUF into Ollama if not already available
            self._model = self._import_gguf_to_ollama(gguf_path, model_name)
        else:
            # It's a model name (backward compatible)
            self._model = model_input

        logger.info(
            "Initializing GemmaExtractorOllama with model=%s, base_url=%s",
            self._model,
            self._base_url,
        )

        if preload:
            self._check_model_availability()

    def _get_model_name_from_gguf(self, gguf_path: Path) -> str:
        """Generate model name from GGUF filename.
        
        Args:
            gguf_path: Path to GGUF file.
            
        Returns:
            Model name derived from filename (without .gguf extension).
        """
        # Get filename without extension, keep full name
        model_name = gguf_path.stem
        logger.debug("Generated model name '%s' from GGUF file: %s", model_name, gguf_path)
        return model_name
    
    def _import_gguf_to_ollama(self, gguf_path: Path, model_name: str) -> str:
        """Import GGUF file into Ollama.
        
        Creates a Modelfile and imports the GGUF into Ollama if not already available.
        
        Args:
            gguf_path: Path to GGUF file (must exist).
            model_name: Name to use for the model in Ollama.
            
        Returns:
            Model name (same as input, for consistency).
            
        Raises:
            ValueError: If GGUF file doesn't exist or import fails.
            ConnectionError: If Ollama server is not accessible.
        """
        if not gguf_path.exists():
            raise ValueError(f"GGUF file not found: {gguf_path}")
        
        # Check if model already exists
        try:
            base_url = getattr(self, '_base_url', 'http://localhost:11434')
            if base_url == "http://localhost:11434":
                models_response = ollama.list()
                if hasattr(models_response, 'models'):
                    model_list = models_response.models
                    existing_names = [m.model for m in model_list if hasattr(m, 'model')]
                elif isinstance(models_response, dict):
                    model_list = models_response.get("models", [])
                    existing_names = [m.get("model") or m.get("name") if isinstance(m, dict) else (m.model if hasattr(m, 'model') else str(m)) for m in model_list]
                else:
                    existing_names = []
            else:
                import requests
                response = requests.get(f"{base_url}/api/tags")
                response.raise_for_status()
                existing_names = [m.get("name") or m.get("model") for m in response.json().get("models", [])]
            
            # Normalize model names for comparison (remove :latest tag)
            normalized_existing = [name.split(':')[0] for name in existing_names]
            if model_name in normalized_existing or model_name in existing_names:
                logger.info("Model '%s' already exists in Ollama, skipping import", model_name)
                return model_name
        except Exception as e:
            logger.warning("Failed to check existing models, will attempt import: %s", e)
        
        # Create Modelfile
        modelfile_content = f"""FROM {gguf_path.resolve()}
TEMPLATE \"\"\"<start_of_turn>user
{{{{ .Prompt }}}}<end_of_turn>
<start_of_turn>model
\"\"\"
PARAMETER stop "<end_of_turn>"
PARAMETER stop "<start_of_turn>"
"""
        
        # Write Modelfile to temporary file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.modelfile', delete=False, encoding='utf-8') as f:
            modelfile_path = Path(f.name)
            f.write(modelfile_content)
        
        try:
            # Run ollama create command
            logger.info("Importing GGUF file '%s' into Ollama as model '%s'...", gguf_path, model_name)
            cmd = ["ollama", "create", model_name, "-f", str(modelfile_path)]
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding='utf-8',
                errors='replace',  # Replace invalid UTF-8 chars instead of failing
                timeout=300,  # 5 minute timeout
            )
            
            if result.returncode != 0:
                error_msg = result.stderr or result.stdout or "Unknown error"
                raise ValueError(
                    f"Failed to import GGUF into Ollama: {error_msg}\n"
                    f"Command: {' '.join(cmd)}"
                )
            
            logger.info("Successfully imported GGUF file as model '%s'", model_name)
            return model_name
            
        except subprocess.TimeoutExpired:
            raise ValueError(f"Timeout while importing GGUF file (took >5 minutes)")
        except FileNotFoundError:
            raise ConnectionError(
                "Ollama command not found. Make sure Ollama is installed and in PATH."
            )
        except Exception as e:
            raise ValueError(f"Failed to import GGUF into Ollama: {e}")
        finally:
            # Clean up temporary Modelfile
            try:
                modelfile_path.unlink()
            except Exception:
                pass
    
    def _get_client(self):
        """Get or create Ollama client."""
        if self._client is None:
            try:
                # Try to use default client (connects to localhost:11434)
                # If base_url is different, we'll need to use requests directly
                if self._base_url != "http://localhost:11434":
                    import requests
                    # For custom base_url, we'll use requests in extract_from_description
                    self._client = None
                else:
                    # Use default ollama client
                    self._client = ollama
            except Exception as e:
                logger.error("Failed to initialize Ollama client: %s", e)
                raise ConnectionError(
                    f"Failed to connect to Ollama server at {self._base_url}. "
                    f"Make sure Ollama is running. Error: {e}"
                )
        return self._client

    def _check_model_availability(self) -> None:
        """Check if model is available locally.
        
        If model is a GGUF path, it will be imported automatically.
        """
        try:
            # List available models
            if self._base_url == "http://localhost:11434":
                models_response = ollama.list()
                # ollama.list() returns ListResponse object with 'models' attribute
                # Each model is a Model object with 'model' attribute (not 'name')
                if hasattr(models_response, 'models'):
                    model_list = models_response.models
                    model_names = [m.model for m in model_list if hasattr(m, 'model')]
                elif isinstance(models_response, dict):
                    # Fallback: if it's a dict
                    model_list = models_response.get("models", [])
                    model_names = [m.get("model") or m.get("name") if isinstance(m, dict) else (m.model if hasattr(m, 'model') else str(m)) for m in model_list]
                else:
                    model_names = []
            else:
                # For custom base_url, use requests
                import requests
                response = requests.get(f"{self._base_url}/api/tags")
                response.raise_for_status()
                model_names = [m.get("name") or m.get("model") for m in response.json().get("models", [])]

            # Normalize model names for comparison (remove :latest tag)
            normalized_model_names = [name.split(':')[0] for name in model_names]
            normalized_model = self._model.split(':')[0]
            
            if normalized_model not in normalized_model_names and self._model not in model_names:
                raise ValueError(
                    f"Model '{self._model}' not found locally. "
                    f"Available models: {', '.join(model_names) if model_names else 'none'}. "
                    f"Please pull the model first: ollama pull {self._model}"
                )
            logger.info("Model %s is available", self._model)
        except ConnectionError:
            raise ConnectionError(
                f"Cannot connect to Ollama server at {self._base_url}. "
                f"Make sure Ollama is running: ollama serve"
            )
        except Exception as e:
            logger.error("Failed to check model availability: %s", e)
            raise

    @property
    def device(self) -> str:
        """Get the device type (Ollama handles device selection automatically)."""
        # Ollama automatically uses GPU if available, otherwise CPU
        return "auto"

    def _ollama_chat(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> dict[str, Any]:
        """Call Ollama and parse JSON response.

        Args:
            prompt: Formatted prompt (already includes Gemma chat template).
            max_tokens: Maximum number of tokens to generate.
            temperature: Sampling temperature.
            top_p: Nucleus sampling parameter.

        Returns:
            Parsed JSON dictionary from model response.

        Raises:
            ConnectionError: If Ollama server is not accessible.
            ValueError: If response cannot be parsed.
        """
        logger.debug("Calling Ollama with prompt (first 200 chars): %s...", prompt[:200])

        try:
            # Generate response using Ollama
            if self._base_url == "http://localhost:11434":
                # Use default ollama client
                response = ollama.generate(
                    model=self._model,
                    prompt=prompt,
                    options={
                        "num_predict": max_tokens,
                        "temperature": temperature,
                        "top_p": top_p,
                        "repeat_penalty": 1.1,
                        "stop": ["</s>", "<end_of_turn>", "\n<start_of_turn>"],
                    },
                )
                # ollama.generate returns dict with 'response' key
                response_text = response.get("response", "") if isinstance(response, dict) else str(response)
            else:
                # For custom base_url, use requests
                import requests
                response = requests.post(
                    f"{self._base_url}/api/generate",
                    json={
                        "model": self._model,
                        "prompt": prompt,
                        "options": {
                            "num_predict": max_tokens,
                            "temperature": temperature,
                            "top_p": top_p,
                            "repeat_penalty": 1.1,
                            "stop": ["</s>", "<end_of_turn>", "\n<start_of_turn>"],
                        },
                    },
                )
                response.raise_for_status()
                # Ollama streaming response - get final response
                full_response = ""
                for line in response.iter_lines():
                    if line:
                        chunk = json.loads(line)
                        if "response" in chunk:
                            full_response += chunk["response"]
                        if chunk.get("done", False):
                            break
                response_text = full_response

            logger.debug("Ollama raw response text:\n%s", response_text)

            # Parse and return the response
            return self._parse_json_response(response_text)

        except ConnectionError:
            raise
        except Exception as e:
            logger.error("Error during Ollama chat: %s", e)
            raise ValueError(f"Failed to call Ollama: {e}")

    def _parse_json_response(self, text: str) -> dict[str, Any]:
        """Parse JSON from model response, handling markdown code blocks.

        Args:
            text: Raw response text from the model.

        Returns:
            Parsed JSON dictionary.

        Raises:
            ValueError: If JSON parsing fails.
        """
        # Decode escape sequences (e.g., \n to actual newline)
        # Handle both literal \n and actual newlines
        if "\\n" in text:
            # Replace literal \n with actual newlines
            text = text.replace("\\n", "\n")
            # Also handle other common escape sequences
            text = text.replace("\\t", "\t")
            text = text.replace("\\r", "\r")
            text = text.replace('\\"', '"')
            text = text.replace("\\'", "'")
        
        # Remove markdown code blocks if present
        text = text.strip()
        if text.startswith("```"):
            # Remove ```json or ``` at start and ``` at end
            text = re.sub(r"^```(?:json)?\s*\n?", "", text)
            text = re.sub(r"\n?```\s*$", "", text)
            text = text.strip()

        # Try to find JSON object if response has extra text
        # Look for pattern starting with { and ending with }
        # Use a more robust pattern that handles nested braces
        json_match = re.search(r"\{.*\}", text, re.DOTALL)
        if json_match:
            text = json_match.group(0)
            # Try to fix incomplete JSON by finding the last complete structure
            # Count braces to see if JSON is complete
            open_braces = text.count('{')
            close_braces = text.count('}')
            if open_braces > close_braces:
                # JSON might be incomplete, try to find the last complete part
                # Find the last complete closing brace
                brace_count = 0
                last_complete_pos = -1
                for i, char in enumerate(text):
                    if char == '{':
                        brace_count += 1
                    elif char == '}':
                        brace_count -= 1
                        if brace_count == 0:
                            last_complete_pos = i
                if last_complete_pos > 0:
                    text = text[:last_complete_pos + 1]

        logger.debug("Cleaned text for JSON parsing:\n%s", text)

        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            logger.error("Failed to parse model response as JSON: %s", e)
            logger.error("Full raw response:\n%s", text)
            # Try to extract partial JSON if possible
            # Look for dish_name and ingredients even if JSON is incomplete
            try:
                # Try to find at least dish_name and ingredients
                dish_name_match = re.search(r'"dish_name"\s*:\s*"([^"]*)"', text)
                ingredients_match = re.search(r'"ingredients"\s*:\s*\[(.*?)\]', text, re.DOTALL)
                
                if dish_name_match or ingredients_match:
                    logger.warning("Attempting to extract partial JSON from incomplete response")
                    dish_name = dish_name_match.group(1) if dish_name_match else "Unknown Dish"
                    ingredients_str = ingredients_match.group(1) if ingredients_match else "[]"
                    # Try to parse ingredients list
                    ingredients = []
                    for match in re.finditer(r'"([^"]*)"', ingredients_str):
                        ingredients.append(match.group(1))
                    
                    return {
                        "dish_name": dish_name,
                        "ingredients": ingredients,
                        "cuisine": None,
                        "confidence": "low"
                    }
            except Exception:
                pass
            
            raise ValueError(
                f"Failed to parse model response as JSON: {e}\nResponse text: {text[:200]}"
            )

    def extract_from_description(
        self,
        description: str,
        max_tokens: int = 512,
        temperature: float = 0.05,
        top_p: float = 0.95,
    ) -> dict[str, Any]:
        """Extract ingredients from a text description.

        This is the primary method for ingredient extraction.
        Uses TEXT_PROMPT (same as gemma_extractor.py) for single-pass extraction.

        Args:
            description: Text description of the dish.
            max_tokens: Maximum number of tokens to generate.
            temperature: Sampling temperature (0.0 = deterministic, 1.0 = creative).
            top_p: Nucleus sampling parameter.

        Returns:
            Dictionary with:
                - dish_name: Extracted or inferred dish name
                - ingredients: List of ingredient names
                - cuisine: Type of cuisine if identifiable
                - confidence: Extraction confidence level
                - source: Always "description"
                - backend: Always "ollama"

        Raises:
            ValueError: If description is empty or model response cannot be parsed.
            ConnectionError: If Ollama server is not accessible.
        """
        if not description or not description.strip():
            raise ValueError("Description cannot be empty")

        logger.info("Extracting ingredients from description: %s...", description[:100])

        # Use TEXT_PROMPT (same as gemma_extractor.py)
        text_prompt = self.TEXT_PROMPT.format(description=description)
        prompt = f"<start_of_turn>user\n{text_prompt}<end_of_turn>\n<start_of_turn>model\n"

        try:
            result = self._ollama_chat(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
            )

            # Validate result is a dictionary
            if not isinstance(result, dict):
                raise ValueError(
                    f"Expected dictionary from model, got {type(result).__name__}"
                )

            # Extract results
            ingredients = (
                result.get("ingredients")
                if isinstance(result.get("ingredients"), list)
                else []
            )
            confidence = (
                result.get("confidence")
                if isinstance(result.get("confidence"), str)
                else "medium"
            )
            dish_name = (
                result.get("dish_name")
                if isinstance(result.get("dish_name"), str)
                else "Unknown Dish"
            )
            cuisine = (
                result.get("cuisine") if isinstance(result.get("cuisine"), str) else None
            )

            logger.info(
                "Extraction completed: %d ingredients, confidence=%s",
                len(ingredients),
                confidence,
            )

            return {
                "dish_name": dish_name or "Unknown Dish",
                "ingredients": ingredients,
                "cuisine": cuisine,
                "confidence": confidence,
                "source": "description",
                "backend": "ollama",  # Mark this as Ollama backend
            }

        except ConnectionError:
            raise
        except Exception as e:
            logger.error("Error during extraction: %s", e)
            raise ValueError(f"Failed to extract ingredients: {e}")


# Singleton instance for reuse
_gemma_extractor_ollama: GemmaExtractorOllama | None = None


def get_gemma_extractor_ollama(
    model: str | None = None,
    base_url: str = "http://localhost:11434",
    preload: bool = False,
) -> GemmaExtractorOllama:
    """Get or create a singleton GemmaExtractorOllama instance.

    This function provides a convenient way to reuse the same extractor
    instance across multiple calls, avoiding repeated model loading.

    Args:
        model: Ollama model name. Only used on first call.
        base_url: Ollama server URL. Only used on first call.
        preload: Check model availability immediately. Only used on first call.

    Returns:
        GemmaExtractorOllama instance.
    """
    global _gemma_extractor_ollama
    if _gemma_extractor_ollama is None:
        _gemma_extractor_ollama = GemmaExtractorOllama(
            model=model, base_url=base_url, preload=preload
        )
    elif preload:
        _gemma_extractor_ollama._check_model_availability()
    return _gemma_extractor_ollama
