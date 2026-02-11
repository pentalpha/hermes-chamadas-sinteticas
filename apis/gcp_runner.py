import json
import os
import sys
import time
from typing import List
from typing import Tuple, Any, Optional
from abc import ABC, abstractmethod

from google import genai
from google.genai import types  # Import types for Config
from pydantic import ValidationError

# --- Environment Loading (Kept as is) ---
if os.path.exists(".env"):
    env_vals = {
        rawline.split("=")[0]: rawline.split("=")[1].rstrip("\n")
        for rawline in open(".env", "r").read().split("\n")
        if "=" in rawline
    }
    for k, v in env_vals.items():
        os.environ[k] = v

gemini_context_lengths = {
    # --- Gemini 3.0 Family (Newest / Preview) ---
    "gemini-3.0-pro-preview": 1_048_576,
    # --- Gemini 2.5 Family (Stable / Current) ---
    "gemini-2.5-pro": 2_097_152,  # Often 2M in paid tiers, 1M in standard
    "gemini-2.5-flash": 1_048_576,  # High efficiency, 1M context
    "gemini-2.5-flash-lite": 1_048_576,  # Cost optimized
    # --- Gemini 2.0 Family ---
    "gemini-2.0-pro-exp": 2_097_152,  # Experimental 2.0 Pro often had 2M context
    "gemini-2.0-flash": 1_048_576,
    "gemini-2.0-flash-lite-preview": 1_048_576,
    # --- Gemini 1.5 Family (Legacy / LTS) ---
    "gemini-1.5-pro": 2_097_152,  # 2M context
    "gemini-1.5-flash": 1_048_576,  # 1M context
    "gemini-1.5-flash-8b": 1_048_576,
}


class InterpretationClient(ABC):
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.context_len: Optional[int] = 1001

    @abstractmethod
    def extract_structured(
        self, input_dict: dict
    ) -> Tuple[Any, Optional[int], Optional[int], float, Any]:
        """
        Deve executar uma única chamada e retornar:
        (structured_resp, input_tokens, output_tokens, processing_time, raw_response)
        """
        raise NotImplementedError


class GCPTextAPIRunner(InterpretationClient):
    """
    Runner that encapsulates Google GenAI SDK (v1.0+) calls.
    """

    system_prompt = "Você é um assistente que sempre responde estritamente no formato JSON especificado."

    def __init__(self, model_name):
        super().__init__(model_name)
        self.model_name = model_name
        self.client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
        try:
            # Fetch model metadata from Google directly
            model_info = self.client.models.get(model=model_name)

            # Dynamically set context length from the API metadata
            # This ensures you always have the correct limit (e.g. if Pro gets upgraded to 4M)
            self.context_len = model_info.input_token_limit
        except Exception as e:
            print(
                f"Warning: Could not fetch metadata for {model_name}. Defaulting to local model info.",
                file=sys.stderr,
            )
            try:
                self.context_len = gemini_context_lengths[self.model_name]
            except Exception as e:
                self.context_len = 1000000

    def extract_structured(self, input_dict):
        prompt = input_dict["prompt"]
        format_schema = input_dict["format"]  # Pydantic BaseModel class

        # print('Prompt:', prompt, file=sys.stderr)
        # print('Format Schema:', format_schema.schema(), file=sys.stderr)

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    # You can pass the Pydantic class directly in the new SDK!
                    response_schema=format_schema,
                    system_instruction=self.system_prompt,
                ),
            )

            # The SDK can often parse automatically into the Pydantic object:
            # parsed_output = response.parsed
            # However, sticking to your manual validation is safe and robust:
            parsed_output = format_schema.model_validate_json(response.text)
            # print('Parsed Output:', parsed_output, file=sys.stderr)

        except ValidationError as err:
            print("Pydantic Validation error for prompt:\n", prompt, file=sys.stderr)
            print(err, file=sys.stderr)
            return None
        except Exception as e:
            print(f"An unexpected error occurred: {e}", file=sys.stderr)
            return None

        return parsed_output
