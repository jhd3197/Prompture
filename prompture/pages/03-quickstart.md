# Quick Start

## Basic Setup

Add the keys for the providers you use to a local `.env` file.

```bash
OPENAI_API_KEY=your_openai_api_key_here
GOOGLE_API_KEY=your_google_api_key_here
```

## Your First Extraction

```python
from prompture import extract_and_jsonify

schema = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer"},
        "occupation": {"type": "string"},
    },
    "required": ["name", "age", "occupation"],
}

text = "Sarah Johnson is a 32-year-old software engineer at TechCorp."

result = extract_and_jsonify(
    text=text,
    json_schema=schema,
    model_name="openai/gpt-6-luna"
)

print(result["json_object"])
# {"name": "Sarah Johnson", "age": 32, "occupation": "software engineer"}
```

## Generate or edit an image

Set `GOOGLE_API_KEY` for Nano Banana 3. The same model is available through `vertex_ai/gemini-nano-banana-3` with Vertex credentials and the `global` location.

```python
from base64 import b64decode
from prompture.drivers import get_img_gen_driver_for_model

driver = get_img_gen_driver_for_model("google/gemini-nano-banana-3")
result = driver.generate_image("Draw a botanical plate of a lemon", {"image_size": "2K"})
source = b64decode(result["images"][0].data)
edited = driver.edit_image(source, "Make the background transparent", {"background": "transparent"})
```

The OpenAI image default is `openai/gpt-image-2.6-flare`. For Stability's hosted image API, configure `COMFY_API_KEY`.

## Using Pydantic Models (Recommended)

```python
from pydantic import BaseModel
from typing import Optional
from prompture import field_from_registry, extract_with_model

class Person(BaseModel):
    name: str = field_from_registry("name")
    age: int = field_from_registry("age")
    email: Optional[str] = field_from_registry("email")
    occupation: Optional[str] = field_from_registry("occupation")

text = "Dr. Alice Smith, 45, is a cardiologist. Email: alice@hospital.com"

result = extract_with_model(
    model_cls=Person,
    text=text,
    model_name="openai/gpt-6-luna"
)

person = result["model"]
print(person.name, person.age)
```

## Custom Field Definitions

```python
from prompture import register_field, field_from_registry, extract_with_model
from pydantic import BaseModel
from typing import List, Optional

register_field("skills", {
    "type": "list",
    "description": "List of professional skills and competencies",
    "instructions": "Extract skills as a list of strings",
    "default": [],
    "nullable": True
})

class Professional(BaseModel):
    name: str = field_from_registry("name")
    skills: Optional[List[str]] = field_from_registry("skills")
    occupation: Optional[str] = field_from_registry("occupation")

text = """
Michael Chen has 8 years of experience as a data scientist.
His skills include Python, machine learning, SQL, and data visualization.
"""

result = extract_with_model(
    model_cls=Professional,
    text=text,
    model_name="openai/gpt-6-luna"
)

professional = result["model"]
print(", ".join(professional.skills or []))
```

## Different LLM Providers

To run the first example with Gemini, reuse its schema and choose the Google driver.

```python
from prompture import extract_and_jsonify

text = "Sarah Johnson is a 32-year-old software engineer at TechCorp."
result = extract_and_jsonify(text, schema, model_name="google/gemini-4-carbon")
print(result["json_object"])
```

## Configuration tips

- Use `get_available_models(force_refresh=True)` after changing accounts.
- Catch `ExtractionError` to inspect invalid replies and their usage.
- For background processing, submit through the OpenAI driver and resume with `retrieve_response()`. Extraction requires an immediate reply.
- Use `quote_media_cost("runway/nano_banana_3")` before generation. A return value of `None` means pricing is unknown. The numeric `estimate_media_cost()` API returns zero in that case.
- Image agent tools return hosted URLs or local file URLs for inline images. Keep the returned files available for as long as your application needs them.
