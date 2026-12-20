*This project has been created as part of the 42 curriculum by mide-fre.*

## Description

`call me maybe` translates natural-language requests into structured function
calls. It reads a list of function definitions and a list of user prompts,
asks the mandatory `Qwen/Qwen3-0.6B` model to choose one function, extracts
each argument with the declared type, and writes the result to
`data/output/function_calls.json`.

The core technique is **constrained decoding**: at every generation step the
model still produces one logit per vocabulary token, but a character-level
grammar masks every token that would make the current JSON value invalid.
The model chooses the function name and the argument values; Python builds
the final object and validates it with Pydantic.

## Instructions

Requirements: Python 3.10+ and `uv`.

```bash
uv sync
uv run python -m src --help
uv run python -m src
```

Default paths:

- functions: `data/input/functions_definition.json`
- prompts: `data/input/function_calling_tests.json`
- output: `data/output/function_calls.json`

Custom paths:

```bash
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output /tmp/function_calls.json
```

Useful Makefile targets: `make install`, `make run`, `make debug`, `make clean`,
`make fclean`, `make lint`.

On 42 machines with a small `HOME` quota, the build keeps uv and Hugging Face
caches inside the repository. `make` exports absolute paths under `.cache/`,
and `uv.toml` configures the uv cache for direct `uv sync` or `uv run`
commands started from the project root. `make env` prints the paths, and
`make clean` removes the caches, including downloaded model weights; the next
run downloads them again. `make fclean` also removes `.venv` and the generated
`data/output/` directory, resetting everything produced by `make all`.

## Resources

- 42 subject `call me maybe` (v1.7) and the provided `llm_sdk` documentation.
- Qwen3-0.6B model card: <https://huggingface.co/Qwen/Qwen3-0.6B>
- BPE paper: <https://arxiv.org/abs/1508.07909>
- Constrained generation: <https://arxiv.org/abs/2307.09702>
- JSON Schema: <https://json-schema.org/learn/getting-started-step-by-step>
- Pydantic: <https://docs.pydantic.dev/>
- uv: <https://docs.astral.sh/uv/>

### AI use

I used **OpenCode** with the **DeepSeek V4.1 Flash** model as an AI assistant.
It helped me understand tokenization, logits and constrained decoding; review
the grammar and decoder; propose prompt variants for number and regex
extraction; and diagnose slow or incorrect test cases. Examples of tasks were
explaining why a token can contain several characters, comparing the string
grammar with and without a newline terminator, and investigating why a prompt
produced `345.555555` instead of `345.0`.

The program and checks were run in this repository, the generated JSON was
inspected, and the 11 outputs were compared with the expected calls. Some AI
suggestions were rejected, including a compact one-line few-shot format that
reduced accuracy and an instruction prefix that made the regex extraction
worse. No external peer review was performed.

## Algorithm explanation

1. `ProjectIO` reads both JSON files and validates them with Pydantic.
2. `Vocab.from_model` decodes the GPT-2 byte-level BPE vocabulary to UTF-8
   text. Tokens that are only part of a UTF-8 character are discarded, and
   EOS IDs are read from the tokenizer's `added_tokens`.
3. `PromptBuilder.build_selection_prompt` lists the functions and the user
   request in a Qwen3 chat template. `ConstrainedDecoder.generate_name`
   restricts the next token to chunks that keep the current prefix of an
   allowed function name. EOS is allowed only when the prefix is a complete
   name.
4. For each parameter, `PromptBuilder.build_value_prompt` creates an
   independent completion prompt ending in `param = "` for strings or
   `param = ` for other types. Values are not generated in sequence.
5. The grammar for the parameter type supplies the set of allowed tokens for
   the current state. `ConstrainedDecoder` copies the model logits, sets every
   forbidden token to `-inf`, and takes `argmax`. The chosen token is appended
   to the input IDs and the grammar state advances.
6. `StringGrammar` supports JSON escapes and `\uXXXX`, rejects control
   characters, and accepts either an unescaped quote or a newline as the end
   of the string. The pipeline normalises both endings into a JSON string.
   `NumberGrammar` implements the JSON number grammar, with bounded fraction
   and exponent digits. `BooleanGrammar` accepts only `true` and `false`.
7. `FunctionCallPipeline.parse_value` parses the generated value with
   `json.loads` and converts it to the declared Python type: `string` → `str`,
   `number` → `float`, `integer` → `int`, `boolean` → `bool`.
8. `ProjectIO.write_calls` writes the final list atomically with
   `allow_nan=False`, so `NaN` and `Infinity` can never appear in the output.

The wrapper is deterministic: Python writes the `prompt` key, the parameter
names and the final object. The model decides the function name and the
argument values, and the decoder guarantees that the generated values follow
the JSON grammar for their type.

## Design decisions

- **Wrapper + generated values** instead of asking the model to generate the
  whole JSON object. This uses fewer tokens, keeps the original prompt
  unchanged, and makes the output structure deterministic.
- **Constrained enum for function selection** instead of regex, keywords or
  similarity. The choice comes from the model's logits, but the name can only
  be one of the functions from the input file.
- **One prompt per parameter.** Generating parameters in sequence caused the
  model to copy digits or values from the previous parameter; independent
  prompts fixed that.
- **Chat template for selection, plain completion for values.** Selection
  needs the assistant role; values are short completions after a prefilled
  `param = ` marker, which reduces prompt length and generation time.
- **Bounded number grammar.** Without a bound the model kept writing decimal
  digits. The cap is a trade-off: it keeps numbers short, but a value with more
  than six fraction digits would be truncated.
- **Newline as a string terminator.** The small model often stops at the end
  of a line before writing the closing quote; the pipeline converts this into
  a valid JSON string.
- **Per-prompt fallback.** If generation fails, the pipeline emits a valid call
  using the first function and default values for its parameters, and prints a
  warning to `stderr`. This keeps the output complete and schema-valid.
- **Pydantic and uv.** Pydantic validates inputs and the final calls; uv pins
  the environment and the local `llm_sdk` dependency.

## Performance analysis

Measured with the default inputs on the development machine:

| Metric | Result |
|---|---|
| Provided test prompts | 11 |
| Correct function selection | 11/11 |
| Correct argument values | 11/11 |
| Valid JSON and schema-valid types | 100% |
| Total time (`uv run python -m src`) | 141.5 s |

The program's own timer starts before loading the model and includes all
forward passes, so 141.5 s is the end-to-end time. The main cost is the model:
a short prompt costs about 0.15 s per forward pass, while a 312-token prompt
cost about 2.8 s. The largest optimisations were shortening the few-shot
examples, prefilling deterministic text, generating each parameter
independently, and loading the model only once.

The selection step and each parameter need their own generation; each emitted
token requires one forward pass. The number of calls therefore depends on the
number of parameters and on how many tokens each value needs.

## Challenges faced

- **Byte-level BPE.** Some vocabulary entries represent only part of a UTF-8
  character. Mapping IDs directly to text produced broken strings; decoding
  the byte-level representation and skipping invalid UTF-8 fixed it.
- **Function name prefixes.** Names share prefixes. The decoder allows only
  token chunks that keep the prefix of a real name, and only permits EOS when
  the prefix is a complete name.
- **Strings.** Quotes, backslashes, Unicode escapes and a missing closing
  quote were the hardest cases. The grammar validates whole tokens, not only
  their first character.
- **Numbers.** The model invented decimal digits after an integer. A bounded
  number grammar plus an instruction to copy the number exactly fixed the
  provided cases.
- **Regex arguments.** Few-shot examples helped the model produce character
  classes such as `([aeiouAEIOU])`; the examples are only used for the later
  string parameters of functions with three or more string parameters.
- **Latency.** Early runs took over five minutes. Profiling showed that prompt
  length dominated the cost; shortening the value prompts brought the total
  below the limit.
- **CUDA without accelerate.** On a machine with CUDA the SDK selects
  `device_map="auto"`, which requires `accelerate`. To avoid adding a
  dependency outside the allowed set, the pipeline passes `device="cpu"` when
  `accelerate` is not installed.

## Testing strategy

- `make lint`: `flake8` and `mypy` with the required flags, both clean.
- The 11 provided prompts were run through the pipeline; function names,
  argument values, JSON validity, keys and Python types were checked.
- CLI error paths: missing input file, invalid JSON, empty function list,
  empty prompt list, and custom input/output paths.
- Targeted experiments checked token decoding, mask construction, string
  termination, number grammar states, and generation time.
- The project currently has no automated `pytest` suite; validation used the
  commands above and small Python scripts. `make test` is available for future
  tests.

## Example usage

```bash
uv run python -m src
```

Output excerpt:

```json
[
  {
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {
      "a": 2.0,
      "b": 3.0
    }
  },
  {
    "prompt": "Replace all vowels in 'Programming is fun' with asterisks",
    "name": "fn_substitute_string_with_regex",
    "parameters": {
      "source_string": "Programming is fun",
      "regex": "([aeiouAEIOU])",
      "replacement": "*"
    }
  }
]
```

## License

This project is licensed under the GNU Affero General Public License v3.0 or
later. See [LICENSE](LICENSE) for the full text.
