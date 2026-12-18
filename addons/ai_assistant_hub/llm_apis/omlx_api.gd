@tool
class_name OMLXAPI
extends LLMInterface

const REASONING_EFFORT_OFF := "off"
const REASONING_EFFORT_LOW := "low"
const REASONING_EFFORT_HIGH := "high"
const REASONING_EFFORT_XHIGH := "xhigh"
const REASONING_EFFORT_MAX := "max"

var _headers: PackedStringArray
## oMLX reports every model in one payload, so remember which model
## a capabilities request was made for: the capabilities reader does not
## receive the model name back, and it can differ from the model the
## instance currently has set.
var _capabilities_model: String


func _initialize() -> void:
	_rebuild_headers()
	llm_config_changed.connect(_rebuild_headers)


func _rebuild_headers() -> void:
	_headers = ["Content-Type: application/json"]
	# oMLX always requires an API key. It is generated in ~/.omlx/settings.json
	# under auth.api_key and shown by the macOS menu bar app.
	if not _api_key.is_empty():
		_headers.append("Authorization: Bearer %s" % _api_key)


func send_get_models_request(http_request: HTTPRequest) -> bool:
	# oMLX rejects requests without a key with HTTP 401 and an error body
	# that contains no models, which would otherwise surface as an
	# unexplained empty model list. Report the missing key directly.
	if _api_key.is_empty():
		AIHubPlugin.print_err(
			"oMLX API key not set. Enter it in the main tab using the key from ~/.omlx/settings.json (auth.api_key)."
		)
		return false

	var error := http_request.request(_models_url, _headers, HTTPClient.METHOD_GET)
	if error != OK:
		AIHubPlugin.print_err("oMLX GET models failed: %s" % _models_url)
		return false
	return true


func read_models_response(body: PackedByteArray) -> Array[String]:
	var response := _parse_json_dictionary(body, "models response")
	if response.has("data") and response.data is Array:
		var model_names: Array[String] = []
		for entry in response.data:
			if entry is Dictionary and entry.has("id"):
				model_names.append(str(entry.id))
		model_names.sort()
		return model_names
	return [INVALID_RESPONSE]


func send_chat_request(http_request: HTTPRequest, content: Array) -> bool:
	if model.is_empty():
		AIHubPlugin.print_err("ERROR: You need to set an AI model for this assistant type.")
		return false

	var body_dict := {
		"model": model,
		"messages": content,
		"stream": false
	}

	if override_temperature:
		body_dict["temperature"] = temperature

	if _supports_reasoning_levels:
		var effort := _reasoning_effort_for_level(reasoning)
		# oMLX accepts arbitrary effort strings, so omit the parameter
		# entirely for unknown levels and let the model use its default.
		if not effort.is_empty():
			body_dict["reasoning_effort"] = effort

	# oMLX accepts an empty tools array, so sending it keeps tool support off
	# for this turn without needing a separate code path.
	if _supports_tools and tools_enabled:
		body_dict["tools"] = _tools_payload
		body_dict["tool_choice"] = "auto"
	else:
		body_dict["tools"] = []

	var body := JSON.stringify(body_dict)
	if ProjectSettings.get_setting(AIHubPlugin.OPT_DEBUG_HTTP_CONTENT, false):
		AIHubPlugin.print_hidding(
			"Sending oMLX HTTP request:\n\tUrl: %s,\n\tHeaders: %s,\n\tBody: %s" % [_chat_url, _headers, body],
			_api_key
		)
	else:
		AIHubPlugin.print_hidding(
			"Sending oMLX chat HTTP request:\n\tUrl: %s,\n\tHeaders: %s" % [_chat_url, _headers],
			_api_key
		)

	var error := http_request.request(_chat_url, _headers, HTTPClient.METHOD_POST, body)
	if error != OK:
		AIHubPlugin.print_err("oMLX chat request failed.\n\tURL: %s\n\tBody:\n\t%s" % [_chat_url, body])
		return false
	return true


func read_response(body: PackedByteArray) -> AIAssistantResponse:
	if ProjectSettings.get_setting(AIHubPlugin.OPT_DEBUG_HTTP_CONTENT, false):
		AIHubPlugin.print_msg("Reading oMLX response:\n%s" % body.get_string_from_utf8())
	else:
		AIHubPlugin.print_msg("Reading oMLX response.")

	var response_data := _parse_json_dictionary(body, "chat response")
	if not response_data.has("choices") or not (response_data.choices is Array) or response_data.choices.is_empty():
		return null

	var first_choice = response_data.choices[0]
	if not (first_choice is Dictionary) or not first_choice.has("message") or not first_choice.message is Dictionary:
		return null

	var message: Dictionary = first_choice.message
	var response := AIAssistantResponse.new()

	# oMLX returns content: null whenever a turn produces tool calls instead of
	# text, so a missing content key is normal rather than an error.
	var content_value = message.get("content", "")
	if content_value is String:
		response.text_content = _msg_cleaner.clean(content_value)
	elif content_value != null:
		response.text_content = _msg_cleaner.clean(str(content_value))

	var tool_calls_raw: Array = []
	if message.has("tool_calls") and message.tool_calls is Array:
		tool_calls_raw = message.tool_calls

	# Some models answer with a fenced JSON block instead of structured tool
	# calls, which oMLX passes through untouched in the text content.
	if tool_calls_raw.is_empty() and not response.text_content.is_empty():
		tool_calls_raw = _try_to_find_tools(response.text_content)

	if not tool_calls_raw.is_empty():
		response.tool_calls_raw = tool_calls_raw
		response.tool_calls = _parse_tool_calls(_normalize_tool_calls(tool_calls_raw))

	var reasoning_content = message.get("reasoning_content", message.get("thinking", ""))
	if reasoning_content is String:
		response.thought = reasoning_content

	_read_context_used(response_data)
	return response


func detect_max_context(http_request: HTTPRequest) -> void:
	AIHubPlugin.print_msg("Calling oMLX model status URL %s" % _max_context_url)
	var error := http_request.request(_max_context_url, _headers, HTTPClient.METHOD_GET)
	if error != OK:
		AIHubPlugin.print_err("Error while trying to get oMLX max context.\n\tURL: %s" % _max_context_url)

func read_max_context_http_response(body: PackedByteArray) -> void:
	_max_context = 0
	var response := _parse_json_dictionary(body, "model status")
	var model_status := _find_model_status(response)
	if model_status.is_empty():
		AIHubPlugin.print_err("oMLX model status did not contain the model %s." % model)
		return

	# max_context_window is the context oMLX will actually serve, which can be
	# smaller than the model's own model_context_length.
	if model_status.has("max_context_window"):
		_max_context = int(model_status.max_context_window)

	# The context size is fixed by the running server and cannot be overridden
	# per request, so keep the assistant setting as a client-side warning
	# threshold and never report more than the server can provide.
	var server_context := int(model_status.get("max_context_window", 0))
	if context_length > 0 and _max_context > 0:
		_max_context = mini(_max_context, context_length)
		if context_length != server_context:
			AIHubPlugin.print_msg(
				"oMLX context is fixed at %d tokens; AI Hub will use %d tokens as this assistant's context warning threshold." % [server_context, _max_context]
			)

	AIHubPlugin.print_msg("oMLX context available for model %s: %d" % [model, _max_context])
	context_usage_updated.emit(_max_context, _current_context)


func send_get_capabilities_request(http_request: HTTPRequest, model_name: String) -> bool:
	_capabilities_model = model_name
	# oMLX reports capabilities through the shared model status endpoint.
	var error := http_request.request(_capabilities_url, _headers, HTTPClient.METHOD_GET)
	if error != OK:
		AIHubPlugin.print_err("oMLX capabilities request failed: %s" % _capabilities_url)
		return false
	return true


func read_capabilities_response(body: PackedByteArray) -> Array[Capabilities]:
	var response := _parse_json_dictionary(body, "capabilities response")
	var model_status := _find_model_status_for(_capabilities_model, response)
	if model_status.is_empty():
		AIHubPlugin.print_err("oMLX model status did not contain the model %s." % _capabilities_model)
		return []

	var result: Array[Capabilities] = []

	# oMLX publishes the thinking levels each model supports, which is a reliable
	# signal. An empty list means the model cannot reason.
	var reasoning_levels_value = model_status.get("reasoning_levels", [])
	if reasoning_levels_value is Array and not reasoning_levels_value.is_empty():
		result.append(Capabilities.ReasoningLevels)

	# oMLX exposes no per-model tool capability anywhere in its API, so tools are
	# reported from server support alone. Whether a given model emits structured
	# tool calls still depends on the model itself.
	result.append(Capabilities.Tools)

	return result


func _find_model_status(status_response: Dictionary) -> Dictionary:
	return _find_model_status_for(model, status_response)


func _find_model_status_for(model_name: String, status_response: Dictionary) -> Dictionary:
	if model_name.is_empty() or not status_response.has("models") or not status_response.models is Array:
		return {}
	for entry in status_response.models:
		if entry is Dictionary and str(entry.get("id", "")) == model_name:
			return entry
	return {}


func _reasoning_effort_for_level(level: String) -> String:
	match level:
		"Off", "Disabled", "None":
			return REASONING_EFFORT_OFF
		"Low":
			return REASONING_EFFORT_LOW
		"High":
			return REASONING_EFFORT_HIGH
		"XHigh", "Extra High":
			return REASONING_EFFORT_XHIGH
		"Max":
			return REASONING_EFFORT_MAX
		_:
			# Unknown level: let oMLX apply the model default.
			return ""


func _normalize_tool_calls(tool_calls_payload: Array) -> Array:
	var normalized_calls: Array = []
	for index in range(tool_calls_payload.size()):
		var raw_call = tool_calls_payload[index]
		if not (raw_call is Dictionary):
			continue

		var function_data: Dictionary = {}
		if raw_call.get("function", {}) is Dictionary:
			function_data = raw_call.function.duplicate(true)
		elif raw_call.has("name"):
			function_data = raw_call.duplicate(true)
			function_data.erase("id")
			function_data.erase("type")
		else:
			continue

		var tool_name := str(function_data.get("name", ""))
		if tool_name.is_empty():
			AIHubPlugin.print_err("oMLX returned a tool call with no function name: %s" % str(raw_call))
			continue

		var legacy_function_id := str(function_data.get("id", ""))
		function_data.erase("id")

		var call_id := str(raw_call.get("id", legacy_function_id))
		if call_id.is_empty():
			call_id = "call_%d_%d" % [Time.get_ticks_msec(), index]

		normalized_calls.append({
			"id": call_id,
			"type": "function",
			"function": function_data
		})

	return normalized_calls


func _parse_tool_calls(tool_calls_payload: Array) -> Array[AIToolCall]:
	var ordered_calls: Array[AIToolCall] = []
	for call_value in tool_calls_payload:
		if not (call_value is Dictionary) or not (call_value.get("function", {}) is Dictionary):
			continue

		var function_data: Dictionary = call_value.function
		var tool_name := str(function_data.get("name", ""))
		if tool_name.is_empty():
			AIHubPlugin.print_err("oMLX returned an invalid function call: %s" % str(call_value))
			continue

		var arguments := _parse_tool_arguments(function_data.get("arguments", {}), tool_name)
		var call_id := str(call_value.get("id", function_data.get("id", "")))
		ordered_calls.append(AIToolCall.new(tool_name, arguments, call_id))

	return ordered_calls


func _parse_tool_arguments(arguments_value, tool_name: String) -> Dictionary:
	if arguments_value is Dictionary:
		return arguments_value.duplicate(true)
	if arguments_value is String:
		if arguments_value.is_empty():
			return {}
		var arguments_json := JSON.new()
		var parse_error := arguments_json.parse(arguments_value)
		if parse_error == OK and arguments_json.get_data() is Dictionary:
			return arguments_json.get_data()
		AIHubPlugin.print_err(
			"oMLX returned invalid JSON arguments for tool %s: %s" % [tool_name, arguments_value]
		)
	return {}


## Handle a model that emits a JSON tool call in content instead of using
## oMLX's structured tool_calls response.
func _try_to_find_tools(content: String) -> Array:
	var candidate := content.strip_edges()
	if candidate.begins_with("<tools>") and candidate.ends_with("</tools>"):
		candidate = candidate.trim_prefix("<tools>").trim_suffix("</tools>").strip_edges()
	if candidate.begins_with("```json") and candidate.ends_with("```"):
		candidate = candidate.trim_prefix("```json").trim_suffix("```").strip_edges()
	if not candidate.begins_with("{") and not candidate.begins_with("["):
		return []

	var tool_json := JSON.new()
	if tool_json.parse(candidate) != OK:
		return []
	var parsed = tool_json.get_data()
	if parsed is Dictionary:
		if parsed.has("function") or parsed.has("name"):
			return _normalize_tool_calls([parsed])
	elif parsed is Array:
		return _normalize_tool_calls(parsed)
	return []


func _read_context_used(response: Dictionary) -> void:
	var usage = response.get("usage", {})
	if not (usage is Dictionary):
		return

	# total_tokens counts prompt plus completion, which is what the context
	# usage indicator needs.
	if usage.has("total_tokens"):
		_current_context = int(usage.total_tokens)
	elif usage.has("prompt_tokens") and usage.has("completion_tokens"):
		_current_context = int(usage.prompt_tokens) + int(usage.completion_tokens)
	elif usage.has("input_tokens") and usage.has("output_tokens"):
		_current_context = int(usage.input_tokens) + int(usage.output_tokens)


func _parse_json_dictionary(body: PackedByteArray, response_name: String) -> Dictionary:
	var json := JSON.new()
	var parse_error := json.parse(body.get_string_from_utf8())
	if parse_error != OK:
		AIHubPlugin.print_err(
			"Failed to parse oMLX %s JSON: %s" % [response_name, json.get_error_message()]
		)
		return {}
	var data = json.get_data()
	if data is Dictionary:
		return data
	AIHubPlugin.print_err("oMLX %s was not a JSON object." % response_name)
	return {}
