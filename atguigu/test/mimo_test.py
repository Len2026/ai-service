import os

import dotenv
from openai import OpenAI

dotenv.load_dotenv()

MODEL = "mimo-v2.6-pro"
INSTRUCTIONS = (
    "You are MiMo, an AI assistant developed by Xiaomi. "
    "Today is date: Tuesday, December 16, 2025. "
    "Your knowledge cutoff date is December 2024."
)

client = OpenAI(
    api_key=os.getenv("MI_KEY"),
    base_url="https://api.xiaomimimo.com/v1",
)


def create(**kwargs):
    """公共参数只写一次，每段只传自己不同的部分。"""
    return client.responses.create(
        model=MODEL,
        instructions=INSTRUCTIONS,
        max_output_tokens=1024,
        **kwargs,
    )

# print(response.model_dump_json(indent=2)) 分行

# ---------- 查看模型 ----------
models = client.models.list()
for model in models.data:
    print(model.id)


# ---------- 1. 基础调用 ----------
basic_response = create(
    input="please introduce yourself",
    stream=False,
    reasoning={"effort": "none"},
)
print(basic_response.model_dump_json())


# ---------- 2. 流式响应 ----------
stream_events = create(
    input=[
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "please introduce yourself"},
            ],
        },
    ],
    stream=True,
)
for event in stream_events:
    print(event.model_dump_json())


# ---------- 3. 函数调用 ----------
WEATHER_TOOL = {
    "type": "function",
    "name": "get_current_weather",
    "description": "Get the current weather in a given location",
    "parameters": {
        "type": "object",
        "properties": {
            "location": {
                "type": "string",
                "description": "The city and state, e.g. San Francisco, CA",
            },
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
        },
        "required": ["location"],
    },
    "strict": True,
}

tool_call_response = create(
    input=[
        {
            "role": "user",
            "content": "What is the weather like in Boston today?",
        },
    ],
    tools=[WEATHER_TOOL],
    tool_choice="auto",
)
print(tool_call_response.model_dump_json())


# ---------- 4. 图像输入 ----------
image_response = create(
    input=[
        {
            "role": "user",
            "content": [
                {
                    "type": "input_image",
                    "image_url": "https://example-files.cnbj1.mi-fds.com/example-files/image/image_example.png",
                },
                {
                    "type": "input_text",
                    "text": "please describe the content of the image",
                },
            ],
        },
    ],
)
print(image_response.model_dump_json())


# ---------- 5. 音频输入 ----------
audio_response = create(
    input=[
        {
            "role": "user",
            "content": [
                {
                    "type": "input_audio",
                    "audio_url": "https://example-files.cnbj1.mi-fds.com/example-files/audio/audio_example.wav",
                },
                {
                    "type": "input_text",
                    "text": "please describe the content of the audio",
                },
            ],
        },
    ],
)
print(audio_response.model_dump_json())


# ---------- 6. 视频输入 ----------
video_response = create(
    input=[
        {
            "role": "user",
            "content": [
                {
                    "type": "input_video",
                    "video_url": "https://example-files.cnbj1.mi-fds.com/example-files/video/video_example.mp4",
                    "fps": 2,
                    "media_resolution": "default",
                },
                {
                    "type": "input_text",
                    "text": "please describe the content of the video",
                },
            ],
        },
    ],
)
print(video_response.model_dump_json())


# ---------- 7. 深度思考 ----------
reasoning_response = create(
    input=[
        {
            "role": "user",
            "content": "Introduce machine learning in three sentences.",
        },
    ],
    reasoning={"effort": "high"},
)
print(reasoning_response.model_dump_json())


# ---------- 8. 结构化输出 ----------
structured_response = create(
    input=[
        {
            "role": "user",
            "content": (
                "My name is Zhang San, I am 28 years old, "
                "my email address is zhangsan@test.com, "
                "and my birthday is May 12, 1996. "
                "Please return the results in the following JSON format. "
                "Note: The birthday must be in YYYY-MM-DD format. "
                '{"name": "string or null", "age": "int or null", '
                '"email": "string or null", "birthday": "string or null"}'
            ),
        },
    ],
    text={"format": {"type": "json_object"}},
)
print(structured_response.model_dump_json())
