
import os
from urllib import response

import dotenv

from langchain_openai import ChatOpenAI
from pydantic import BaseModel
from pydantic import Field

dotenv.load_dotenv()

KM_KEY = os.getenv("KM_KEY")
MI_KEY = os.getenv("MI_KEY")
DS_KEY = os.getenv("DS_KEY")
QW_KEY = os.getenv("QW_KEY")


# 输出json固定结构数据
class User(BaseModel):
    name: str = Field(description="用户名字")
    age: int = Field(description="用户的年龄")
    skills: str = Field(description="用户技能")

user.model_dump()       # {'name': '王芳', 'age': 18, 'skills': '编程'}   ← dict
user.model_dump_json()  # '{"name": "王芳", "age": 18, "skills": "编程"}'  ← str

# kimi
async def structured_km():
    # openai
    km_model = ChatOpenAI(
        base_url="https://api.moonshot.cn/v1",
        api_key=KM_KEY,
        model="kimi-k3",
        # provider="" # 接口协议
    )
    runnable_object = km_model.with_structured_output(User)
    result = await runnable_object.ainvoke("我叫小明，我今年18岁，我喜欢编程")
    print(result)

# mimo
async def structured_mimo():
    mimo_model = ChatOpenAI(
        base_url="https://api.xiaomimimo.com/v1",
        api_key=MI_KEY,
        model="mimo-v2.6-pro",
        extra_body={"thinking": {"type": "disabled"}},
    )
    runnable_object = mimo_model.with_structured_output(User, method="function_calling")
    result = await runnable_object.ainvoke("我叫小明，我今年18岁，我喜欢编程")
    print(result)

# deepseek
async def structured_ds():
    # openai
    ds_model = ChatOpenAI(
        base_url="https://api.deepseek.com",
        api_key=DS_KEY,
        model="deepseek-flash",
        extra_body={"thinking":{"type":"disabled"}} # 不让模型反馈和打印推理过程
    )

    runnable_object = ds_model.with_structured_output(User, method="function_calling")
    result = await runnable_object.ainvoke("我叫小明，我今年18岁，我喜欢编程")
    print(result)

# qwen
async def structured_qw():
    # openai
    qw_model = ChatOpenAI(
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key=QW_KEY,
        model="qwen3.8-max",
        extra_body={"thinking":{"type":"disabled"}} # 不让模型反馈和打印推理过程
    )

    runnable_object = qw_model.with_structured_output(User, method="function_calling")
    result = await runnable_object.ainvoke("你好")
    print(result)

class AgentRunRequest(BaseModel):
    session_id: int = Field(..., gt=0, description="会话 ID")
    message: str = Field(..., min_length=1, max_length=2000)
    history_limit: int = Field(default=20, ge=1, le=100)
    tags: list[str] = Field(default_factory=list)

    #req = AgentRunRequest(session_id=5, message="我的订单到哪了")